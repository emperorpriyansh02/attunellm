// Qwen3.5's Gated DeltaNet and attention output gate. Each must match the
// CPU reference in attunellm-cpu/src/deltanet.rs.
//
// A step's rows come in chunks, `spans` (4 values each: first row, rows,
// state slot, 1 if the chunk starts its sequence). A chunk's rows are
// consecutive tokens of one sequence; the slot's state carries over from one
// chunk to the next.

#include "common.cuh"

namespace {

__device__ inline float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ inline float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

constexpr int MAX_KERNEL = 8;

__global__ void sigmoid_mul_kernel(float* x, const float* gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= sigmoid(gate[i]);
}

// Each chunk's rows, clamped to the buffers' `max_rows`.
__device__ inline int span_rows(const unsigned int* s, int max_rows) {
    int first = static_cast<int>(s[0]);
    int n = static_cast<int>(s[1]);
    return first >= max_rows ? 0 : (n < max_rows - first ? n : max_rows - first);
}

// Steps of one token a chunk: one thread per (chunk, channel), which keeps
// the window of the last kernel - 1 inputs in registers.
__global__ void conv1d_silu_kernel(const float* input, int in_width, int conv_dim, int kernel,
                                   const float* weight, const unsigned int* spans, int slots,
                                   int max_rows, float* state, float* out) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    const unsigned int* s = spans + 4 * blockIdx.y;
    int first = static_cast<int>(s[0]);
    int n = span_rows(s, max_rows);
    int slot = static_cast<int>(s[2]);
    if (slot >= slots) return;
    int keep = kernel - 1;
    float* st = state + (static_cast<size_t>(slot) * conv_dim + ch) * keep;
    float window[MAX_KERNEL - 1];
    float taps[MAX_KERNEL];
#pragma unroll
    for (int j = 0; j < MAX_KERNEL; ++j) taps[j] = j < kernel ? weight[ch * kernel + j] : 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_KERNEL - 1; ++j) window[j] = j < keep && s[3] == 0 ? st[j] : 0.0f;
    for (int t = 0; t < n; ++t) {
        size_t row = static_cast<size_t>(first + t);
        float x = input[row * in_width + ch];
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < MAX_KERNEL; ++j)
            acc += j < keep ? taps[j] * window[j < MAX_KERNEL - 1 ? j : 0] : (j == keep ? taps[j] * x : 0.0f);
        out[row * conv_dim + ch] = silu(acc);
#pragma unroll
        for (int j = 0; j < MAX_KERNEL - 1; ++j)
            window[j] = j + 1 < keep ? window[j + 1] : (j + 1 == keep ? x : window[j]);
    }
#pragma unroll
    for (int j = 0; j < MAX_KERNEL - 1; ++j)
        if (j < keep) st[j] = window[j];
}

// Steps with longer chunks: a row needs its kernel - 1 inputs before it and no
// other row's result, so blocks of CONV_ROWS rows go side by side. One thread
// per channel. The states stay as they are: chunks' first rows read them.
constexpr int CONV_ROWS = 16;

__global__ void conv1d_silu_rows_kernel(const float* input, int in_width, int conv_dim, int kernel,
                                        const float* weight, const unsigned int* spans, int n_spans, int slots,
                                        int max_rows, const float* state, float* out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    const int keep = kernel - 1;
    float taps[MAX_KERNEL];
#pragma unroll
    for (int j = 0; j < MAX_KERNEL; ++j) taps[j] = j < kernel ? weight[ch * kernel + j] : 0.0f;
    float window[MAX_KERNEL];  // the row's own input at `keep`
    const float* st = nullptr;
    int first = 0;
    int end = 0;  // of the chunk the row is in: none yet
    const int from = blockIdx.y * CONV_ROWS;
    for (int row = from; row < min(from + CONV_ROWS, max_rows); ++row) {
        if (row >= end) {
            const unsigned int* s = spans;
            int i = 0;
            for (; i < n_spans; ++i, s += 4) {
                first = static_cast<int>(s[0]);
                end = first + span_rows(s, max_rows);
                if (row >= first && row < end) break;
            }
            if (i == n_spans) {  // no chunk's row
                end = 0;
                continue;
            }
            if (static_cast<int>(s[2]) >= slots) {
                st = nullptr;
                end = 0;
                continue;
            }
            st = s[3] != 0 ? nullptr : state + (static_cast<size_t>(s[2]) * conv_dim + ch) * keep;
#pragma unroll
            for (int j = 0; j < MAX_KERNEL - 1; ++j) {
                if (j >= keep) break;
                const int at = row - keep + j;
                window[j + 1] = at >= first ? input[static_cast<size_t>(at) * in_width + ch]
                                            : (st != nullptr ? st[at - first + keep] : 0.0f);
            }
        }
#pragma unroll
        for (int j = 0; j < MAX_KERNEL - 1; ++j)
            if (j < keep) window[j] = window[j + 1];
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < MAX_KERNEL; ++j) {
            if (j == keep) window[j] = input[static_cast<size_t>(row) * in_width + ch];
            if (j <= keep) acc += taps[j] * window[j];
        }
        out[static_cast<size_t>(row) * conv_dim + ch] = silu(acc);
    }
}

// The last kernel - 1 inputs of each chunk, once every row is done.
__global__ void conv1d_state_kernel(const float* input, int in_width, int conv_dim, int kernel,
                                    const unsigned int* spans, int slots, int max_rows, float* state) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int* s = spans + 4 * blockIdx.y;
    if (ch >= conv_dim || static_cast<int>(s[2]) >= slots) return;
    const int n = span_rows(s, max_rows);
    const int keep = kernel - 1;
    float* st = state + (static_cast<size_t>(s[2]) * conv_dim + ch) * keep;
    for (int j = 0; j < keep; ++j) {
        const int at = n - keep + j;
        st[j] = at >= 0 ? input[(static_cast<size_t>(s[0]) + at) * in_width + ch]
                        : (s[3] != 0 ? 0.0f : st[n + j]);  // n + j > j: not yet written
    }
}

// The state of a value head is `scale` times the sum of a k_dim x v_dim matrix
// M and up to PENDING outer products k_c x w_c not yet added to it. One token
// decays the state and adds one outer product: with these kept apart, it
// reads M once and writes k_dim + v_dim values, where rewriting M took most of
// Qwen3.5's time (22 of 36 ms a step for 64 sequences of the 0.8B on a T4).
// Every PENDING-th token, a sequence's first, and any token when `scale` gets
// small, adds them to M.
//
// A slot holds its heads' matrices (T: floats, or halves, which take half the
// memory and half the reads, and are rounded once in PENDING tokens), then each
// head's scale, number of pending products, two spare values, and their k_c and
// w_c, all floats.
constexpr int PENDING = 8;       // must match PENDING in src/deltanet.rs
constexpr int PENDING_HEAD = 4;  // must match PENDING_HEAD there
constexpr float SCALE_MIN = 1.0f / 64.0f;

template <class T>
struct HeadState {
    T* m;         // [k_dim][v_dim]
    float* head;  // scale, count
    float* k;     // [PENDING][k_dim]
    float* w;     // [PENDING][v_dim]
    __device__ HeadState(float* state, int slot, int h, int heads, int k_dim, int v_dim) {
        const size_t per = static_cast<size_t>(k_dim) * v_dim;
        const size_t more = PENDING_HEAD + static_cast<size_t>(PENDING) * (k_dim + v_dim);
        const size_t words = per * sizeof(T) / sizeof(float);
        float* at = state + slot * heads * (words + more);
        m = reinterpret_cast<T*>(at) + h * per;
        head = at + heads * words + h * more;
        k = head + PENDING_HEAD;
        w = k + PENDING * k_dim;
    }
};

__device__ __forceinline__ void put(float* p, float v) { *p = v; }
__device__ __forceinline__ void put(__half* p, float v) { *p = __float2half_rn(v); }

// A token's q and k of one key head, and the head's gates. Everything is a
// function of the token's rows `cr` and `ir`.
struct DeltaGates {
    float beta;
    float decay;
    __device__ DeltaGates(const float* ir, int b_at, int heads, int h, const float* a_log, const float* dt_bias)
        : beta(sigmoid(ir[b_at + h])),
          decay(expf(-expf(a_log[h]) * softplus(ir[b_at + heads + h] + dt_bias[h]))) {}
};

// Chunks of one token: one block per (value head, chunk), one thread per
// column j of M. Skips any other chunk.
template <int DK, class T>
__global__ void delta_rule_token_kernel(const float* conv, const float* input, int in_width,
                                        int n_k_heads, int n_v_heads, int v_dim, int tiled,
                                        const float* a_log, const float* dt_bias,
                                        const unsigned int* spans, int slots, int max_rows,
                                        float* state, float* out) {
    __shared__ float q[DK];
    __shared__ float k[DK];
    __shared__ float kc[PENDING][DK];
    constexpr int DOTS = 3 + 2 * PENDING;  // qq, kk, kq, then k_c . k and k_c . q
    __shared__ float dots[1024 / WARP][DOTS];
    int h = blockIdx.x;
    const unsigned int* s = spans + 4 * blockIdx.y;
    int slot = static_cast<int>(s[2]);
    if (slot >= slots || s[1] != 1 || span_rows(s, max_rows) != 1) return;
    const bool fresh = s[3] != 0;
    const size_t row = s[0];
    const int j = threadIdx.x;
    const bool col = j < v_dim;
    const int kh = tiled ? h % n_k_heads : h / (n_v_heads / n_k_heads);
    const int key_dim = n_k_heads * DK;
    const int conv_dim = 2 * key_dim + n_v_heads * v_dim;
    const HeadState<T> st(state, slot, h, n_v_heads, DK, v_dim);
    const float* cr = conv + row * conv_dim;
    const float* ir = input + row * in_width;
    const float scale = fresh ? 1.0f : st.head[0];
    const int count = fresh ? 0 : min(static_cast<int>(st.head[1]), PENDING);

    float part[DOTS];
#pragma unroll
    for (int d = 0; d < DOTS; ++d) part[d] = 0.0f;
    for (int i = threadIdx.x; i < DK; i += blockDim.x) {
        const float qi = cr[kh * DK + i];
        const float ki = cr[key_dim + kh * DK + i];
        q[i] = qi;
        k[i] = ki;
        part[0] += qi * qi;
        part[1] += ki * ki;
        part[2] += ki * qi;
#pragma unroll
        for (int c = 0; c < PENDING; ++c) {
            if (c >= count) break;
            const float v = st.k[c * DK + i];
            kc[c][i] = v;
            part[3 + 2 * c] += v * ki;
            part[4 + 2 * c] += v * qi;
        }
    }
#pragma unroll
    for (int d = 0; d < DOTS; ++d) {
        const float sum = warp_sum(part[d]);
        if (threadIdx.x % WARP == 0) dots[threadIdx.x / WARP][d] = sum;
    }
    __syncthreads();
    const int warps = blockDim.x / WARP;
#pragma unroll
    for (int d = 0; d < DOTS; ++d) {
        part[d] = 0.0f;
        for (int w = 0; w < warps; ++w) part[d] += dots[w][d];
    }
    const float q_inv = rsqrtf(part[0] + 1e-6f) * rsqrtf(static_cast<float>(DK));
    const float k_inv = rsqrtf(part[1] + 1e-6f);
    const DeltaGates gates(ir, conv_dim + n_v_heads * v_dim, n_v_heads, h, a_log, dt_bias);

    // What M and the pending products recall for k and q.
    float rk = 0.0f, rq = 0.0f;
    if (col && !fresh) {
        constexpr int AHEAD = 16;
#pragma unroll 1
        for (int i0 = 0; i0 < DK; i0 += AHEAD) {
            float v[AHEAD];
#pragma unroll
            for (int i = 0; i < AHEAD; ++i) v[i] = ld(st.m + static_cast<size_t>(i0 + i) * v_dim + j);
#pragma unroll
            for (int i = 0; i < AHEAD; ++i) {
                rk += v[i] * k[i0 + i];
                rq += v[i] * q[i0 + i];
            }
        }
    }
    float wc[PENDING];
#pragma unroll
    for (int c = 0; c < PENDING; ++c) {
        wc[c] = col && c < count ? st.w[c * v_dim + j] : 0.0f;
        if (c < count) {
            rk += wc[c] * part[3 + 2 * c];
            rq += wc[c] * part[4 + 2 * c];
        }
    }
    const float now = scale * gates.decay;
    const float v = col ? cr[2 * key_dim + h * v_dim + j] : 0.0f;
    const float delta = (v - now * rk * k_inv) * gates.beta;
    if (col) out[row * n_v_heads * v_dim + h * v_dim + j] = (now * rq + delta * part[2] * k_inv) * q_inv;

    // A sequence's first token writes the matrix: the slot still holds the
    // one of the sequence before.
    if (!fresh && count + 1 < PENDING && now >= SCALE_MIN) {
        for (int i = threadIdx.x; i < DK; i += blockDim.x) st.k[count * DK + i] = k[i] * k_inv;
        if (col) st.w[count * v_dim + j] = delta / now;
        if (threadIdx.x == 0) {
            st.head[0] = now;
            st.head[1] = static_cast<float>(count + 1);
        }
        return;
    }
    if (col) {
#pragma unroll 8
        for (int i = 0; i < DK; ++i) {
            T* at = st.m + static_cast<size_t>(i) * v_dim + j;
            float sum = fresh ? 0.0f : ld(at);
#pragma unroll
            for (int c = 0; c < PENDING; ++c)
                if (c < count) sum += kc[c][i] * wc[c];
            put(at, now * sum + k[i] * k_inv * delta);
        }
    }
    if (threadIdx.x == 0) {
        st.head[0] = 1.0f;
        st.head[1] = 0.0f;
    }
}

// Chunks of two tokens or more, RUN tokens at a time.
//
// With k and q normalized, d_t the decay and b_t the beta of token t, S the
// state before the run and P(t, s) = d_s+1 ... d_t what is left at t of
// something added at s (P(t) = d_0 ... d_t, of S), the rule is
//
//   delta_t = b_t (v_t - P(t) S'k_t - sum_{s<t} P(t, s) (k_s . k_t) delta_s)
//   out_t   = P(t) S'q_t + sum_{s<=t} P(t, s) (k_s . q_t) delta_s
//   S      <- P(last) S + sum_s P(last, s) k_s delta_s'
//
// (the block form of Yang et al., "Parallelizing Linear Transformers with the
// Delta Rule over Sequence Length", 2024). Only the small triangle of the
// first line goes token by token; the rest are matrix products, where going
// token by token left most of the GPU waiting on one multiplication after
// another. P is multiplied up, never divided: a decay may be 0.
//
// A column of S needs no other column, so a head is shared out to blocks of
// COLS columns, which keep theirs in shared memory from run to run.
constexpr int RUN = 16;
constexpr int COLS = 32;  // a warp, one lane a column
constexpr int RUN_THREADS = 128;
static_assert(2 * RUN == COLS, "X and S are walked with one stride");

__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }

template <int DK, class T>
__global__ void delta_rule_run_kernel(const float* conv, const float* input, int in_width, int n_k_heads,
                                      int n_v_heads, int v_dim, int tiled, const float* a_log, const float* dt_bias,
                                      const unsigned int* spans, int slots, int max_rows, float* state, float* out) {
    __shared__ __align__(16) float S[DK][COLS];
    __shared__ __align__(16) float X[DK][2 * RUN];           // the run's keys, then its queries, as they come
    __shared__ __align__(16) float R[2 * RUN][COLS + RUN];   // X' times S, and times the keys
    __shared__ __align__(16) float D[RUN][COLS];             // P(last, s) delta_s, over the length of k_s
    __shared__ __align__(16) float recall[RUN][RUN];         // [s][t]: what delta_s takes from delta_t
    __shared__ __align__(16) float read[RUN][RUN];           // [t][s]: what it adds to out_t
    __shared__ float beta[RUN], decay[RUN], k_inv[RUN], q_inv[RUN], left[RUN], last[RUN];
    const unsigned int* s = spans + 4 * blockIdx.y;
    const int n = span_rows(s, max_rows);
    const int slot = static_cast<int>(s[2]);
    if (slot >= slots || s[1] < 2 || n < 1) return;
    const int h = blockIdx.x;
    const int j0 = blockIdx.z * COLS;
    const bool fresh = s[3] != 0;
    const int me = threadIdx.x;
    const int kh = tiled ? h % n_k_heads : h / (n_v_heads / n_k_heads);
    const int key_dim = n_k_heads * DK;
    const int conv_dim = 2 * key_dim + n_v_heads * v_dim;
    const HeadState<T> st(state, slot, h, n_v_heads, DK, v_dim);
    {
        // The matrix with what is pending on it. `settle_kernel` marks it as
        // added once every block of the head has read it.
        const float scale = fresh ? 0.0f : st.head[0];
        const int count = fresh ? 0 : min(static_cast<int>(st.head[1]), PENDING);
        const int c0 = me % COLS;
        const int j = j0 + c0;
        const bool kept = !fresh && j < v_dim;
        float w[PENDING];
#pragma unroll
        for (int c = 0; c < PENDING; ++c) w[c] = kept && c < count ? st.w[c * v_dim + j] : 0.0f;
        constexpr int AT_ONCE = 4;
        constexpr int ROWS = RUN_THREADS / COLS;  // of the matrix, a thread each
        for (int d0 = me / COLS; d0 < DK; d0 += AT_ONCE * ROWS) {
            float sum[AT_ONCE];
#pragma unroll
            for (int a = 0; a < AT_ONCE; ++a) {
                const int d = d0 + a * ROWS;
                sum[a] = kept && d < DK ? ld(st.m + static_cast<size_t>(d) * v_dim + j) : 0.0f;
            }
            if (kept && count > 0) {
#pragma unroll
                for (int a = 0; a < AT_ONCE; ++a) {
                    const int d = d0 + a * ROWS;
#pragma unroll
                    for (int c = 0; c < PENDING; ++c)
                        if (c < count && d < DK) sum[a] += st.k[c * DK + d] * w[c];
                }
            }
#pragma unroll
            for (int a = 0; a < AT_ONCE; ++a)
                if (d0 + a * ROWS < DK) S[d0 + a * ROWS][c0] = scale * sum[a];
        }
    }
    for (int t0 = 0; t0 < n; t0 += RUN) {
        // Tokens past the chunk's end change nothing: no key, no beta.
        const int m = min(RUN, n - t0);
        const size_t row0 = static_cast<size_t>(s[0]) + t0;
        if (me < DK) {
            // Every read is on its way before the first is waited for.
            float in[2 * RUN];
#pragma unroll
            for (int x = 0; x < 2 * RUN; ++x) {
                const int t = x % RUN;
                in[x] = t < m ? conv[(row0 + t) * conv_dim + (x < RUN ? key_dim : 0) + kh * DK + me] : 0.0f;
            }
#pragma unroll
            for (int x = 0; x < 2 * RUN; ++x) X[me][x] = in[x];
        }
        if (me < RUN) {
            beta[me] = 0.0f;
            decay[me] = 1.0f;
            if (me < m) {
                const DeltaGates g(input + (row0 + me) * in_width, conv_dim + n_v_heads * v_dim, n_v_heads, h, a_log,
                                   dt_bias);
                beta[me] = g.beta;
                decay[me] = g.decay;
            }
        }
        __syncthreads();
        constexpr int ACROSS = (COLS + RUN) / 4;
        constexpr int TILES = 2 * RUN / 4 * ACROSS;
        static_assert(TILES <= RUN_THREADS - WARP, "the last warp takes the queries' lengths");
        if (me < TILES) {
            // R, a tile of 4 x 4 a thread.
            const int a = me / ACROSS * 4;
            const int b = me % ACROSS * 4;
            const float* xs = &X[0][a];
            const float* ys = b < COLS ? &S[0][b] : &X[0][b - COLS];
            float4 acc[4] = {};
#pragma unroll 4
            for (int d = 0; d < DK; ++d) {
                const float4 x = load4(xs + d * COLS);
                const float4 y = load4(ys + d * COLS);
                const float xr[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc[r].x += xr[r] * y.x;
                    acc[r].y += xr[r] * y.y;
                    acc[r].z += xr[r] * y.z;
                    acc[r].w += xr[r] * y.w;
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) *reinterpret_cast<float4*>(&R[a + r][b]) = acc[r];
        } else if (me >= RUN_THREADS - WARP) {
            const int lane = me % WARP;
            const int t = lane % RUN;
            float qq = 0.0f;
#pragma unroll 4
            for (int d = lane / RUN * (DK / 2); d < (lane / RUN + 1) * (DK / 2); ++d) {
                const float q = X[d][RUN + t];
                qq += q * q;
            }
            qq += __shfl_xor_sync(0xffffffff, qq, RUN);
            if (lane < RUN) q_inv[t] = rsqrtf(qq + 1e-6f) * rsqrtf(static_cast<float>(DK));
        }
        __syncthreads();
        if (me < RUN) {
            k_inv[me] = rsqrtf(R[me][COLS + me] + 1e-6f);
            float p = 1.0f;
            for (int u = 0; u <= me; ++u) p *= decay[u];
            left[me] = p;
        } else if (me < 2 * RUN) {
            float p = 1.0f;
            for (int u = me - RUN + 1; u < RUN; ++u) p *= decay[u];
            last[me - RUN] = p;
        }
        __syncthreads();
        for (int i = me; i < RUN * RUN; i += RUN_THREADS) {
            const int t = i / RUN;
            const int e = i % RUN;  // the earlier token
            float p = e <= t ? k_inv[e] : 0.0f;
            for (int u = e + 1; u <= t; ++u) p *= decay[u];
            recall[e][t] = e < t ? beta[t] * p * k_inv[t] * R[t][COLS + e] : 0.0f;
            read[t][e] = e <= t ? p * q_inv[t] * R[RUN + t][COLS + e] : 0.0f;
        }
        __syncthreads();
        if (me < COLS) {
            const int j = j0 + me;
            const bool col = j < v_dim;
            float delta[RUN];
#pragma unroll
            for (int t = 0; t < RUN; ++t)
                delta[t] = col && t < m ? conv[(row0 + t) * conv_dim + 2 * key_dim + h * v_dim + j] : 0.0f;
#pragma unroll
            for (int t = 0; t < RUN; ++t) delta[t] = beta[t] * (delta[t] - left[t] * k_inv[t] * R[t][me]);
#pragma unroll
            for (int e = 0; e < RUN; ++e) {
#pragma unroll
                for (int t = e + 1; t < RUN; ++t) delta[t] -= recall[e][t] * delta[e];
            }
#pragma unroll
            for (int e = 0; e < RUN; ++e) D[e][me] = last[e] * k_inv[e] * delta[e];
#pragma unroll
            for (int t = 0; t < RUN; ++t) {
                float o = left[t] * q_inv[t] * R[RUN + t][me];
#pragma unroll
                for (int e = 0; e <= t; ++e) o += read[t][e] * delta[e];
                if (col && t < m) out[((row0 + t) * n_v_heads + h) * v_dim + j] = o;
            }
        }
        __syncthreads();
        // S, a tile of 4 x 4 at a time.
        const float keep = left[RUN - 1];
        for (int i = me; i < DK / 4 * (COLS / 4); i += RUN_THREADS) {
            const int d = i / (COLS / 4) * 4;
            const int c = i % (COLS / 4) * 4;
            float4 acc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float4 v = load4(&S[d + r][c]);
                acc[r] = make_float4(keep * v.x, keep * v.y, keep * v.z, keep * v.w);
            }
#pragma unroll
            for (int e = 0; e < RUN; e += 4) {
                const float4 w[4] = {load4(&D[e][c]), load4(&D[e + 1][c]), load4(&D[e + 2][c]), load4(&D[e + 3][c])};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float4 k = load4(&X[d + r][e]);
                    acc[r].x += k.x * w[0].x + k.y * w[1].x + k.z * w[2].x + k.w * w[3].x;
                    acc[r].y += k.x * w[0].y + k.y * w[1].y + k.z * w[2].y + k.w * w[3].y;
                    acc[r].z += k.x * w[0].z + k.y * w[1].z + k.z * w[2].z + k.w * w[3].z;
                    acc[r].w += k.x * w[0].w + k.y * w[1].w + k.z * w[2].w + k.w * w[3].w;
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) *reinterpret_cast<float4*>(&S[d + r][c]) = acc[r];
        }
        __syncthreads();
    }
    for (int i = me; i < DK * COLS; i += RUN_THREADS) {
        const int j = j0 + i % COLS;
        if (j < v_dim) put(st.m + static_cast<size_t>(i / COLS) * v_dim + j, S[i / COLS][i % COLS]);
    }
}

// After `delta_rule_run_kernel`: nothing is pending on its chunks' heads.
template <class T>
__global__ void settle_kernel(const unsigned int* spans, int n_spans, int slots, int n_v_heads, int k_dim, int v_dim,
                              float* state) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_spans * n_v_heads; i += gridDim.x * blockDim.x) {
        const unsigned int* s = spans + 4 * (i / n_v_heads);
        if (static_cast<int>(s[2]) >= slots || s[1] < 2) continue;
        const HeadState<T> st(state, static_cast<int>(s[2]), i % n_v_heads, n_v_heads, k_dim, v_dim);
        st.head[0] = 1.0f;
        st.head[1] = 0.0f;
    }
}

// One warp per (row, value head).
__global__ void gated_rms_norm_kernel(const float* x, const float* input, int in_width, int z_at,
                                      int n_v_heads, int v_dim, const float* weight, float eps,
                                      int rows, int sigmoid_gate, float* out) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    int lane = threadIdx.x % WARP;
    if (w >= rows * n_v_heads) return;
    int r = w / n_v_heads;
    int h = w % n_v_heads;
    const float* head = x + static_cast<size_t>(w) * v_dim;
    float squares = 0.0f;
    for (int i = lane; i < v_dim; i += WARP) squares += head[i] * head[i];
    float inv = rsqrtf(warp_sum_all(squares) / v_dim + eps);
    const float* z = input + static_cast<size_t>(r) * in_width + z_at + h * v_dim;
    for (int i = lane; i < v_dim; i += WARP)
        out[static_cast<size_t>(w) * v_dim + i] = head[i] * inv * weight[i] * (sigmoid_gate ? sigmoid(z[i]) : silu(z[i]));
}

}  // namespace

int atl_sigmoid_mul(float* x, const float* gate, int n) {
    if (n == 0) return 0;
    sigmoid_mul_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, gate, n);
    return launch_status();
}

int atl_conv1d_silu(const float* input, int in_width, int conv_dim, int kernel,
                    const float* weight, const unsigned int* spans, int n_spans, int slots,
                    int max_rows, int one_token, float* state, float* out) {
    if (kernel < 2 || kernel > MAX_KERNEL) return static_cast<int>(cudaErrorInvalidValue);
    if (n_spans == 0 || conv_dim == 0) return 0;
    const int across = blocks_for(conv_dim);
    const dim3 grid(across, n_spans);
    if (one_token) {
        conv1d_silu_kernel<<<grid, BLOCK, 0, g_stream>>>(input, in_width, conv_dim, kernel, weight,
                                                         spans, slots, max_rows, state, out);
        return launch_status();
    }
    const dim3 rows(across, (max_rows + CONV_ROWS - 1) / CONV_ROWS);
    conv1d_silu_rows_kernel<<<rows, BLOCK, 0, g_stream>>>(input, in_width, conv_dim, kernel, weight, spans, n_spans,
                                                          slots, max_rows, state, out);
    conv1d_state_kernel<<<grid, BLOCK, 0, g_stream>>>(input, in_width, conv_dim, kernel, spans, slots, max_rows,
                                                      state);
    return launch_status();
}

template <class T>
static int delta_rule(const float* conv, const float* input, int in_width, int n_k_heads, int n_v_heads, int k_dim,
                      int v_dim, int tiled, const float* a_log, const float* dt_bias, const unsigned int* spans,
                      int n_spans, int slots, int max_rows, int one_token, float* state, float* out) {
    const dim3 grid(n_v_heads, n_spans);
    const dim3 shares(n_v_heads, n_spans, (v_dim + COLS - 1) / COLS);
    int threads = (v_dim + WARP - 1) / WARP * WARP;
    switch (k_dim) {
#define DELTA_CASE(D)                                                                                              \
    case D:                                                                                                        \
        if (one_token || n_spans > 1) /* skips longer chunks */                                                    \
            delta_rule_token_kernel<D, T><<<grid, threads, 0, g_stream>>>(                                         \
                conv, input, in_width, n_k_heads, n_v_heads, v_dim, tiled, a_log, dt_bias, spans, slots, max_rows, \
                state, out);                                                                                       \
        if (!one_token) /* skips chunks of one */                                                                  \
            delta_rule_run_kernel<D, T><<<shares, RUN_THREADS, 0, g_stream>>>(                                     \
                conv, input, in_width, n_k_heads, n_v_heads, v_dim, tiled, a_log, dt_bias, spans, slots, max_rows, \
                state, out);                                                                                       \
        break;
        DELTA_CASE(16)
        DELTA_CASE(32)
        DELTA_CASE(48)
        DELTA_CASE(64)
        DELTA_CASE(80)
        DELTA_CASE(96)
        DELTA_CASE(112)
        DELTA_CASE(128)
#undef DELTA_CASE
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!one_token)
        settle_kernel<T><<<blocks_for(n_spans * n_v_heads), BLOCK, 0, g_stream>>>(spans, n_spans, slots, n_v_heads,
                                                                                  k_dim, v_dim, state);
    return launch_status();
}

int atl_gated_delta_rule(const float* conv, const float* input, int in_width, int n_k_heads,
                         int n_v_heads, int k_dim, int v_dim, int tiled, const float* a_log,
                         const float* dt_bias, const unsigned int* spans, int n_spans, int slots,
                         int max_rows, int one_token, int half, float* state, float* out) {
    if (v_dim < 1 || v_dim > 1024 || n_k_heads == 0 || n_v_heads % n_k_heads != 0)
        return static_cast<int>(cudaErrorInvalidValue);
    if (n_spans == 0) return 0;
    const auto rule = half ? delta_rule<__half> : delta_rule<float>;
    return rule(conv, input, in_width, n_k_heads, n_v_heads, k_dim, v_dim, tiled, a_log, dt_bias, spans, n_spans, slots,
                max_rows, one_token, state, out);
}

int atl_gated_rms_norm(const float* x, const float* input, int in_width, int z_at,
                       int n_v_heads, int v_dim, const float* weight, float eps, int rows,
                       int sigmoid_gate, float* out) {
    int warps = rows * n_v_heads;
    if (warps == 0) return 0;
    int blocks = (warps * WARP + BLOCK - 1) / BLOCK;
    gated_rms_norm_kernel<<<blocks, BLOCK, 0, g_stream>>>(x, input, in_width, z_at, n_v_heads,
                                                          v_dim, weight, eps, rows, sigmoid_gate, out);
    return launch_status();
}
