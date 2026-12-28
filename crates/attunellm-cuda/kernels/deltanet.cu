// Qwen3.5's Gated DeltaNet and attention output gate. Each must match the
// CPU reference in attunellm-cpu/src/deltanet.rs.
//
// A step's rows come in chunks, `spans` (4 values each: first row, rows,
// state slot, 1 if the chunk starts its sequence). A chunk's rows are
// consecutive tokens of one sequence, so the convolution and the delta rule
// walk them in order, carrying the slot's state from one token to the next
// and from one step to the next.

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

// One thread per (chunk, channel): the window of the last kernel - 1 inputs
// stays in registers while the chunk's tokens go by.
// Each chunk's rows, clamped to the buffers' `max_rows`.
__device__ inline int span_rows(const unsigned int* s, int max_rows) {
    int first = static_cast<int>(s[0]);
    int n = static_cast<int>(s[1]);
    return first >= max_rows ? 0 : (n < max_rows - first ? n : max_rows - first);
}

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

// The state of a value head is `scale` times the sum of a k_dim x v_dim matrix
// M and up to PENDING outer products k_c x w_c not yet added to it. One token
// decays the state and adds one outer product: with these kept apart, it
// reads M once and writes k_dim + v_dim values, where rewriting M took most of
// Qwen3.5's time (22 of 36 ms a step for 64 sequences of the 0.8B on a T4).
// Every PENDING-th token, a sequence's first, and any token when `scale` gets
// small, adds them to M.
//
// A slot holds its heads' matrices, then each head's scale, number of pending
// products, two spare values, and their k_c and w_c.
constexpr int PENDING = 8;       // must match PENDING in src/deltanet.rs
constexpr int PENDING_HEAD = 4;  // must match PENDING_HEAD there
constexpr float SCALE_MIN = 1.0f / 64.0f;

struct HeadState {
    float* m;     // [k_dim][v_dim]
    float* head;  // scale, count
    float* k;     // [PENDING][k_dim]
    float* w;     // [PENDING][v_dim]
    __device__ HeadState(float* state, int slot, int h, int heads, int k_dim, int v_dim) {
        const size_t per = static_cast<size_t>(k_dim) * v_dim;
        const size_t more = PENDING_HEAD + static_cast<size_t>(PENDING) * (k_dim + v_dim);
        float* at = state + slot * heads * (per + more);
        m = at + h * per;
        head = at + heads * per + h * more;
        k = head + PENDING_HEAD;
        w = k + PENDING * k_dim;
    }
};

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
template <int DK>
__global__ void delta_rule_token_kernel(const float* conv, const float* input, int in_width,
                                        int n_k_heads, int n_v_heads, int v_dim,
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
    const int kh = h / (n_v_heads / n_k_heads);
    const int key_dim = n_k_heads * DK;
    const int conv_dim = 2 * key_dim + n_v_heads * v_dim;
    const HeadState st(state, slot, h, n_v_heads, DK, v_dim);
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
            for (int i = 0; i < AHEAD; ++i) v[i] = st.m[static_cast<size_t>(i0 + i) * v_dim + j];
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
            float* at = st.m + static_cast<size_t>(i) * v_dim + j;
            float sum = fresh ? 0.0f : *at;
#pragma unroll
            for (int c = 0; c < PENDING; ++c)
                if (c < count) sum += kc[c][i] * wc[c];
            *at = now * sum + k[i] * k_inv * delta;
        }
    }
    if (threadIdx.x == 0) {
        st.head[0] = 1.0f;
        st.head[1] = 0.0f;
    }
}

// Chunks of any length: one block per (value head, chunk), one thread per
// column j of the head's k_dim x v_dim state, which stays in registers for the chunk. For each
// token: q and k (of the shared key head) go to shared memory, every thread
// takes their norms, decays its column, recalls S^T k, writes the
// correction, and reads S^T q.
template <int DK>
__global__ void gated_delta_rule_kernel(const float* conv, const float* input, int in_width,
                                        int n_k_heads, int n_v_heads, int v_dim,
                                        const float* a_log, const float* dt_bias,
                                        const unsigned int* spans, int slots, int max_rows,
                                        float* state, float* out) {
    __shared__ float q[DK];
    __shared__ float k[DK];
    __shared__ float kc[PENDING][DK];
    int h = blockIdx.x;
    const unsigned int* s = spans + 4 * blockIdx.y;
    int first = static_cast<int>(s[0]);
    int n = span_rows(s, max_rows);
    int slot = static_cast<int>(s[2]);
    if (slot >= slots) return;  // the whole block leaves together
    int j = threadIdx.x;
    bool col = j < v_dim;
    int rep = n_v_heads / n_k_heads;
    int kh = h / rep;
    int key_dim = n_k_heads * DK;
    int conv_dim = 2 * key_dim + n_v_heads * v_dim;
    int b_at = conv_dim + n_v_heads * v_dim;
    const HeadState st(state, slot, h, n_v_heads, DK, v_dim);
    // The products still pending are added to the matrix first, in place: S
    // then comes from it in one read.
    if (s[3] == 0 && st.head[1] > 0.0f) {
        const float at = st.head[0];
        const int count = min(static_cast<int>(st.head[1]), PENDING);
        for (int i = threadIdx.x; i < PENDING * DK; i += blockDim.x) kc[i / DK][i % DK] = st.k[i];
        __syncthreads();
        if (col) {
            float w[PENDING];
#pragma unroll
            for (int c = 0; c < PENDING; ++c) w[c] = c < count ? st.w[c * v_dim + j] : 0.0f;
#pragma unroll 4
            for (int i = 0; i < DK; ++i) {
                float sum = st.m[i * v_dim + j];
#pragma unroll
                for (int c = 0; c < PENDING; ++c)
                    if (c < count) sum += kc[c][i] * w[c];
                st.m[i * v_dim + j] = at * sum;
            }
        }
        __syncthreads();
    }
    float S[DK];
#pragma unroll
    for (int i = 0; i < DK; ++i) S[i] = col && s[3] == 0 ? st.m[i * v_dim + j] : 0.0f;
    float scale = rsqrtf(static_cast<float>(DK));
    for (int t = 0; t < n; ++t) {
        size_t row = static_cast<size_t>(first + t);
        const float* cr = conv + row * conv_dim;
        for (int i = threadIdx.x; i < DK; i += blockDim.x) {
            q[i] = cr[kh * DK + i];
            k[i] = cr[key_dim + kh * DK + i];
        }
        __syncthreads();
        float qq = 0.0f;
        float kk = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            qq += q[i] * q[i];
            kk += k[i] * k[i];
        }
        float q_inv = rsqrtf(qq + 1e-6f) * scale;
        float k_inv = rsqrtf(kk + 1e-6f);
        const float* ir = input + row * in_width;
        const DeltaGates gates(ir, b_at, n_v_heads, h, a_log, dt_bias);
        float v = col ? cr[2 * key_dim + h * v_dim + j] : 0.0f;
        float recall = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            S[i] *= gates.decay;
            recall += S[i] * k[i];
        }
        float delta = (v - recall * k_inv) * gates.beta;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            S[i] += k[i] * k_inv * delta;
            o += S[i] * q[i];
        }
        if (col) out[row * n_v_heads * v_dim + h * v_dim + j] = o * q_inv;
        __syncthreads();  // q and k are rewritten for the next token
    }
    if (col) {
#pragma unroll
        for (int i = 0; i < DK; ++i) st.m[i * v_dim + j] = S[i];
    }
    if (threadIdx.x == 0) {
        st.head[0] = 1.0f;
        st.head[1] = 0.0f;
    }
}

// One warp per (row, value head).
__global__ void gated_rms_norm_kernel(const float* x, const float* input, int in_width, int z_at,
                                      int n_v_heads, int v_dim, const float* weight, float eps,
                                      int rows, float* out) {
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
        out[static_cast<size_t>(w) * v_dim + i] = head[i] * inv * weight[i] * silu(z[i]);
}

}  // namespace

int atl_sigmoid_mul(float* x, const float* gate, int n) {
    if (n == 0) return 0;
    sigmoid_mul_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, gate, n);
    return launch_status();
}

int atl_conv1d_silu(const float* input, int in_width, int conv_dim, int kernel,
                    const float* weight, const unsigned int* spans, int n_spans, int slots,
                    int max_rows, float* state, float* out) {
    if (kernel < 2 || kernel > MAX_KERNEL) return static_cast<int>(cudaErrorInvalidValue);
    if (n_spans == 0 || conv_dim == 0) return 0;
    dim3 grid((conv_dim + BLOCK - 1) / BLOCK, n_spans);
    conv1d_silu_kernel<<<grid, BLOCK, 0, g_stream>>>(input, in_width, conv_dim, kernel, weight,
                                                     spans, slots, max_rows, state, out);
    return launch_status();
}

int atl_gated_delta_rule(const float* conv, const float* input, int in_width, int n_k_heads,
                         int n_v_heads, int k_dim, int v_dim, const float* a_log,
                         const float* dt_bias, const unsigned int* spans, int n_spans, int slots,
                         int max_rows, int one_token, float* state, float* out) {
    if (v_dim < 1 || v_dim > 1024 || n_k_heads == 0 || n_v_heads % n_k_heads != 0)
        return static_cast<int>(cudaErrorInvalidValue);
    if (n_spans == 0) return 0;
    dim3 grid(n_v_heads, n_spans);
    int threads = (v_dim + WARP - 1) / WARP * WARP;
    switch (k_dim) {
#define DELTA_CASE(D)                                                                         \
    case D:                                                                                   \
        if (one_token)                                                                        \
            delta_rule_token_kernel<D><<<grid, threads, 0, g_stream>>>(                       \
                conv, input, in_width, n_k_heads, n_v_heads, v_dim, a_log, dt_bias, spans,     \
                slots, max_rows, state, out);                                                 \
        else                                                                                  \
            gated_delta_rule_kernel<D><<<grid, threads, 0, g_stream>>>(                       \
                conv, input, in_width, n_k_heads, n_v_heads, v_dim, a_log, dt_bias, spans,     \
                slots, max_rows, state, out);                                                 \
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
    return launch_status();
}

int atl_gated_rms_norm(const float* x, const float* input, int in_width, int z_at,
                       int n_v_heads, int v_dim, const float* weight, float eps, int rows,
                       float* out) {
    int warps = rows * n_v_heads;
    if (warps == 0) return 0;
    int blocks = (warps * WARP + BLOCK - 1) / BLOCK;
    gated_rms_norm_kernel<<<blocks, BLOCK, 0, g_stream>>>(x, input, in_width, z_at, n_v_heads,
                                                          v_dim, weight, eps, rows, out);
    return launch_status();
}
