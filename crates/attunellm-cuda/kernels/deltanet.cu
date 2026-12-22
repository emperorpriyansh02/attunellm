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

// One block per (value head, chunk), one thread per column j of the head's
// k_dim x v_dim state, which stays in registers for the chunk. For each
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
    float* m = state + (static_cast<size_t>(slot) * n_v_heads + h) * DK * v_dim;
    float S[DK];
#pragma unroll
    for (int i = 0; i < DK; ++i) S[i] = col && s[3] == 0 ? m[i * v_dim + j] : 0.0f;
    float a_scale = -expf(a_log[h]);
    float bias = dt_bias[h];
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
        float beta = sigmoid(ir[b_at + h]);
        float decay = expf(a_scale * softplus(ir[b_at + n_v_heads + h] + bias));
        float v = col ? cr[2 * key_dim + h * v_dim + j] : 0.0f;
        float recall = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            S[i] *= decay;
            recall += S[i] * k[i];
        }
        float delta = (v - recall * k_inv) * beta;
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
        for (int i = 0; i < DK; ++i) m[i * v_dim + j] = S[i];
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
                         int max_rows, float* state, float* out) {
    if (v_dim < 1 || v_dim > 1024 || n_k_heads == 0 || n_v_heads % n_k_heads != 0)
        return static_cast<int>(cudaErrorInvalidValue);
    if (n_spans == 0) return 0;
    dim3 grid(n_v_heads, n_spans);
    int threads = (v_dim + WARP - 1) / WARP * WARP;
    switch (k_dim) {
#define DELTA_CASE(D)                                                                         \
    case D:                                                                                   \
        gated_delta_rule_kernel<D><<<grid, threads, 0, g_stream>>>(                           \
            conv, input, in_width, n_k_heads, n_v_heads, v_dim, a_log, dt_bias, spans, slots,  \
            max_rows, state, out);                                                            \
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
