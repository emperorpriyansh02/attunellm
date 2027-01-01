// RecurrentGemma's recurrent unit. It must match the CPU reference in
// attunellm-cpu/src/griffin.rs. Chunks come as `spans`, as in deltanet.cu.

#include "common.cuh"

namespace {

__device__ inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

constexpr int MAX_TAPS = 8;
constexpr int MAX_BLOCK = 1024;  // channels of a gate's block

// A chunk's rows, clamped to the buffers' `max_rows`.
__device__ inline int span_rows(const unsigned int* s, int max_rows) {
    int first = static_cast<int>(s[0]);
    int n = static_cast<int>(s[1]);
    return first >= max_rows ? 0 : (n < max_rows - first ? n : max_rows - first);
}

// The causal convolution: one thread per (chunk, channel), which keeps the
// last taps - 1 inputs. state: slots x (taps - 1) x width, oldest first.
__global__ void lru_conv_kernel(const float* x, int width, int taps, const float* weight,
                                const float* bias, const unsigned int* spans, int slots,
                                int max_rows, float* state, float* y) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const unsigned int* s = spans + 4 * blockIdx.y;
    size_t first = s[0];
    int n = span_rows(s, max_rows);
    int slot = static_cast<int>(s[2]);
    if (slot >= slots) return;
    int keep = taps - 1;
    float* st = state + static_cast<size_t>(slot) * keep * width + c;
    float window[MAX_TAPS - 1];
    float w[MAX_TAPS];
    for (int j = 0; j < taps; ++j) w[j] = weight[c * taps + j];
    for (int j = 0; j < keep; ++j) window[j] = s[3] == 0 ? st[static_cast<size_t>(j) * width] : 0.0f;
    float b = bias[c];
    for (int t = 0; t < n; ++t) {
        float in = x[(first + t) * width + c];
        float acc = 0.0f;
        for (int j = 0; j < keep; ++j) acc += w[j] * window[j];
        y[(first + t) * width + c] = acc + w[keep] * in + b;
        for (int j = 0; j + 1 < keep; ++j) window[j] = window[j + 1];
        window[keep - 1] = in;
    }
    for (int j = 0; j < keep; ++j) st[static_cast<size_t>(j) * width] = window[j];
}

// Both gates of every row: one block per (row, block of a gate), whose input
// is in shared memory; weights [from][to], read along their rows.
__global__ void lru_gates_kernel(const float* y, int width, int blocks, int block,
                                 const float* weights, const float* bias, float* gates) {
    extern __shared__ float from[];
    int b = blockIdx.x % blocks;
    size_t row = blockIdx.y;
    const float* in = y + row * width + static_cast<size_t>(b) * block;
    for (int i = threadIdx.x; i < block; i += blockDim.x) from[i] = in[i];
    __syncthreads();
    const float* w = weights + static_cast<size_t>(blockIdx.x) * block * block;
    size_t at = static_cast<size_t>(blockIdx.x) * block;
    for (int to = threadIdx.x; to < block; to += blockDim.x) {
        float acc = bias[at + to];
        for (int i = 0; i < block; ++i) acc += from[i] * w[static_cast<size_t>(i) * block + to];
        gates[row * 2 * width + at + to] = sigmoid(acc);
    }
}

// The recurrence: one thread per (chunk, channel).
__global__ void lru_scan_kernel(const float* y, const float* gates, int width, const float* decay,
                                const unsigned int* spans, int slots, int max_rows, float* state,
                                float* out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const unsigned int* s = spans + 4 * blockIdx.y;
    size_t first = s[0];
    int n = span_rows(s, max_rows);
    int slot = static_cast<int>(s[2]);
    if (slot >= slots) return;
    float* st = state + static_cast<size_t>(slot) * width + c;
    bool fresh = s[3] != 0;
    float h = fresh ? 0.0f : *st;
    float open = decay[c];
    for (int t = 0; t < n; ++t) {
        size_t row = first + t;
        const float* g = gates + row * 2 * width;
        float in = y[row * width + c] * g[c];
        float leak = open * g[width + c];
        h = fresh && t == 0 ? in : expf(leak) * h + sqrtf(-expm1f(2.0f * leak)) * in;
        out[row * width + c] = h;
    }
    *st = h;
}

}  // namespace

int atl_rg_lru(const float* x, int width, int blocks, int taps, const float* conv,
               const float* conv_bias, const float* gates, const float* gate_bias,
               const float* decay, const unsigned int* spans, int n_spans, int slots, int rows,
               float* conv_state, float* state, float* scratch, float* out) {
    if (rows == 0 || n_spans == 0) return 0;
    int block = width / blocks;
    if (taps < 2 || taps > MAX_TAPS || block > MAX_BLOCK)
        return static_cast<int>(cudaErrorInvalidValue);
    float* y = scratch;
    float* opened = scratch + static_cast<size_t>(rows) * width;
    dim3 channels((width + BLOCK - 1) / BLOCK, n_spans);
    lru_conv_kernel<<<channels, BLOCK, 0, g_stream>>>(x, width, taps, conv, conv_bias, spans,
                                                      slots, rows, conv_state, y);
    dim3 each(2 * blocks, rows);
    lru_gates_kernel<<<each, BLOCK, block * sizeof(float), g_stream>>>(y, width, blocks, block,
                                                                      gates, gate_bias, opened);
    lru_scan_kernel<<<channels, BLOCK, 0, g_stream>>>(y, opened, width, decay, spans, slots, rows,
                                                      state, out);
    return launch_status();
}
