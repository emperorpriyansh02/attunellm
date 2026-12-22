// Encoder (BERT-family) operations: LayerNorm, post-norm residual, bias,
// GELU. Each must match the CPU reference in attunellm-cpu.

#include "common.cuh"

namespace {

// One block per row: mean, then variance (two passes over the row, which
// stays in L1/L2), then the scaled and shifted values. `add` (may be null)
// is added to `x` first, and the sum is what is normed (post-norm residual).
__global__ void layer_norm_kernel(const float* x, const float* add, const float* weight,
                                  const float* bias, float eps, float* out, int n) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    const float* ar = add != nullptr ? add + static_cast<size_t>(blockIdx.x) * n : nullptr;
    float* or_ = out + static_cast<size_t>(blockIdx.x) * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += xr[i] + (ar ? ar[i] : 0.0f);
    float mean = block_sum(sum) / n;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float d = xr[i] + (ar ? ar[i] : 0.0f) - mean;
        sq += d * d;
    }
    float inv = rsqrtf(block_sum(sq) / n + eps);
    // In place (out == x) is safe: every read of the row is done above.
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] + (ar ? ar[i] : 0.0f);
        or_[i] = (v - mean) * inv * weight[i] + bias[i];
    }
}

__global__ void bias_add_kernel(float* x, const float* bias, int cols, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += bias[i % cols];
}

__global__ void gelu_kernel(float* x, int n, int tanh_form) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = x[i];
    if (tanh_form) {
        const float k = 0.7978845608028654f;  // sqrt(2 / pi)
        x[i] = 0.5f * a * (1.0f + tanhf(k * (a + 0.044715f * a * a * a)));
    } else {
        x[i] = 0.5f * a * (1.0f + erff(a * 0.7071067811865476f));
    }
}

}  // namespace

int atl_layer_norm(const float* x, const float* add, const float* weight, const float* bias,
                   float eps, int rows, int n, float* out) {
    if (rows == 0) return 0;
    layer_norm_kernel<<<rows, BLOCK, 0, g_stream>>>(x, add, weight, bias, eps, out, n);
    return launch_status();
}

int atl_bias_add(float* x, const float* bias, int rows, int cols) {
    size_t n = static_cast<size_t>(rows) * cols;
    if (n == 0) return 0;
    bias_add_kernel<<<static_cast<unsigned int>((n + BLOCK - 1) / BLOCK), BLOCK, 0, g_stream>>>(
        x, bias, cols, n);
    return launch_status();
}

int atl_gelu(float* x, int n, int tanh_form) {
    if (n == 0) return 0;
    gelu_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, n, tanh_form);
    return launch_status();
}
