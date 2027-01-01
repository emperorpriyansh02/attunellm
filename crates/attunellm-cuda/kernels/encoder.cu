// Encoder operations: LayerNorm, post-norm residual, bias, GELU (BERT
// family), and im2col for a 1-D convolution (Whisper's audio stem). Each must
// match the CPU reference in attunellm-cpu.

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

// One thread per output value of im2col: output row (b, t), tap j, channel
// c reads input row t * stride - pad + j of sequence b, or zero outside it.
__global__ void im2col_kernel(const float* x, int rows, int channels, int kernel, int stride,
                              int pad, int out_rows, size_t n, float* out) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = static_cast<int>(i % channels);
    size_t r = i / channels;  // (b * out_rows + t) * kernel + j
    int j = static_cast<int>(r % kernel);
    size_t bt = r / kernel;
    int t = static_cast<int>(bt % out_rows);
    size_t b = bt / out_rows;
    int src = t * stride - pad + j;
    out[i] = (src >= 0 && src < rows) ? x[(b * rows + src) * channels + c] : 0.0f;
}

// One thread per output value of im2col_2d: output position (b, r, q), tap
// (i, j), channel c reads input position (r * stride - above + i,
// q * stride - left + j) of image b, channels last, or zero outside it.
__global__ void im2col_2d_kernel(const float* x, int rows, int cols, int channels, int kernel,
                                 int stride, int above, int left, int out_rows, int out_cols,
                                 size_t n, float* out) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = static_cast<int>(i % channels);
    size_t rest = i / channels;
    int taps = kernel * kernel;
    int t = static_cast<int>(rest % taps);
    size_t pos = rest / taps;  // (b * out_rows + r) * out_cols + q
    int q = static_cast<int>(pos % out_cols);
    size_t br = pos / out_cols;
    int r = static_cast<int>(br % out_rows);
    size_t b = br / out_rows;
    int sr = r * stride - above + t / kernel;
    int sc = q * stride - left + t % kernel;
    bool inside = sr >= 0 && sr < rows && sc >= 0 && sc < cols;
    out[i] = inside ? x[((b * rows + sr) * cols + sc) * channels + c] : 0.0f;
}

}  // namespace

int atl_im2col_2d(const float* x, int batch, int rows, int cols, int channels, int kernel,
                  int stride, int above, int left, int out_rows, int out_cols, float* out) {
    size_t n = static_cast<size_t>(batch) * out_rows * out_cols * kernel * kernel * channels;
    if (n == 0) return 0;
    im2col_2d_kernel<<<static_cast<unsigned int>((n + BLOCK - 1) / BLOCK), BLOCK, 0, g_stream>>>(
        x, rows, cols, channels, kernel, stride, above, left, out_rows, out_cols, n, out);
    return launch_status();
}

int atl_im2col(const float* x, int batch, int rows, int channels, int kernel, int stride, int pad,
               int out_rows, float* out) {
    size_t n = static_cast<size_t>(batch) * out_rows * kernel * channels;
    if (n == 0) return 0;
    im2col_kernel<<<static_cast<unsigned int>((n + BLOCK - 1) / BLOCK), BLOCK, 0, g_stream>>>(
        x, rows, channels, kernel, stride, pad, out_rows, n, out);
    return launch_status();
}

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

__global__ void softcap_kernel(float* x, int n, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

int atl_softcap(float* x, int n, float cap) {
    if (n == 0) return 0;
    softcap_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, n, cap);
    return launch_status();
}

int atl_gelu(float* x, int n, int tanh_form) {
    if (n == 0) return 0;
    gelu_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, n, tanh_form);
    return launch_status();
}
