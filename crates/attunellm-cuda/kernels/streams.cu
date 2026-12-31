// Hyper-connections and the n-gram embedding's gate and convolution (Qwen4).
// Each must match the CPU reference in attunellm-cpu/src/streams.rs. A row is
// `count` streams of `width` values side by side.

#include "common.cuh"

namespace {

__device__ inline float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// One block per stream and row: x += 2 sigmoid(gain / count) y first, if there
// is a y (a row of one stream), then the RMSNorm.
__global__ void stream_norm_kernel(float* x, const float* y, const float* gains, int at, int stride, int count,
                                   int width, const float* weight, float eps, float* out) {
    const int s = blockIdx.x, r = blockIdx.y;
    const size_t from = (static_cast<size_t>(r) * count + s) * width;
    float* xs = x + from;
    float* os = out + from;
    const float* w = weight + static_cast<size_t>(s) * width;
    const float* yr = y == nullptr ? nullptr : y + static_cast<size_t>(r) * width;
    const float gain = y == nullptr ? 0.0f : 2.0f * sigmoid(gains[static_cast<size_t>(r) * stride + at + s] / count);
    float squares = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = xs[i];
        if (yr != nullptr) {
            v += gain * yr[i];
            xs[i] = v;
        }
        squares += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(squares) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) os[i] = xs[i] * inv * w[i];
}

__global__ void add_streams_kernel(float* x, const float* y, const float* gains, int at, int stride, int count,
                                   int width) {
    const int s = blockIdx.x, r = blockIdx.y;
    float* xs = x + (static_cast<size_t>(r) * count + s) * width;
    const float gain = 2.0f * sigmoid(gains[static_cast<size_t>(r) * stride + at + s] / count);
    for (int i = threadIdx.x; i < width; i += blockDim.x) xs[i] += gain * y[static_cast<size_t>(r) * width + i];
}

__global__ void stream_rank_kernel(const float* low, int rank, int stride, int count, int n, float* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = silu(low[static_cast<size_t>(i / rank) * stride + i % rank] / count);
}

// One thread per value of a row of one stream.
__global__ void mix_streams_kernel(const float* gate, const float* x, int count, int width, int n, float* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const size_t at = static_cast<size_t>(i / width) * count * width + i % width;
        float sum = 0.0f;
        for (int s = 0; s < count; ++s) {
            const size_t v = at + static_cast<size_t>(s) * width;
            sum += sigmoid(gate[v]) * x[v];
        }
        out[i] = sum / count;
    }
}

// One block per stream and row.
__global__ void gate_streams_kernel(const float* key, const float* query, const float* value, int count, int width,
                                    float* out) {
    const int s = blockIdx.x, r = blockIdx.y;
    const size_t from = (static_cast<size_t>(r) * count + s) * width;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) dot += key[from + i] * query[from + i];
    const float g = block_sum(dot) / sqrtf(static_cast<float>(width));
    const float root = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float gate = sigmoid(g > 0.0f ? root : g < 0.0f ? -root : 0.0f);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        out[from + i] = gate * value[static_cast<size_t>(r) * width + i];
}

// The chunk (`spans`, 4 values each) that `row` is in; -1 if none.
__device__ inline int span_of(const unsigned int* spans, int n_spans, int row) {
    for (int i = 0; i < n_spans; ++i) {
        const unsigned int first = spans[4 * i];
        if (static_cast<unsigned int>(row) >= first && static_cast<unsigned int>(row) - first < spans[4 * i + 1])
            return i;
    }
    return -1;
}

// out += silu(conv(x)): one block per row and 256 channels. The rows before a
// chunk come from its slot's `reach` rows of state, the oldest first.
__global__ void causal_conv1d_kernel(const float* x, const float* weight, int channels, int kernel, int dilation,
                                     const unsigned int* spans, int n_spans, int slots, const float* state,
                                     float* out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (ch >= channels) return;
    // One chunk a row, nearly always, and then it is the row's own.
    const bool own = row < n_spans && spans[4 * row] == static_cast<unsigned int>(row);
    const int i = own ? row : span_of(spans, n_spans, row);
    if (i < 0) return;
    const unsigned int* s = spans + 4 * i;
    if (s[2] >= static_cast<unsigned int>(slots)) return;
    const int first = static_cast<int>(s[0]);
    const int reach = (kernel - 1) * dilation;
    const float* st = state + static_cast<size_t>(s[2]) * reach * channels;
    float sum = 0.0f;
    for (int j = 0; j < kernel; ++j) {
        const int at = row - (kernel - 1 - j) * dilation;
        float v = 0.0f;
        if (at >= first)
            v = x[static_cast<size_t>(at) * channels + ch];
        else if (s[3] == 0)
            v = st[static_cast<size_t>(at - first + reach) * channels + ch];
        sum += weight[static_cast<size_t>(ch) * kernel + j] * v;
    }
    out[static_cast<size_t>(row) * channels + ch] += silu(sum);
}

// Each chunk's last `reach` rows, once every row is done.
__global__ void causal_state_kernel(const float* x, int channels, int reach, const unsigned int* spans, int slots,
                                    int max_rows, float* state) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int* s = spans + 4 * blockIdx.y;
    if (ch >= channels || s[2] >= static_cast<unsigned int>(slots)) return;
    const int first = static_cast<int>(s[0]);
    if (first >= max_rows) return;
    const int n = min(static_cast<int>(s[1]), max_rows - first);
    float* st = state + static_cast<size_t>(s[2]) * reach * channels + ch;
    for (int j = 0; j < reach; ++j) {
        const int at = n - reach + j;  // of the chunk's rows; before them, the state's row j + n > j
        float v = 0.0f;
        if (at >= 0)
            v = x[static_cast<size_t>(first + at) * channels + ch];
        else if (s[3] == 0)
            v = st[static_cast<size_t>(j + n) * channels];
        st[static_cast<size_t>(j) * channels] = v;
    }
}

}  // namespace

int atl_stream_norm(const float* x, int count, int width, const float* weight, float eps, int rows, float* out) {
    if (rows == 0) return 0;
    const dim3 grid(count, rows);
    stream_norm_kernel<<<grid, BLOCK, 0, g_stream>>>(const_cast<float*>(x), nullptr, nullptr, 0, 0, count, width,
                                                     weight, eps, out);
    return launch_status();
}

int atl_add_streams(float* x, const float* y, const float* gains, int at, int stride, int count, int width,
                    const float* weight, float eps, int rows, float* out) {
    if (rows == 0) return 0;
    const dim3 grid(count, rows);
    if (weight == nullptr) {
        add_streams_kernel<<<grid, BLOCK, 0, g_stream>>>(x, y, gains, at, stride, count, width);
    } else {
        stream_norm_kernel<<<grid, BLOCK, 0, g_stream>>>(x, y, gains, at, stride, count, width, weight, eps, out);
    }
    return launch_status();
}

int atl_stream_rank(const float* low, int rank, int stride, int count, int rows, float* out) {
    if (rows == 0) return 0;
    const int n = rows * rank;
    stream_rank_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(low, rank, stride, count, n, out);
    return launch_status();
}

int atl_mix_streams(const float* gate, const float* x, int count, int width, int rows, float* out) {
    if (rows == 0) return 0;
    const int n = rows * width;
    mix_streams_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(gate, x, count, width, n, out);
    return launch_status();
}

int atl_gate_streams(const float* key, const float* query, const float* value, int count, int width, int rows,
                     float* out) {
    if (rows == 0) return 0;
    const dim3 grid(count, rows);
    gate_streams_kernel<<<grid, BLOCK, 0, g_stream>>>(key, query, value, count, width, out);
    return launch_status();
}

int atl_add_causal_conv1d(const float* x, const float* weight, int channels, int kernel, int dilation,
                          const unsigned int* spans, int n_spans, int slots, int rows, float* state, float* out) {
    if (rows == 0 || n_spans == 0) return 0;
    const int across = (channels + BLOCK - 1) / BLOCK;
    const dim3 grid(across, rows);
    causal_conv1d_kernel<<<grid, BLOCK, 0, g_stream>>>(x, weight, channels, kernel, dilation, spans, n_spans, slots,
                                                       state, out);
    const dim3 states(across, n_spans);
    causal_state_kernel<<<states, BLOCK, 0, g_stream>>>(x, channels, (kernel - 1) * dilation, spans, slots, rows,
                                                        state);
    return launch_status();
}
