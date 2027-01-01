// FastConformer's ops (Parakeet, IndicConformer): ReLU and SiLU, depthwise
// convolutions over time and over images, and attention with Transformer-XL's
// relative positions. Each matches attunellm-cpu's conformer.rs.

#include "common.cuh"

__global__ void activate_kernel(float* x, int n, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = act == 0 ? fmaxf(v, 0.0f) : v / (1.0f + expf(-v));
}

// GroupNorm with a group per channel. A block takes 32 channels; its 32 x 8
// threads read rows of those channels side by side (coalesced), each of the
// 8 rows of threads every 8th row; the sums meet in shared memory. Two
// passes (mean, then variance) and a write.
constexpr int CN_CH = 32, CN_ROWS = 8;

__global__ void channel_norm_kernel(const float* x, int rows, int channels, const float* weight,
                                    const float* bias, float eps, float* out) {
    __shared__ float part[CN_ROWS][CN_CH];
    __shared__ float mean_s[CN_CH], inv_s[CN_CH];
    int tx = threadIdx.x % CN_CH, ty = threadIdx.x / CN_CH;
    int c = blockIdx.x * CN_CH + tx;
    bool in = c < channels;
    float sum = 0.0f;
    if (in)
        for (int r = ty; r < rows; r += CN_ROWS) sum += x[static_cast<size_t>(r) * channels + c];
    part[ty][tx] = sum;
    __syncthreads();
    if (ty == 0) {
        float t = 0.0f;
        for (int k = 0; k < CN_ROWS; ++k) t += part[k][tx];
        mean_s[tx] = t / rows;
    }
    __syncthreads();
    float mean = mean_s[tx], sq = 0.0f;
    if (in)
        for (int r = ty; r < rows; r += CN_ROWS) {
            float d = x[static_cast<size_t>(r) * channels + c] - mean;
            sq += d * d;
        }
    part[ty][tx] = sq;
    __syncthreads();
    if (ty == 0) {
        float t = 0.0f;
        for (int k = 0; k < CN_ROWS; ++k) t += part[k][tx];
        inv_s[tx] = rsqrtf(t / rows + eps);
    }
    __syncthreads();
    if (!in) return;
    float inv = inv_s[tx], wc = weight[c], bc = bias[c];
    for (int r = ty; r < rows; r += CN_ROWS) {
        size_t k = static_cast<size_t>(r) * channels + c;
        out[k] = (x[k] - mean) * inv * wc + bc;
    }
}

// A grouped convolution over rows, `same` length, within each row's window.
// A block of GC_THREADS computes GC_ROWS rows x GC_OUT output channels of one
// group; the taps go by in chunks (4, 2 or 1: the largest whose tiles fit
// the 63 KB of shared memory the kernel asks for, 64 KB a block on a T4 less
// its row bounds): the chunk's input rows of the group and its weights wait
// in shared memory. Each thread keeps 4 rows x 4 outputs in registers, so 4 input and
// 4 weight loads feed 16 multiply-adds; its rows are 32 apart (a warp's
// threads read rows n floats apart, not 4n), its outputs a warp's own
// (the weights are broadcast). Inputs outside a row's window count as zeros.
// Groups of up to 112 inputs fit (wav2vec2 base 48, large 64, MMS-1B 80, the
// last with 4 taps a chunk).
constexpr int GC_THREADS = 128, GC_ROWS = 128, GC_OUT = 16, GC_MAX_IN = 112;
constexpr size_t GC_SMEM = 63 * 1024;
constexpr int GC_TR = 4, GC_TO = 4;  // rows and outputs a thread

__global__ void grouped_conv1d_kernel(const float* x, const float* w, const float* bias,
                                      const unsigned int* bounds, int rows, int channels, int groups,
                                      int kernel, int chunk, float* out) {
    extern __shared__ float smem[];
    int n = channels / groups;
    int g = blockIdx.y, o0 = blockIdx.z * GC_OUT, t0 = blockIdx.x * GC_ROWS;
    int half = kernel / 2;
    float* xs = smem;                              // (GC_ROWS + chunk - 1) x n
    float* ws = xs + (GC_ROWS + chunk - 1) * n;    // GC_OUT x n x chunk
    __shared__ int first_s[GC_ROWS], end_s[GC_ROWS];
    int rg = threadIdx.x % 32, og = threadIdx.x / 32;  // rows rg + 32k, outputs og*4 + q
    for (int r = threadIdx.x; r < GC_ROWS; r += GC_THREADS) {
        int t = t0 + r;
        first_s[r] = t < rows ? static_cast<int>(bounds[2 * t]) : 0;
        end_s[r] = t < rows ? static_cast<int>(bounds[2 * t + 1]) : 0;
    }
    float acc[GC_TR][GC_TO];
    for (int q = 0; q < GC_TO; ++q) {
        int o = o0 + og * GC_TO + q;
        float b0 = o < n ? bias[g * n + o] : 0.0f;
        for (int k = 0; k < GC_TR; ++k) acc[k][q] = b0;
    }
    __syncthreads();
    for (int j0 = 0; j0 < kernel; j0 += chunk) {
        int taps = min(chunk, kernel - j0);
        int span = GC_ROWS + taps - 1;
        for (int e = threadIdx.x; e < span * n; e += GC_THREADS) {
            int rr = e / n, i = e % n;
            int s = t0 - half + j0 + rr;
            xs[e] = (s >= 0 && s < rows) ? x[static_cast<size_t>(s) * channels + g * n + i] : 0.0f;
        }
        for (int e = threadIdx.x; e < GC_OUT * n * chunk; e += GC_THREADS) {
            int oo = e / (n * chunk), rem = e % (n * chunk), i = rem / chunk, jj = rem % chunk;
            ws[e] = (o0 + oo < n && jj < taps)
                        ? w[(static_cast<size_t>(g * n + o0 + oo) * n + i) * kernel + j0 + jj]
                        : 0.0f;
        }
        __syncthreads();
        for (int jj = 0; jj < taps; ++jj) {
            // Which of this thread's rows may read this tap (their windows).
            bool ok[GC_TR];
            for (int k = 0; k < GC_TR; ++k) {
                int r = rg + 32 * k, s = t0 + r - half + j0 + jj;
                ok[k] = t0 + r < rows && s >= first_s[r] && s < end_s[r];
            }
            const float* wq = ws + (og * GC_TO) * n * chunk + jj;
            for (int i = 0; i < n; ++i) {
                float xv[GC_TR], wv[GC_TO];
                for (int k = 0; k < GC_TR; ++k) xv[k] = ok[k] ? xs[(rg + 32 * k + jj) * n + i] : 0.0f;
                for (int q = 0; q < GC_TO; ++q) wv[q] = wq[(q * n + i) * chunk];
                for (int k = 0; k < GC_TR; ++k)
                    for (int q = 0; q < GC_TO; ++q) acc[k][q] += xv[k] * wv[q];
            }
        }
        __syncthreads();
    }
    for (int k = 0; k < GC_TR; ++k) {
        int t = t0 + rg + 32 * k;
        if (t >= rows) continue;
        for (int q = 0; q < GC_TO; ++q) {
            int o = o0 + og * GC_TO + q;
            if (o < n) out[static_cast<size_t>(t) * channels + g * n + o] = acc[k][q];
        }
    }
}

// One thread per (row, unit) of an LSTM cell step.
__global__ void lstm_cell_kernel(const float* gates, int rows, int hidden, float* c, float* h) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * hidden) return;
    size_t r = i / hidden, k = i % hidden;
    const float* g = gates + r * 4 * hidden;
    float in = 1.0f / (1.0f + expf(-g[k]));
    float forget = 1.0f / (1.0f + expf(-g[hidden + k]));
    float cell = tanhf(g[2 * hidden + k]);
    float out = 1.0f / (1.0f + expf(-g[3 * hidden + k]));
    float next = forget * c[i] + in * cell;
    c[i] = next;
    h[i] = out * tanhf(next);
}

// One thread per (row, channel); the row reads only rows of its window.
__global__ void depthwise_conv1d_kernel(const float* x, const float* w, const float* bias,
                                        const unsigned int* bounds, int rows, int channels,
                                        int kernel, float* out) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * channels) return;
    int t = static_cast<int>(i / channels);
    int c = static_cast<int>(i % channels);
    int first = static_cast<int>(bounds[2 * t]);
    int end = static_cast<int>(bounds[2 * t + 1]);
    int half = kernel / 2;
    float acc = bias[c];
    for (int k = 0; k < kernel; ++k) {
        int s = t + k - half;
        if (s >= first && s < end) acc += w[c * kernel + k] * x[static_cast<size_t>(s) * channels + c];
    }
    out[i] = acc;
}

// One thread per (image, output position, channel), channels last.
__global__ void depthwise_conv2d_kernel(const float* x, const float* w, const float* bias, int rows,
                                        int cols, int channels, int kernel, int stride, int above,
                                        int left, int out_rows, int out_cols, size_t n,
                                        float* out) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = static_cast<int>(i % channels);
    size_t pos = i / channels;
    int q = static_cast<int>(pos % out_cols);
    int r = static_cast<int>((pos / out_cols) % out_rows);
    size_t b = pos / (static_cast<size_t>(out_cols) * out_rows);
    const float* image = x + b * rows * cols * channels;
    float acc = bias[c];
    for (int a = 0; a < kernel; ++a) {
        int y = r * stride - above + a;
        if (y < 0 || y >= rows) continue;
        for (int j = 0; j < kernel; ++j) {
            int z = q * stride - left + j;
            if (z < 0 || z >= cols) continue;
            acc += w[(c * kernel + a) * kernel + j] *
                   image[(static_cast<size_t>(y) * cols + z) * channels + c];
        }
    }
    out[i] = acc;
}

constexpr int REL_MAX_DIM = 256;  // head sizes up to this

// One block (BLOCK threads) per (row, head): the scores over the row's window
// in shared memory, a block-wide softmax, then each thread sums some of the
// head's values.
__global__ void rel_pos_attention_kernel(const float* qkv, const float* p, const float* u,
                                         const float* v, const unsigned int* bounds, int heads,
                                         int head_dim, int centre, int max_window, float cap,
                                         float* out) {
    extern __shared__ float scores[];
    __shared__ float qu[REL_MAX_DIM];
    __shared__ float qv[REL_MAX_DIM];
    int i = blockIdx.x;
    int h = blockIdx.y;
    int width = heads * head_dim;
    int first = static_cast<int>(bounds[2 * i]);
    int end = static_cast<int>(bounds[2 * i + 1]);
    // Never past the shared scores, nor past the position table: a caller's
    // longer window is cut (the host checks windows on the CPU path).
    end = min(end, first + max_window);
    first = max(first, i - centre);
    end = min(end, i + centre + 1);
    const float* q = qkv + static_cast<size_t>(i) * 3 * width + h * head_dim;
    for (int e = threadIdx.x; e < head_dim; e += blockDim.x) {
        qu[e] = q[e] + u[h * head_dim + e];
        qv[e] = q[e] + v[h * head_dim + e];
    }
    __syncthreads();
    float scale = rsqrtf(static_cast<float>(head_dim));
    float mx = -INFINITY;
    for (int j = first + threadIdx.x; j < end; j += blockDim.x) {
        const float* k = qkv + static_cast<size_t>(j) * 3 * width + width + h * head_dim;
        const float* pos = p + static_cast<size_t>(centre - (i - j)) * width + h * head_dim;
        float s = 0.0f;
        for (int e = 0; e < head_dim; ++e) s += qu[e] * k[e] + qv[e] * pos[e];
        s *= scale;
        if (cap > 0.0f) s = cap * tanhf(s / cap);
        scores[j - first] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx);
    float total = 0.0f;
    for (int j = first + threadIdx.x; j < end; j += blockDim.x) {
        float e = expf(scores[j - first] - mx);
        scores[j - first] = e;
        total += e;
    }
    total = block_sum(total);  // its barriers also publish every score
    float* o = out + static_cast<size_t>(i) * width + h * head_dim;
    for (int e = threadIdx.x; e < head_dim; e += blockDim.x) {
        float acc = 0.0f;
        for (int j = first; j < end; ++j)
            acc += scores[j - first] * qkv[static_cast<size_t>(j) * 3 * width + 2 * width + h * head_dim + e];
        o[e] = acc / total;
    }
}

int atl_activate(float* x, int n, int act) {
    if (n == 0) return 0;
    activate_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, n, act);
    return launch_status();
}

int atl_channel_norm(const float* x, int rows, int channels, const float* weight, const float* bias,
                     float eps, float* out) {
    if (rows == 0 || channels == 0) return 0;
    channel_norm_kernel<<<(channels + CN_CH - 1) / CN_CH, CN_CH * CN_ROWS, 0, g_stream>>>(
        x, rows, channels, weight, bias, eps, out);
    return launch_status();
}

int atl_grouped_conv1d(const float* x, const float* w, const float* bias, const unsigned int* bounds,
                       int rows, int channels, int groups, int kernel, float* out) {
    if (rows == 0 || channels == 0) return 0;
    int n = channels / groups;
    if (n > GC_MAX_IN) return static_cast<int>(cudaErrorInvalidValue);
    auto bytes = [n](int chunk) {
        return sizeof(float) * ((GC_ROWS + chunk - 1) * n + GC_OUT * n * chunk);
    };
    int chunk = 4;
    while (chunk > 1 && bytes(chunk) > GC_SMEM) chunk /= 2;
    if (bytes(chunk) > GC_SMEM) return static_cast<int>(cudaErrorInvalidValue);
    // More than 48 KB of dynamic shared memory must be asked for, once.
    static bool asked = false;
    if (!asked) {
        cudaError_t e = cudaFuncSetAttribute(grouped_conv1d_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             static_cast<int>(GC_SMEM));
        if (e != cudaSuccess) return static_cast<int>(e);
        asked = true;
    }
    dim3 grid((rows + GC_ROWS - 1) / GC_ROWS, groups, (n + GC_OUT - 1) / GC_OUT);
    grouped_conv1d_kernel<<<grid, GC_THREADS, bytes(chunk), g_stream>>>(x, w, bias, bounds, rows,
                                                                       channels, groups, kernel,
                                                                       chunk, out);
    return launch_status();
}

int atl_lstm_cell(const float* gates, int rows, int hidden, float* c, float* h) {
    size_t n = static_cast<size_t>(rows) * hidden;
    if (n == 0) return 0;
    lstm_cell_kernel<<<static_cast<unsigned int>((n + BLOCK - 1) / BLOCK), BLOCK, 0, g_stream>>>(
        gates, rows, hidden, c, h);
    return launch_status();
}

int atl_depthwise_conv1d(const float* x, const float* w, const float* bias,
                         const unsigned int* bounds, int rows, int channels, int kernel,
                         float* out) {
    size_t n = static_cast<size_t>(rows) * channels;
    if (n == 0) return 0;
    depthwise_conv1d_kernel<<<static_cast<unsigned int>((n + BLOCK - 1) / BLOCK), BLOCK, 0,
                              g_stream>>>(x, w, bias, bounds, rows, channels, kernel, out);
    return launch_status();
}

int atl_depthwise_conv2d(const float* x, const float* w, const float* bias, int batch, int rows,
                         int cols, int channels, int kernel, int stride, int above, int left,
                         int out_rows, int out_cols, float* out) {
    size_t n = static_cast<size_t>(batch) * out_rows * out_cols * channels;
    if (n == 0) return 0;
    depthwise_conv2d_kernel<<<static_cast<unsigned int>((n + BLOCK - 1) / BLOCK), BLOCK, 0,
                              g_stream>>>(x, w, bias, rows, cols, channels, kernel, stride, above,
                                          left, out_rows, out_cols, n, out);
    return launch_status();
}

// The steps of a cumulative norm: the sum of each row; by one thread, the mean
// of all up to each row; the squares from that mean in each row; by one thread,
// what all of them up to each row scale it by; the values.
__global__ void row_sums_kernel(const float* x, int n, const float* means, float* out) {
    const float* row = x + static_cast<size_t>(blockIdx.x) * n;
    float mean = means != nullptr ? means[blockIdx.x] : 0.0f;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = row[i] - mean;
        sum += means != nullptr ? v * v : v;
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}

__global__ void running_means_kernel(float* sums, int rows, int n) {
    double all = 0.0;
    for (int r = 0; r < rows; ++r) {
        all += sums[r];
        sums[r] = static_cast<float>(all / (static_cast<double>(r + 1) * n));
    }
}

__global__ void running_scales_kernel(float* squares, int rows, int n, float eps) {
    double all = 0.0;
    for (int r = 0; r < rows; ++r) {
        all += squares[r];
        float variance = static_cast<float>(all / (static_cast<double>(r + 1) * n));
        squares[r] = 1.0f / sqrtf(variance + eps);
    }
}

__global__ void apply_norm_kernel(float* x, const float* w, const float* means,
                                  const float* scales, int rows, int n, int last) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * n) return;
    size_t r = i / n;
    x[i] = (x[i] - means[r]) * scales[r] * w[i % n % last];
}

int atl_cumulative_norm(float* x, const float* w, int rows, int row_len, int last, float eps,
                        float* stats) {
    size_t n = static_cast<size_t>(rows) * row_len;
    if (n == 0) return 0;
    float* means = stats;
    float* scales = stats + rows;
    row_sums_kernel<<<rows, BLOCK, 0, g_stream>>>(x, row_len, nullptr, means);
    running_means_kernel<<<1, 1, 0, g_stream>>>(means, rows, row_len);
    row_sums_kernel<<<rows, BLOCK, 0, g_stream>>>(x, row_len, means, scales);
    running_scales_kernel<<<1, 1, 0, g_stream>>>(scales, rows, row_len, eps);
    apply_norm_kernel<<<static_cast<unsigned int>((n + BLOCK - 1) / BLOCK), BLOCK, 0, g_stream>>>(
        x, w, means, scales, rows, row_len, last);
    return launch_status();
}

// `max_window`: the longest window (its scores go to shared memory).
int atl_rel_pos_attention(const float* qkv, const float* p, const float* u, const float* v,
                          const unsigned int* bounds, int rows, int heads, int head_dim,
                          int centre, int max_window, float cap, float* out) {
    if (rows == 0 || heads == 0) return 0;
    if (head_dim > REL_MAX_DIM) return static_cast<int>(cudaErrorInvalidValue);
    size_t shared = static_cast<size_t>(max_window) * sizeof(float);
    if (shared > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(rows, heads);
    rel_pos_attention_kernel<<<grid, BLOCK, shared, g_stream>>>(qkv, p, u, v, bounds, heads,
                                                                 head_dim, centre, max_window, cap,
                                                                 out);
    return launch_status();
}
