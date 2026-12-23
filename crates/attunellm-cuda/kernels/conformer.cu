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
// A block computes GC_ROWS rows x GC_OUT output channels of one group; the
// taps go by in chunks: each chunk's input rows of the group and
// its weights wait in shared memory, and each thread keeps GC_ROWS * GC_OUT /
// BLOCK sums. Inputs outside a row's window count as zeros. The chunk of taps
// (`chunk`, 4, 2 or 1) is the largest whose tiles fit 48 KB of shared memory.
constexpr int GC_ROWS = 64, GC_OUT = 16, GC_MAX_IN = 160;
constexpr int GC_PER = GC_ROWS * GC_OUT / BLOCK;  // 4 sums a thread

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
    // This thread's outputs: one channel, GC_PER rows GC_ROWS / GC_PER apart.
    int o = threadIdx.x % GC_OUT, r0 = threadIdx.x / GC_OUT;  // r0 < BLOCK / GC_OUT = 16
    constexpr int STEP = BLOCK / GC_OUT;
    for (int r = threadIdx.x; r < GC_ROWS; r += BLOCK) {
        int t = t0 + r;
        first_s[r] = t < rows ? static_cast<int>(bounds[2 * t]) : 0;
        end_s[r] = t < rows ? static_cast<int>(bounds[2 * t + 1]) : 0;
    }
    int oc = g * n + o0 + o;  // global output channel
    bool has_o = o0 + o < n;
    float acc[GC_PER];
    for (int k = 0; k < GC_PER; ++k) acc[k] = has_o ? bias[oc] : 0.0f;
    __syncthreads();
    for (int j0 = 0; j0 < kernel; j0 += chunk) {
        int taps = min(chunk, kernel - j0);
        // Input rows t0 - half + j0 .. + GC_ROWS + taps - 1, this group's n inputs.
        int span = GC_ROWS + taps - 1;
        for (int e = threadIdx.x; e < span * n; e += BLOCK) {
            int rr = e / n, i = e % n;
            int s = t0 - half + j0 + rr;
            xs[e] = (s >= 0 && s < rows) ? x[static_cast<size_t>(s) * channels + g * n + i] : 0.0f;
        }
        for (int e = threadIdx.x; e < GC_OUT * n * chunk; e += BLOCK) {
            int oo = e / (n * chunk), rem = e % (n * chunk), i = rem / chunk, jj = rem % chunk;
            int c = g * n + o0 + oo;
            ws[e] = (o0 + oo < n && jj < taps)
                        ? w[(static_cast<size_t>(c) * n + i) * kernel + j0 + jj]
                        : 0.0f;
        }
        __syncthreads();
        if (has_o) {
            for (int k = 0; k < GC_PER; ++k) {
                int r = r0 + k * STEP;
                int t = t0 + r;
                if (t >= rows) continue;
                float a = 0.0f;
                for (int jj = 0; jj < taps; ++jj) {
                    int s = t - half + j0 + jj;
                    if (s < first_s[r] || s >= end_s[r]) continue;
                    const float* xr = xs + (r + jj) * n;
                    const float* wr = ws + o * n * chunk + jj;
                    for (int i = 0; i < n; ++i) a += wr[i * chunk] * xr[i];
                }
                acc[k] += a;
            }
        }
        __syncthreads();
    }
    if (!has_o) return;
    for (int k = 0; k < GC_PER; ++k) {
        int t = t0 + r0 + k * STEP;
        if (t < rows) out[static_cast<size_t>(t) * channels + oc] = acc[k];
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
                                        int cols, int channels, int kernel, int stride, int pad,
                                        int out_rows, int out_cols, size_t n, float* out) {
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
        int y = r * stride - pad + a;
        if (y < 0 || y >= rows) continue;
        for (int j = 0; j < kernel; ++j) {
            int z = q * stride - pad + j;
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
                                         int head_dim, int centre, int max_window, float* out) {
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
    while (chunk > 1 && bytes(chunk) > 48 * 1024) chunk /= 2;
    dim3 grid((rows + GC_ROWS - 1) / GC_ROWS, groups, (n + GC_OUT - 1) / GC_OUT);
    grouped_conv1d_kernel<<<grid, BLOCK, bytes(chunk), g_stream>>>(x, w, bias, bounds, rows, channels,
                                                                  groups, kernel, chunk, out);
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
                         int cols, int channels, int kernel, int stride, int pad, int out_rows,
                         int out_cols, float* out) {
    size_t n = static_cast<size_t>(batch) * out_rows * out_cols * channels;
    if (n == 0) return 0;
    depthwise_conv2d_kernel<<<static_cast<unsigned int>((n + BLOCK - 1) / BLOCK), BLOCK, 0,
                              g_stream>>>(x, w, bias, rows, cols, channels, kernel, stride, pad,
                                          out_rows, out_cols, n, out);
    return launch_status();
}

// `max_window`: the longest window (its scores go to shared memory).
int atl_rel_pos_attention(const float* qkv, const float* p, const float* u, const float* v,
                          const unsigned int* bounds, int rows, int heads, int head_dim,
                          int centre, int max_window, float* out) {
    if (rows == 0 || heads == 0) return 0;
    if (head_dim > REL_MAX_DIM) return static_cast<int>(cudaErrorInvalidValue);
    size_t shared = static_cast<size_t>(max_window) * sizeof(float);
    if (shared > 48 * 1024) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(rows, heads);
    rel_pos_attention_kernel<<<grid, BLOCK, shared, g_stream>>>(qkv, p, u, v, bounds, heads,
                                                                 head_dim, centre, max_window, out);
    return launch_status();
}
