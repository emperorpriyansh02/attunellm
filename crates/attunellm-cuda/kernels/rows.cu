// Row-wise operations: one row per sequence in the batch.

#include "common.cuh"

// Row r of `out` = row ids[r] of `table`. One thread per value.
__global__ void gather_rows_kernel(const float* table, int row_len, const unsigned int* ids,
                                   int rows, float* out) {
    size_t n = static_cast<size_t>(rows) * row_len;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        size_t r = i / row_len;
        out[i] = table[static_cast<size_t>(ids[r]) * row_len + i % row_len];
    }
}

// The same, from a table stored as f16 (an embedding table with f16 or
// int8 weights).
__global__ void gather_rows_h_kernel(const __half* table, int row_len, const unsigned int* ids,
                                     int rows, float* out) {
    size_t n = static_cast<size_t>(rows) * row_len;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        size_t r = i / row_len;
        out[i] = __half2float(table[static_cast<size_t>(ids[r]) * row_len + i % row_len]);
    }
}

// x[i] *= y[i], and x[i] *= factor.
__global__ void mul_kernel(float* x, const float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= y[i];
}

__global__ void scale_kernel(float* x, int n, float factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= factor;
}

// The inverse of gather: row i of src goes to row rows[i] of out.
__global__ void scatter_rows_kernel(const float* src, int row_len, const unsigned int* rows,
                                    int count, float* out) {
    size_t n = static_cast<size_t>(count) * row_len;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        size_t r = i / row_len;
        out[static_cast<size_t>(rows[r]) * row_len + i % row_len] = src[i];
    }
}

// Values `from` to `to` (not itself) of each row, kept between two bounds.
__global__ void clamp_kernel(float* x, int rows, int row_len, int from, int to, float low,
                             float high) {
    int cols = to - from;
    size_t n = static_cast<size_t>(rows) * cols;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float* v = x + i / cols * row_len + from + i % cols;
        *v = fminf(fmaxf(*v, low), high);
    }
}

// x[r][c] *= w[c].
__global__ void scale_columns_kernel(float* x, const float* w, int rows, int row_len) {
    size_t n = static_cast<size_t>(rows) * row_len;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        x[i] *= w[i % row_len];
}

// Row r of `out` = the mean of `group` rows of `x` from r * group. One thread
// per value.
__global__ void mean_rows_kernel(const float* x, int row_len, int group, int rows, float* out) {
    size_t n = static_cast<size_t>(rows) * row_len;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float* first = x + i / row_len * group * row_len + i % row_len;
        float sum = 0.0f;
        for (int g = 0; g < group; ++g) sum += first[static_cast<size_t>(g) * row_len];
        out[i] = sum / group;
    }
}

// RMSNorm: one block per row.
__global__ void rms_norm_kernel(const float* x, const float* weight, float eps, float* out,
                                int n) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    float* or_ = out + static_cast<size_t>(blockIdx.x) * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += xr[i] * xr[i];
    float mean_square = block_sum(sum) / n;
    float scale = 1.0f / sqrtf(mean_square + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) or_[i] = xr[i] * scale * weight[i];
}

// Rotary positions, Hugging Face's rotate-half layout: one thread per pair
// (i, i + head_dim / 2) of one head of one row, rotated by that row's position.
__global__ void rope_kernel(float* x, int n_heads, int head_dim, const unsigned int* positions,
                            int rows, float theta) {
    int half = head_dim / 2;
    int per_row = n_heads * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * per_row) return;
    int r = idx / per_row;
    int i = idx % half;
    float* head = x + static_cast<size_t>(r) * n_heads * head_dim + (idx % per_row / half) * head_dim;
    float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    float sin_a, cos_a;
    sincosf(static_cast<float>(positions[r]) * inv_freq, &sin_a, &cos_a);
    float a = head[i];
    float b = head[i + half];
    head[i] = a * cos_a - b * sin_a;
    head[i + half] = b * cos_a + a * sin_a;
}

// The same pairs, each turned by an angle of its own.
// Rows a block of matmul_heads multiplies at a time.
constexpr int HEAD_ROWS = 16;

// A block has one head of up to HEAD_ROWS rows, a thread one output of it. The
// rows' values stand in shared memory, [ins][HEAD_ROWS], so that a thread
// reads each of its weights once for all of them; threads side by side read
// weights side by side.
__global__ void matmul_heads_kernel(const float* w, const float* x, float* out, int rows, int heads,
                                    int skip, int kept, int ins, int outs, int row) {
    extern __shared__ float values[];
    const int h = blockIdx.x;
    const int first = blockIdx.y * HEAD_ROWS;
    const int o = blockIdx.z * blockDim.x + threadIdx.x;
    const int n = rows - first < HEAD_ROWS ? rows - first : HEAD_ROWS;
    const int each = skip + ins;
    const size_t from_row = static_cast<size_t>(heads) * each;
    const float* from = x + first * from_row + h * each;
    float* to = out + static_cast<size_t>(first) * row + h * (kept + outs);
    for (int i = threadIdx.x; i < ins * HEAD_ROWS; i += blockDim.x) {
        const int r = i % HEAD_ROWS;
        values[i] = r < n ? from[r * from_row + skip + i / HEAD_ROWS] : 0.0f;
    }
    if (blockIdx.z == 0) {
        for (int i = threadIdx.x; i < n * kept; i += blockDim.x)
            to[static_cast<size_t>(i / kept) * row + i % kept] = from[i / kept * from_row + i % kept];
    }
    __syncthreads();
    if (o >= outs) return;
    float sums[HEAD_ROWS];
#pragma unroll
    for (int r = 0; r < HEAD_ROWS; ++r) sums[r] = 0.0f;
    const float* column = w + static_cast<size_t>(h) * ins * outs + o;
    for (int i = 0; i < ins; ++i) {
        const float v = column[static_cast<size_t>(i) * outs];
#pragma unroll
        for (int r = 0; r < HEAD_ROWS; ++r) sums[r] += v * values[i * HEAD_ROWS + r];
    }
#pragma unroll
    for (int r = 0; r < HEAD_ROWS; ++r) {
        if (r < n) to[static_cast<size_t>(r) * row + kept + o] = sums[r];
    }
}

// One block a row: rms_norm of what follows the row's `turned` values.
__global__ void norm_latents_kernel(const float* x, const float* weight, float eps, int turned,
                                    int latent, float* out, int at, int times, int row) {
    const int width = turned + latent;
    const float* from = x + static_cast<size_t>(blockIdx.x) * width;
    float* to = out + static_cast<size_t>(blockIdx.x) * row + at;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < latent; i += blockDim.x) sum += from[turned + i] * from[turned + i];
    const float scale = 1.0f / sqrtf(block_sum(sum) / latent + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float v = i < turned ? from[i] : from[i] * scale * weight[i - turned];
        for (int t = 0; t < times; ++t) to[t * width + i] = v;
    }
}

__global__ void rope_by_kernel(float* x, int n_heads, int head_dim, int rows, const float* angles) {
    int half = head_dim / 2;
    int per_row = n_heads * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * per_row) return;
    int r = idx / per_row;
    int i = idx % half;
    float* head = x + static_cast<size_t>(r) * n_heads * head_dim + (idx % per_row / half) * head_dim;
    float sin_a, cos_a;
    sincosf(angles[static_cast<size_t>(r) * half + i], &sin_a, &cos_a);
    float a = head[i];
    float b = head[i + half];
    head[i] = a * cos_a - b * sin_a;
    head[i + half] = b * cos_a + a * sin_a;
}

// Row r of k and v into cache slot slots[r], stored as KV (float or half).
// One thread per value.
template <typename KV>
__global__ void write_kv_kernel(const float* k, const float* v, int kv_dim,
                                const unsigned int* slots, int rows, KV* k_cache, KV* v_cache) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * kv_dim) return;
    int r = idx / kv_dim;
    size_t at = static_cast<size_t>(slots[r]) * kv_dim + idx % kv_dim;
    st(k_cache + at, k[idx]);
    st(v_cache + at, v[idx]);
}

// What rotary may do besides turning every pair at theta's frequencies.
struct RopeExtras {
    const float* inv_freq;  // a table of frequencies (YaRN), or null
    float scale;            // on cos and sin (YaRN's attention factor)
    float q_beta;           // Llama 4's query temperature; 0 for none
    float q_original;
    float factor;           // every frequency divided by this (linear scaling)
    int pairs;              // only the first pairs turn (Gemma 4)
    int v_norm;             // an RMSNorm without weights over value heads
    // Three positions a row, a pair turning by one of them: 0 for one a row, 1
    // for the three in turns, 2 for one section of pairs after another; and the
    // pairs of each.
    int axes, sections[3];
};

// The position pair i of row r turns by (attunellm_core's RopeAxes::of).
__device__ inline float rope_position(const RopeExtras& e, const unsigned int* positions, int r, int i) {
    if (e.axes == 0) return static_cast<float>(positions[r]);
    int axis = i % 3;
    if (e.axes == 1) {
        if (i >= 3 * e.sections[axis]) axis = 0;
    } else {
        axis = i < e.sections[0] ? 0 : i < e.sections[0] + e.sections[1] ? 1 : 2;
    }
    return static_cast<float>(positions[3 * static_cast<size_t>(r) + axis]);
}

// The inverse frequency of rotated pair i (of `rotary` values): the table's,
// or theta's.
__device__ inline float rope_inv_freq(const RopeExtras& e, float theta, int i, int rotary) {
    float f = e.inv_freq != nullptr
                  ? e.inv_freq[i]
                  : 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(rotary));
    return f / e.factor;
}

// Rows of fused q|k|v projections: rotates the query and key heads as
// rope_kernel does, writes the queries to q, and stores the keys and values
// in cache slot slots[r] (without slots, in row r) as KV. One thread per pair of values: a query or key
// pair (i, i + half) of one head, or two values of a value head.
// Llama 4's attention temperature for a query at `pos` (1 when beta is 0).
__device__ inline float rope_query_scale(float pos, float beta, float original) {
    return beta == 0.0f ? 1.0f : 1.0f + beta * logf(1.0f + floorf(pos / original));
}

template <typename KV>
__global__ void rope_write_kv_kernel(const float* qkv, const float* bias, int n_heads,
                                     int n_kv_heads, int head_dim, const unsigned int* positions,
                                     float theta, RopeExtras e, const unsigned int* slots,
                                     int rows, float* q, KV* k_cache, KV* v_cache) {
    int half = head_dim / 2;
    int q_pairs = n_heads * half;
    int kv_pairs = n_kv_heads * half;
    int per_row = q_pairs + 2 * kv_pairs;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * per_row) return;
    int r = idx / per_row;
    int j = idx % per_row;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    const size_t slot = slots != nullptr ? slots[r] : r;
    const float* row = qkv + static_cast<size_t>(r) * (q_dim + 2 * kv_dim);
    // The bias, when there is one, is indexed like the row.
    auto at = [&](int c) { return row[c] + (bias != nullptr ? bias[c] : 0.0f); };
    int i = j % half;
    if (j < q_pairs + kv_pairs) {
        bool is_q = j < q_pairs;
        int head = (is_q ? j : j - q_pairs) / half;
        int src = (is_q ? 0 : q_dim) + head * head_dim;
        float inv_freq = rope_inv_freq(e, theta, i, head_dim);
        float sin_a, cos_a;
        float pos = rope_position(e, positions, r, i);
        sincosf(pos * inv_freq, &sin_a, &cos_a);
        sin_a *= e.scale;
        cos_a *= e.scale;
        float a = at(src + i);
        float b = at(src + i + half);
        float x = a * cos_a - b * sin_a;
        float y = b * cos_a + a * sin_a;
        if (is_q) {
            float s = rope_query_scale(pos, e.q_beta, e.q_original);
            x *= s;
            y *= s;
            float* dst = q + static_cast<size_t>(r) * q_dim + head * head_dim;
            dst[i] = x;
            dst[i + half] = y;
        } else {
            KV* dst = k_cache + slot * kv_dim + head * head_dim;
            st(dst + i, x);
            st(dst + i + half, y);
        }
    } else {
        int head = (j - q_pairs - kv_pairs) / half;
        int src = q_dim + kv_dim + head * head_dim;
        KV* dst = v_cache + slot * kv_dim + head * head_dim;
        st(dst + i, at(src + i));
        st(dst + i + half, at(src + i + half));
    }
}

// The same with QK-norm (Qwen3): one warp per head of a row, lane l holding
// head values [l * DPL, l * DPL + DPL). A query or key head is biased (if
// there is a bias), RMS-normed with its weights (a warp-wide sum), and
// rotated over its first `rotary` values (all of them but for Qwen3.5);
// value i's rotary partner i ± rotary / 2 is rotary / (2 DPL) lanes away at
// the same place, so one shuffle brings it. A value head is only biased and
// stored.
template <typename KV, int DPL>
__global__ void rope_norm_write_kv_kernel(const float* qkv, const float* bias,
                                          const float* q_norm, const float* k_norm, float eps,
                                          int n_heads, int n_kv_heads,
                                          const unsigned int* positions, float theta,
                                          RopeExtras e, int rotary,
                                          const unsigned int* slots, int rows, float* q,
                                          KV* k_cache, KV* v_cache) {
    constexpr int HD = DPL * WARP;
    const int half = rotary / 2;
    const int apart = half / DPL;          // lanes between rotary partners
    const int rotary_lanes = rotary / DPL;  // lanes holding rotated values
    int lane = threadIdx.x % WARP;
    int heads = n_heads + 2 * n_kv_heads;
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    if (w >= rows * heads) return;  // the whole warp leaves together
    int r = w / heads;
    int h = w % heads;
    int q_dim = n_heads * HD;
    int kv_dim = n_kv_heads * HD;
    const float* row = qkv + static_cast<size_t>(r) * (q_dim + 2 * kv_dim);
    int off = h * HD + lane * DPL;  // this lane's first column in the row
    float x[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) x[i] = row[off + i] + (bias != nullptr ? bias[off + i] : 0.0f);
    bool is_q = h < n_heads;
    bool is_v = h >= n_heads + n_kv_heads;
    if (is_v && e.v_norm) {
        // Gemma 4: an RMSNorm without weights over each value head.
        float squares = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) squares += x[i] * x[i];
        float scale = 1.0f / sqrtf(warp_sum_all(squares) / HD + eps);
#pragma unroll
        for (int i = 0; i < DPL; ++i) x[i] *= scale;
    }
    if (!is_v) {
        const float* weights = is_q ? q_norm : k_norm;
        float squares = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) squares += x[i] * x[i];
        float scale = 1.0f / sqrtf(warp_sum_all(squares) / HD + eps);
#pragma unroll
        for (int i = 0; i < DPL; ++i) x[i] = x[i] * scale * weights[lane * DPL + i];
        float pos = static_cast<float>(positions[e.axes == 0 ? r : 3 * r]);
        bool first = lane < apart;  // holds a (the first half), not b
        int src = lane >= rotary_lanes ? lane : first ? lane + apart : lane - apart;
        float partner[DPL];
#pragma unroll
        for (int i = 0; i < DPL; ++i) partner[i] = __shfl_sync(0xffffffff, x[i], src);
        if (lane < rotary_lanes) {
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                int j = (lane * DPL + i) % half;
                if (j >= e.pairs) continue;  // proportional rotary: this pair stays
                float inv_freq = rope_inv_freq(e, theta, j, rotary);
                float sin_a, cos_a;
                sincosf((e.axes == 0 ? pos : rope_position(e, positions, r, j)) * inv_freq, &sin_a, &cos_a);
                sin_a *= e.scale;
                cos_a *= e.scale;
                x[i] = first ? x[i] * cos_a - partner[i] * sin_a : x[i] * cos_a + partner[i] * sin_a;
            }
        }
        if (is_q) {
            float s = rope_query_scale(pos, e.q_beta, e.q_original);
#pragma unroll
            for (int i = 0; i < DPL; ++i) x[i] *= s;
        }
    }
    const size_t slot = slots != nullptr ? slots[r] : r;
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        if (is_q) {
            q[static_cast<size_t>(r) * q_dim + off + i] = x[i];
        } else if (!is_v) {
            st(k_cache + slot * kv_dim + (off - q_dim) + i, x[i]);
        } else {
            st(v_cache + slot * kv_dim + (off - q_dim - kv_dim) + i, x[i]);
        }
    }
}

template <typename KV, int DPL>
static void launch_rope_norm(int warps, const float* qkv, const float* bias, const float* q_norm,
                             const float* k_norm, float eps, int n_heads, int n_kv_heads,
                             const unsigned int* positions, float theta, RopeExtras e, int rotary,
                             const unsigned int* slots, int rows, float* q, KV* k_cache,
                             KV* v_cache) {
    int blocks = (warps * WARP + BLOCK - 1) / BLOCK;
    rope_norm_write_kv_kernel<KV, DPL><<<blocks, BLOCK, 0, g_stream>>>(
        qkv, bias, q_norm, k_norm, eps, n_heads, n_kv_heads, positions, theta, e, rotary, slots,
        rows, q, k_cache, v_cache);
}

template <typename KV>
static int rope_write_kv(const float* qkv, const float* bias, const float* q_norm,
                         const float* k_norm, float eps, int n_heads, int n_kv_heads,
                         int head_dim, const unsigned int* positions, float theta, RopeExtras e,
                         int rotary, const unsigned int* slots, int rows, float* q, KV* k_cache,
                         KV* v_cache) {
    // Partial rotary, proportional rotary and the value norm are built into
    // the QK-norm kernel only, with rotary partners a whole number of lanes
    // apart.
    int dpl = head_dim / WARP;
    if (rotary != head_dim &&
        (q_norm == nullptr || dpl == 0 || rotary % 2 != 0 || (rotary / 2) % dpl != 0))
        return static_cast<int>(cudaErrorInvalidValue);
    if (q_norm == nullptr && (e.pairs != rotary / 2 || e.v_norm))
        return static_cast<int>(cudaErrorInvalidValue);
    if (q_norm == nullptr) {
        int n = rows * (n_heads + 2 * n_kv_heads) * (head_dim / 2);
        if (n == 0) return 0;
        rope_write_kv_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(
            qkv, bias, n_heads, n_kv_heads, head_dim, positions, theta, e, slots, rows, q, k_cache,
            v_cache);
        return launch_status();
    }
    int warps = rows * (n_heads + 2 * n_kv_heads);
    if (warps == 0) return 0;
    switch (head_dim) {
#define NORM_CASE(D)                                                                           \
    case D * WARP:                                                                             \
        launch_rope_norm<KV, D>(warps, qkv, bias, q_norm, k_norm, eps, n_heads, n_kv_heads,     \
                                positions, theta, e, rotary, slots, rows, q, k_cache, v_cache); \
        break;
        NORM_CASE(1)
        NORM_CASE(2)
        NORM_CASE(3)
        NORM_CASE(4)
        NORM_CASE(5)
        NORM_CASE(6)
        NORM_CASE(7)
        NORM_CASE(8)
        NORM_CASE(16)  // Gemma 4's global heads of 512
#undef NORM_CASE
        default:
            return static_cast<int>(cudaErrorInvalidValue);  // QK-norm needs heads of 32k values
    }
    return launch_status();
}

// The residual add and the next RMSNorm in one pass: x += y, then out =
// RMSNorm(x). One block per row; each thread adds, writes back and squares
// its own values, so x is read and written once. `out` is floats or halves.
__device__ __forceinline__ void store4(float* at, float4 v) { *reinterpret_cast<float4*>(at) = v; }
__device__ __forceinline__ void store4(__half* at, float4 v) {
    __half2* to = reinterpret_cast<__half2*>(at);
    to[0] = __floats2half2_rn(v.x, v.y);
    to[1] = __floats2half2_rn(v.z, v.w);
}
__device__ __forceinline__ void store1(float* at, float v) { *at = v; }
__device__ __forceinline__ void store1(__half* at, float v) { *at = __float2half_rn(v); }

template <class Out>
__global__ void add_rms_norm_kernel(float* x, const float* y, const float* weight, float eps,
                                    Out* out, int n, bool wide) {
    float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    const float* yr = y + static_cast<size_t>(blockIdx.x) * n;
    Out* or_ = out + static_cast<size_t>(blockIdx.x) * n;
    float sum = 0.0f;
    if (wide) {
        // Four values a load: a single row is bound by its loads' latency.
        float4* x4 = reinterpret_cast<float4*>(xr);
        const float4* y4 = reinterpret_cast<const float4*>(yr);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
            const float4 a = x4[i], b = y4[i];
            const float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            x4[i] = v;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float s = 1.0f / sqrtf(block_sum(sum) / n + eps);
        for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
            const float4 v = x4[i], w = w4[i];
            store4(or_ + 4 * i, make_float4(v.x * s * w.x, v.y * s * w.y, v.z * s * w.z, v.w * s * w.w));
        }
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] + yr[i];
        xr[i] = v;
        sum += v * v;
    }
    float mean_square = block_sum(sum) / n;
    float scale = 1.0f / sqrtf(mean_square + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) store1(or_ + i, xr[i] * scale * weight[i]);
}

// Whether (a, ia) beats (b, ib) for argmax: larger wins, the lower index wins
// a tie (as PyTorch's argmax), and NaN never wins.
__device__ inline bool beats(float a, int ia, float b, int ib) {
    if (isnan(a)) return false;
    if (isnan(b)) return true;
    return a > b || (a == b && ia < ib);
}

// One block per row: each thread finds its best, then the block's best is
// reduced pairwise in shared memory.
__global__ void argmax_rows_kernel(const float* logits, int vocab, unsigned int* out) {
    __shared__ float best_val[BLOCK];
    __shared__ int best_idx[BLOCK];
    const float* row = logits + static_cast<size_t>(blockIdx.x) * vocab;
    float v = NAN;
    int idx = 0;
    // Sixteen values a thread at a time, four loads in flight; the rest (or
    // all, off a 16-byte boundary) one at a time.
    constexpr int STEP = 16;
    int whole = on_16_bytes(row) ? vocab - vocab % STEP : 0;
    for (int i = threadIdx.x * STEP; i < whole; i += blockDim.x * STEP) {
        float4 q[STEP / 4];
#pragma unroll
        for (int k = 0; k < STEP / 4; ++k) q[k] = reinterpret_cast<const float4*>(row + i)[k];
#pragma unroll
        for (int k = 0; k < STEP / 4; ++k) {
            const float a[4] = {q[k].x, q[k].y, q[k].z, q[k].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (beats(a[j], i + 4 * k + j, v, idx)) {
                    v = a[j];
                    idx = i + 4 * k + j;
                }
            }
        }
    }
    for (int i = whole + threadIdx.x; i < vocab; i += blockDim.x) {
        if (beats(row[i], i, v, idx)) {
            v = row[i];
            idx = i;
        }
    }
    best_val[threadIdx.x] = v;
    best_idx[threadIdx.x] = idx;
    __syncthreads();
    int me = threadIdx.x;
    for (int stride = BLOCK / 2; stride > 0; stride /= 2) {
        if (me < stride) {
            int other = me + stride;
            if (beats(best_val[other], best_idx[other], best_val[me], best_idx[me])) {
                best_val[me] = best_val[other];
                best_idx[me] = best_idx[other];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = best_idx[0];
}

int atl_gather_rows_h(const void* table, int row_len, const unsigned int* ids, int rows,
                      float* out) {
    int n = rows * row_len;
    if (n == 0) return 0;
    gather_rows_h_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(static_cast<const __half*>(table),
                                                                 row_len, ids, rows, out);
    return launch_status();
}

int atl_gather_rows(const float* table, int row_len, const unsigned int* ids, int rows,
                    float* out) {
    int n = rows * row_len;
    if (n == 0) return 0;
    gather_rows_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(table, row_len, ids, rows, out);
    return launch_status();
}

// Gemma 3n's AltUp: out[r] = base[r] + sum_j (coefs[r * stride + at + j] + add) * src_j[r].
struct MixSources {
    const float* p[4];
};

__global__ void mix_rows_kernel(MixSources srcs, int count, const float* coefs, int stride, int at,
                                float add, const float* base, int rows, int width, float* out) {
    size_t n = static_cast<size_t>(rows) * width;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        size_t r = i / width;
        const float* c = coefs + r * stride + at;
        float v = base != nullptr ? base[i] : 0.0f;
        for (int j = 0; j < count; ++j) v += (c[j] + add) * srcs.p[j][i];
        out[i] = v;
    }
}

int atl_mix_rows(const float* const* srcs, int count, const float* coefs, int stride, int at,
                 float add, const float* base, int rows, int width, float* out) {
    if (count < 1 || count > 4) return static_cast<int>(cudaErrorInvalidValue);
    int n = rows * width;
    if (n == 0) return 0;
    MixSources s{};
    for (int j = 0; j < count; ++j) s.p[j] = srcs[j];
    mix_rows_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(s, count, coefs, stride, at, add, base, rows,
                                                           width, out);
    return launch_status();
}

// One block per row: x *= rms(target) / sqrt(max(mean(x^2), floor)).
__global__ void match_magnitude_kernel(float* x, const float* target, int width, float floor) {
    float* xr = x + static_cast<size_t>(blockIdx.x) * width;
    const float* tr = target + static_cast<size_t>(blockIdx.x) * width;
    float sx = 0.0f, st_ = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        sx += xr[i] * xr[i];
        st_ += tr[i] * tr[i];
    }
    sx = block_sum(sx);
    st_ = block_sum(st_);
    float scale = sqrtf(st_ / width) / sqrtf(fmaxf(sx / width, floor));
    for (int i = threadIdx.x; i < width; i += blockDim.x) xr[i] *= scale;
}

int atl_match_magnitude(float* x, const float* target, int rows, int width, float floor) {
    if (rows == 0) return 0;
    match_magnitude_kernel<<<rows, BLOCK, 0, g_stream>>>(x, target, width, floor);
    return launch_status();
}

// One block per row: relu(x - (mean + std * multiplier)) over its first cols values.
__global__ void gaussian_topk_kernel(float* x, int cols, int stride, float multiplier) {
    float* row = x + static_cast<size_t>(blockIdx.x) * stride;
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += row[i];
    float mean = block_sum(s) / cols;
    float d = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) d += (row[i] - mean) * (row[i] - mean);
    float cutoff = mean + sqrtf(block_sum(d) / cols) * multiplier;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] = fmaxf(row[i] - cutoff, 0.0f);
}

int atl_gaussian_topk(float* x, int rows, int cols, int stride, float multiplier) {
    if (rows == 0) return 0;
    gaussian_topk_kernel<<<rows, BLOCK, 0, g_stream>>>(x, cols, stride, multiplier);
    return launch_status();
}

int atl_mul(float* x, const float* y, int n) {
    if (n == 0) return 0;
    mul_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, y, n);
    return launch_status();
}

int atl_scale(float* x, int n, float factor) {
    if (n == 0) return 0;
    scale_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, n, factor);
    return launch_status();
}

int atl_scatter_rows(const float* src, int row_len, const unsigned int* rows, int count,
                     float* out) {
    size_t n = static_cast<size_t>(count) * row_len;
    if (n == 0) return 0;
    scatter_rows_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(src, row_len, rows, count, out);
    return launch_status();
}

int atl_clamp(float* x, int rows, int row_len, int from, int to, float low, float high) {
    size_t n = static_cast<size_t>(rows) * (to - from);
    if (n == 0) return 0;
    clamp_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(x, rows, row_len, from, to, low, high);
    return launch_status();
}

int atl_scale_columns(float* x, const float* w, int rows, int row_len) {
    size_t n = static_cast<size_t>(rows) * row_len;
    if (n == 0) return 0;
    scale_columns_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(x, w, rows, row_len);
    return launch_status();
}

int atl_mean_rows(const float* x, int row_len, int group, int rows, float* out) {
    size_t n = static_cast<size_t>(rows) * row_len;
    if (n == 0) return 0;
    mean_rows_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(x, row_len, group, rows, out);
    return launch_status();
}

int atl_rms_norm(const float* x, const float* weight, float eps, float* out, int n, int rows) {
    if (n == 0 || rows == 0) return 0;
    rms_norm_kernel<<<rows, BLOCK, 0, g_stream>>>(x, weight, eps, out, n);
    return launch_status();
}

int atl_rope(float* x, int n_heads, int head_dim, const unsigned int* positions, int rows,
             float theta) {
    int pairs = rows * n_heads * (head_dim / 2);
    if (pairs == 0) return 0;
    rope_kernel<<<(pairs + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, n_heads, head_dim, positions, rows,
                                                        theta);
    return launch_status();
}

int atl_matmul_heads(const float* w, const float* x, float* out, int rows, int heads, int skip,
                     int kept, int ins, int outs, int row) {
    if (rows == 0 || heads == 0 || outs == 0) return 0;
    const dim3 grid(heads, (rows + HEAD_ROWS - 1) / HEAD_ROWS, (outs + BLOCK - 1) / BLOCK);
    const size_t shared = static_cast<size_t>(ins) * HEAD_ROWS * sizeof(float);
    matmul_heads_kernel<<<grid, BLOCK, shared, g_stream>>>(w, x, out, rows, heads, skip, kept, ins, outs,
                                                           row);
    return launch_status();
}

int atl_norm_latents(const float* x, const float* weight, float eps, int rows, int turned,
                     int latent, float* out, int at, int times, int row) {
    if (rows == 0 || latent == 0) return 0;
    norm_latents_kernel<<<rows, BLOCK, 0, g_stream>>>(x, weight, eps, turned, latent, out, at, times, row);
    return launch_status();
}

int atl_rope_by(float* x, int n_heads, int head_dim, int rows, const float* angles) {
    int pairs = rows * n_heads * (head_dim / 2);
    if (pairs == 0) return 0;
    rope_by_kernel<<<(pairs + BLOCK - 1) / BLOCK, BLOCK, 0, g_stream>>>(x, n_heads, head_dim, rows, angles);
    return launch_status();
}

int atl_write_kv(const float* k, const float* v, int kv_dim, const unsigned int* slots,
                 int rows, void* k_cache, void* v_cache, int kv_type) {
    int n = rows * kv_dim;
    if (n == 0) return 0;
    int blocks = (n + BLOCK - 1) / BLOCK;
    if (kv_type == ATL_KV_INT8 || kv_type == ATL_KV_INT4) return static_cast<int>(cudaErrorInvalidValue);
    if (kv_type == ATL_KV_HALF) {
        write_kv_kernel<<<blocks, BLOCK, 0, g_stream>>>(k, v, kv_dim, slots, rows,
                                                        static_cast<__half*>(k_cache),
                                                        static_cast<__half*>(v_cache));
    } else {
        write_kv_kernel<<<blocks, BLOCK, 0, g_stream>>>(k, v, kv_dim, slots, rows,
                                                        static_cast<float*>(k_cache),
                                                        static_cast<float*>(v_cache));
    }
    return launch_status();
}

int atl_add_rms_norm(float* x, const float* y, const float* weight, float eps, void* out, int out_half,
                     int n, int rows) {
    if (n == 0 || rows == 0) return 0;
    const bool wide = n % 4 == 0 && on_16_bytes(x) && on_16_bytes(y) && on_16_bytes(weight) && on_16_bytes(out);
    if (out_half) {
        add_rms_norm_kernel<<<rows, BLOCK, 0, g_stream>>>(x, y, weight, eps, static_cast<__half*>(out), n, wide);
    } else {
        add_rms_norm_kernel<<<rows, BLOCK, 0, g_stream>>>(x, y, weight, eps, static_cast<float*>(out), n, wide);
    }
    return launch_status();
}

int atl_argmax_rows(const float* logits, int vocab, int rows, unsigned int* out) {
    if (rows == 0) return 0;
    argmax_rows_kernel<<<rows, BLOCK, 0, g_stream>>>(logits, vocab, out);
    return launch_status();
}

int atl_rope_write_kv(const float* qkv, const float* bias, const float* q_norm,
                      const float* k_norm, float eps, int n_heads, int n_kv_heads, int head_dim,
                      const unsigned int* positions, float theta, const float* inv_freq,
                      float rope_scale, float q_beta, float q_original, float factor, int rotary,
                      int pairs, int v_norm, int axes, int time, int down, int across,
                      const unsigned int* slots, int rows, float* q, void* k_cache, void* v_cache, int kv_type, size_t k_scales_at, size_t v_scales_at) {
    RopeExtras e{inv_freq, rope_scale, q_beta, q_original, factor, pairs, v_norm, axes, {time, down, across}};
    if (kv_type == ATL_KV_INT8 || kv_type == ATL_KV_INT4) {
        // Rows of floats first, which are then spread and rounded by head.
        const size_t n = static_cast<size_t>(rows) * n_kv_heads * head_dim;
        float* k = nullptr;
        int s = int8_cache_scratch(2 * n, &k);
        if (s != 0) return s;
        s = rope_write_kv(qkv, bias, q_norm, k_norm, eps, n_heads, n_kv_heads, head_dim, positions,
                          theta, e, rotary, nullptr, rows, q, k, k + n);
        if (s != 0) return s;
        const Int8Cache keys = int8_cache(k_cache, k_scales_at, head_dim);
        if (kv_type == ATL_KV_INT4)
            return store_int4(q, k, k + n, n_heads, n_kv_heads, head_dim, slots, rows, keys,
                              int4_cache(v_cache, v_scales_at, head_dim));
        return store_int8(q, k, k + n, n_heads, n_kv_heads, head_dim, slots, rows, keys,
                          int8_cache(v_cache, v_scales_at, head_dim));
    }
    if (kv_type == ATL_KV_HALF) {
        return rope_write_kv(qkv, bias, q_norm, k_norm, eps, n_heads, n_kv_heads, head_dim,
                             positions, theta, e, rotary, slots, rows, q,
                             static_cast<__half*>(k_cache), static_cast<__half*>(v_cache));
    }
    return rope_write_kv(qkv, bias, q_norm, k_norm, eps, n_heads, n_kv_heads, head_dim, positions,
                         theta, e, rotary, slots, rows, q, static_cast<float*>(k_cache),
                         static_cast<float*>(v_cache));
}
