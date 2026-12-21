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

// Rows of fused q|k|v projections: rotates the query and key heads as
// rope_kernel does, writes the queries to q, and stores the keys and values
// in cache slot slots[r] as KV. One thread per pair of values: a query or key
// pair (i, i + half) of one head, or two values of a value head.
template <typename KV>
__global__ void rope_write_kv_kernel(const float* qkv, int n_heads, int n_kv_heads, int head_dim,
                                     const unsigned int* positions, float theta,
                                     const unsigned int* slots, int rows, float* q, KV* k_cache,
                                     KV* v_cache) {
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
    const float* row = qkv + static_cast<size_t>(r) * (q_dim + 2 * kv_dim);
    int i = j % half;
    if (j < q_pairs + kv_pairs) {
        bool is_q = j < q_pairs;
        int head = (is_q ? j : j - q_pairs) / half;
        const float* src = row + (is_q ? 0 : q_dim) + head * head_dim;
        float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        float sin_a, cos_a;
        sincosf(static_cast<float>(positions[r]) * inv_freq, &sin_a, &cos_a);
        float a = src[i];
        float b = src[i + half];
        float x = a * cos_a - b * sin_a;
        float y = b * cos_a + a * sin_a;
        if (is_q) {
            float* dst = q + static_cast<size_t>(r) * q_dim + head * head_dim;
            dst[i] = x;
            dst[i + half] = y;
        } else {
            KV* dst = k_cache + static_cast<size_t>(slots[r]) * kv_dim + head * head_dim;
            st(dst + i, x);
            st(dst + i + half, y);
        }
    } else {
        int head = (j - q_pairs - kv_pairs) / half;
        const float* src = row + q_dim + kv_dim + head * head_dim;
        KV* dst = v_cache + static_cast<size_t>(slots[r]) * kv_dim + head * head_dim;
        st(dst + i, src[i]);
        st(dst + i + half, src[i + half]);
    }
}

// The residual add and the next RMSNorm in one pass: x += y, then out =
// RMSNorm(x). One block per row; each thread adds, writes back and squares
// its own values, so x is read and written once.
__global__ void add_rms_norm_kernel(float* x, const float* y, const float* weight, float eps,
                                    float* out, int n) {
    float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    const float* yr = y + static_cast<size_t>(blockIdx.x) * n;
    float* or_ = out + static_cast<size_t>(blockIdx.x) * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] + yr[i];
        xr[i] = v;
        sum += v * v;
    }
    float mean_square = block_sum(sum) / n;
    float scale = 1.0f / sqrtf(mean_square + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) or_[i] = xr[i] * scale * weight[i];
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
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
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

int atl_gather_rows(const float* table, int row_len, const unsigned int* ids, int rows,
                    float* out) {
    int n = rows * row_len;
    if (n == 0) return 0;
    gather_rows_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(table, row_len, ids, rows, out);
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

int atl_write_kv(const float* k, const float* v, int kv_dim, const unsigned int* slots,
                 int rows, void* k_cache, void* v_cache, int kv_half) {
    int n = rows * kv_dim;
    if (n == 0) return 0;
    int blocks = (n + BLOCK - 1) / BLOCK;
    if (kv_half) {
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

int atl_add_rms_norm(float* x, const float* y, const float* weight, float eps, float* out, int n,
                     int rows) {
    if (n == 0 || rows == 0) return 0;
    add_rms_norm_kernel<<<rows, BLOCK, 0, g_stream>>>(x, y, weight, eps, out, n);
    return launch_status();
}

int atl_argmax_rows(const float* logits, int vocab, int rows, unsigned int* out) {
    if (rows == 0) return 0;
    argmax_rows_kernel<<<rows, BLOCK, 0, g_stream>>>(logits, vocab, out);
    return launch_status();
}

int atl_rope_write_kv(const float* qkv, int n_heads, int n_kv_heads, int head_dim,
                      const unsigned int* positions, float theta, const unsigned int* slots,
                      int rows, float* q, void* k_cache, void* v_cache, int kv_half) {
    int n = rows * (n_heads + 2 * n_kv_heads) * (head_dim / 2);
    if (n == 0) return 0;
    int blocks = (n + BLOCK - 1) / BLOCK;
    if (kv_half) {
        rope_write_kv_kernel<<<blocks, BLOCK, 0, g_stream>>>(
            qkv, n_heads, n_kv_heads, head_dim, positions, theta, slots, rows, q,
            static_cast<__half*>(k_cache), static_cast<__half*>(v_cache));
    } else {
        rope_write_kv_kernel<<<blocks, BLOCK, 0, g_stream>>>(
            qkv, n_heads, n_kv_heads, head_dim, positions, theta, slots, rows, q,
            static_cast<float*>(k_cache), static_cast<float*>(v_cache));
    }
    return launch_status();
}
