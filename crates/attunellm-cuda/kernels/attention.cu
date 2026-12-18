// Paged causal attention for the newest token of each sequence: one block
// per (query head, sequence). The block scores every cached position of its
// sequence, softmaxes the scores, then averages the values. Position t of
// sequence b lives in cache slot
//     page_table[b * max_pages + t / page_size] * page_size + t % page_size.
// Query head h reads key/value head h / (n_heads / n_kv_heads).

#include "common.cuh"

__global__ void paged_attention_kernel(const float* q, const float* k_cache,
                                       const float* v_cache, const unsigned int* page_table,
                                       const unsigned int* seq_lens, float* scores, float* out,
                                       int n_heads, int n_kv_heads, int head_dim, int page_size,
                                       int max_pages) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int seq_len = static_cast<int>(seq_lens[b]);
    int kv_dim = n_kv_heads * head_dim;
    int q_dim = n_heads * head_dim;
    int kv_offset = (h / (n_heads / n_kv_heads)) * head_dim;
    const unsigned int* pages = page_table + static_cast<size_t>(b) * max_pages;
    const float* q_head = q + static_cast<size_t>(b) * q_dim + h * head_dim;
    // This head's own row of scores.
    float* s = scores + (static_cast<size_t>(b) * n_heads + h) * max_pages * page_size;
    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    // 1. Scores, and the largest one.
    float local_max = -INFINITY;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        size_t slot = static_cast<size_t>(pages[t / page_size]) * page_size + t % page_size;
        const float* k = k_cache + slot * kv_dim + kv_offset;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_head[d] * k[d];
        s[t] = dot * scale;
        local_max = fmaxf(local_max, s[t]);
    }
    float max_score = block_max(local_max);

    // 2. Softmax.
    float local_sum = 0.0f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        s[t] = expf(s[t] - max_score);
        local_sum += s[t];
    }
    float sum = block_sum(local_sum);
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) s[t] /= sum;
    __syncthreads();  // every weight is written before any thread reads them all

    // 3. The weighted average of the values, one output value per thread.
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            size_t slot = static_cast<size_t>(pages[t / page_size]) * page_size + t % page_size;
            acc += s[t] * v_cache[slot * kv_dim + kv_offset + d];
        }
        out[static_cast<size_t>(b) * q_dim + h * head_dim + d] = acc;
    }
}

int atl_paged_attention(const float* q, const float* k_cache, const float* v_cache,
                        const unsigned int* page_table, const unsigned int* seq_lens,
                        float* scores, float* out, int n_heads, int n_kv_heads, int head_dim,
                        int page_size, int max_pages, int batch) {
    if (n_heads == 0 || batch == 0) return 0;
    dim3 grid(n_heads, batch);
    paged_attention_kernel<<<grid, BLOCK>>>(q, k_cache, v_cache, page_table, seq_lens, scores,
                                            out, n_heads, n_kv_heads, head_dim, page_size,
                                            max_pages);
    return launch_status();
}
