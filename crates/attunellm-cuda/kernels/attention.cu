// Causal attention for the newest token: one block per query head. The
// block scores every cached position, softmaxes the scores, then averages
// the values. Query head h reads key/value head h / (n_heads / n_kv_heads).

#include "common.cuh"

__global__ void attention_kernel(const float* q, const float* k_cache, const float* v_cache,
                                 float* scores, float* out, int n_heads, int n_kv_heads,
                                 int head_dim, int seq_len) {
    int h = blockIdx.x;
    int kv_dim = n_kv_heads * head_dim;
    int kv_offset = (h / (n_heads / n_kv_heads)) * head_dim;
    const float* q_head = q + h * head_dim;
    float* s = scores + static_cast<size_t>(h) * seq_len;  // this head's own row
    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    // 1. Scores, and the largest one.
    float local_max = -INFINITY;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        const float* k = k_cache + static_cast<size_t>(t) * kv_dim + kv_offset;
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
            acc += s[t] * v_cache[static_cast<size_t>(t) * kv_dim + kv_offset + d];
        }
        out[h * head_dim + d] = acc;
    }
}

int atl_attention(const float* q, const float* k_cache, const float* v_cache, float* scores,
                  float* out, int n_heads, int n_kv_heads, int head_dim, int seq_len) {
    if (n_heads == 0) return 0;
    attention_kernel<<<n_heads, BLOCK>>>(q, k_cache, v_cache, scores, out, n_heads, n_kv_heads,
                                         head_dim, seq_len);
    return launch_status();
}
