// Causal attention for the newest token: one block per query head. The
// block scores every cached position, softmaxes the scores, then averages
// the values. Query head h reads key/value head h / (n_heads / n_kv_heads).

#include "common.cuh"

__global__ void attention_kernel(const float* q, const float* k_cache, const float* v_cache,
                                 float* scores, float* out, int n_heads, int n_kv_heads,
                                 int head_dim, int seq_len) {
    // TODO step 10: the kernel.
}

int atl_attention(const float* q, const float* k_cache, const float* v_cache, float* scores,
                  float* out, int n_heads, int n_kv_heads, int head_dim, int seq_len) {
    // TODO step 10: launch the kernel, return its status.
    return ATL_TODO;
}
