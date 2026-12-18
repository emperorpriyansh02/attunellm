// Rotary positions, Hugging Face's rotate-half layout: one thread per pair
// (i, i + head_dim / 2) of one head.

#include "common.cuh"

__global__ void rope_kernel(float* x, int n_heads, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_heads * half) return;
    int i = idx % half;
    float* head = x + (idx / half) * head_dim;
    float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    float sin_a, cos_a;
    sincosf(static_cast<float>(pos) * inv_freq, &sin_a, &cos_a);
    float a = head[i];
    float b = head[i + half];
    head[i] = a * cos_a - b * sin_a;
    head[i + half] = b * cos_a + a * sin_a;
}

int atl_rope(float* x, int n_heads, int head_dim, int pos, float theta) {
    int pairs = n_heads * (head_dim / 2);
    if (pairs == 0) return 0;
    rope_kernel<<<(pairs + BLOCK - 1) / BLOCK, BLOCK>>>(x, n_heads, head_dim, pos, theta);
    return launch_status();
}
