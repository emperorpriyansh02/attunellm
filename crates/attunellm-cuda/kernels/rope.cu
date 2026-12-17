// Rotary positions, Hugging Face's rotate-half layout: one thread per pair
// (i, i + head_dim / 2) of one head.

#include "common.cuh"

__global__ void rope_kernel(float* x, int n_heads, int head_dim, int pos, float theta) {
    // TODO step 9: the kernel.
}

int atl_rope(float* x, int n_heads, int head_dim, int pos, float theta) {
    // TODO step 9: launch the kernel, return its status.
    return ATL_TODO;
}
