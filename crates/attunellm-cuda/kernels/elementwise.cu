// One thread per value: SwiGLU and the residual add.

#include "common.cuh"

__global__ void silu_mul_kernel(const float* gate, const float* up, float* out, int n) {
    // TODO step 8: the kernel.
}

__global__ void add_kernel(float* x, const float* y, int n) {
    // TODO step 8: the kernel.
}

int atl_silu_mul(const float* gate, const float* up, float* out, int n) {
    // TODO step 8: launch the kernel, return its status.
    return ATL_TODO;
}

int atl_add_in_place(float* x, const float* y, int n) {
    // TODO step 8: launch the kernel, return its status.
    return ATL_TODO;
}
