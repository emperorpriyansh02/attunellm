// One thread per value: SwiGLU and the residual add.

#include "common.cuh"

__global__ void silu_mul_kernel(const float* gate, const float* up, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

__global__ void add_kernel(float* x, const float* y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        x[i] += y[i];
    }
}

int atl_silu_mul(const float* gate, const float* up, float* out, int n) {
    if (n == 0) return 0;
    silu_mul_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(gate, up, out, n);
    return launch_status();
}

int atl_add_in_place(float* x, const float* y, int n) {
    if (n == 0) return 0;
    add_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(x, y, n);
    return launch_status();
}
