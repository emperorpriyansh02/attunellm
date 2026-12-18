// RMSNorm: one block for the whole vector.

#include "common.cuh"

__global__ void rms_norm_kernel(const float* x, const float* weight, float eps, float* out, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
    float mean_square = block_sum(sum) / n;
    float scale = 1.0f / sqrtf(mean_square + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * scale * weight[i];
}

int atl_rms_norm(const float* x, const float* weight, float eps, float* out, int n) {
    if (n == 0) return 0;
    rms_norm_kernel<<<1, BLOCK>>>(x, weight, eps, out, n);
    return launch_status();
}
