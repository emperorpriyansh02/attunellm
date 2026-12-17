// RMSNorm: one block for the whole vector.

#include "common.cuh"

__global__ void rms_norm_kernel(const float* x, const float* weight, float eps, float* out, int n) {
    // TODO step 8: the kernel.
}

int atl_rms_norm(const float* x, const float* weight, float eps, float* out, int n) {
    // TODO step 8: launch the kernel, return its status.
    return ATL_TODO;
}
