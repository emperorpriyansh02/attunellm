// Matrix times vector: one warp per row, so the 32 lanes read a row's values
// side by side (coalesced) and add them up with warp shuffles.

#include "common.cuh"

constexpr int ROWS_PER_BLOCK = BLOCK / WARP;

__global__ void matvec_kernel(const float* w, const float* x, float* out, int rows, int cols) {
    // TODO step 9: the kernel.
}

int atl_matvec(const float* w, const float* x, float* out, int rows, int cols) {
    // TODO step 9: launch the kernel, return its status.
    return ATL_TODO;
}
