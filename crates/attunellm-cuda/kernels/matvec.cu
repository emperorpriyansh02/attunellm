// Matrix times vector: one warp per row, so the 32 lanes read a row's values
// side by side (coalesced) and add them up with warp shuffles.

#include "common.cuh"

constexpr int ROWS_PER_BLOCK = BLOCK / WARP;

__global__ void matvec_kernel(const float* w, const float* x, float* out, int rows, int cols) {
    int lane = threadIdx.x % WARP;
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= rows) return;  // the whole warp leaves together
    const float* w_row = w + static_cast<size_t>(row) * cols;
    float sum = 0.0f;
    for (int c = lane; c < cols; c += WARP) sum += w_row[c] * x[c];
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum;
}

int atl_matvec(const float* w, const float* x, float* out, int rows, int cols) {
    if (rows == 0) return 0;
    int blocks = (rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    matvec_kernel<<<blocks, BLOCK>>>(w, x, out, rows, cols);
    return launch_status();
}
