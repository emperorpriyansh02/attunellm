// `out[r] = w · x[r]` for each row of the batch.
//
// One row (a single sequence decoding) is a matrix-vector product, bound by
// reading the weights once: our own kernel, one warp per output. More rows
// reuse every weight they read, and cuBLAS's SGEMM does that best.

#include <cublas_v2.h>

#include "common.cuh"

constexpr int OUTS_PER_BLOCK = BLOCK / WARP;

static cublasHandle_t blas = nullptr;

int atl_init(void) {
    if (blas != nullptr) return 0;
    cublasStatus_t s = cublasCreate(&blas);
    if (s != CUBLAS_STATUS_SUCCESS) {
        blas = nullptr;
        return ATL_CUBLAS_ERROR + s;
    }
    // Plain FP32 arithmetic, never TF32, so results stay within the CPU tolerance.
    s = cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH);
    return s == CUBLAS_STATUS_SUCCESS ? 0 : ATL_CUBLAS_ERROR + s;
}

__global__ void matvec_kernel(const float* w, const float* x, float* out, int outs, int cols) {
    int lane = threadIdx.x % WARP;
    int o = blockIdx.x * OUTS_PER_BLOCK + threadIdx.x / WARP;
    if (o >= outs) return;  // the whole warp leaves together
    const float* w_row = w + static_cast<size_t>(o) * cols;
    float sum = 0.0f;
    for (int c = lane; c < cols; c += WARP) sum += w_row[c] * x[c];
    sum = warp_sum(sum);
    if (lane == 0) out[o] = sum;
}

int atl_matmul(const float* w, const float* x, float* out, int rows, int cols, int outs) {
    if (rows == 0 || outs == 0) return 0;
    if (rows == 1) {
        int blocks = (outs + OUTS_PER_BLOCK - 1) / OUTS_PER_BLOCK;
        matvec_kernel<<<blocks, BLOCK>>>(w, x, out, outs, cols);
        return launch_status();
    }
    if (blas == nullptr) return ATL_CUBLAS_ERROR + CUBLAS_STATUS_NOT_INITIALIZED;
    // cuBLAS is column-major. Row-major w (outs × cols) is column-major
    // (cols × outs), so it is transposed; row-major x (rows × cols) is
    // column-major (cols × rows), used as is; and column-major out
    // (outs × rows) is row-major (rows × outs), which is what we want.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t s = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, outs, rows, cols, &alpha, w,
                                   cols, x, cols, &beta, out, outs);
    return s == CUBLAS_STATUS_SUCCESS ? launch_status() : ATL_CUBLAS_ERROR + s;
}
