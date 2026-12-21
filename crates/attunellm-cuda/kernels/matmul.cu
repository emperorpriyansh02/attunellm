// `out[r] = w · x[r]` for each row of the batch.
//
// One row (a single sequence decoding) is a matrix-vector product, bound by
// reading the weights once: our own kernel, one warp per output. More rows
// reuse every weight they read, and cuBLAS's SGEMM does that best.

#include <cublas_v2.h>

#include "common.cuh"

constexpr int OUTS_PER_BLOCK = BLOCK / WARP;

static cublasHandle_t blas = nullptr;

// cuBLAS's own workspace, set once so it never allocates while a graph is
// being recorded.
constexpr size_t BLAS_WORKSPACE = 32u << 20;

int atl_init(void) {
    if (blas != nullptr) return 0;
    cudaError_t e = cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return e;
    cublasStatus_t s = cublasCreate(&blas);
    if (s != CUBLAS_STATUS_SUCCESS) {
        blas = nullptr;
        return ATL_CUBLAS_ERROR + s;
    }
    s = cublasSetStream(blas, g_stream);
    if (s != CUBLAS_STATUS_SUCCESS) return ATL_CUBLAS_ERROR + s;
    void* workspace = nullptr;
    e = cudaMalloc(&workspace, BLAS_WORKSPACE);
    if (e != cudaSuccess) return e;
    s = cublasSetWorkspace(blas, workspace, BLAS_WORKSPACE);
    if (s != CUBLAS_STATUS_SUCCESS) return ATL_CUBLAS_ERROR + s;
    // Plain FP32 arithmetic, never TF32, so results stay within the CPU tolerance.
    s = cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH);
    if (s != CUBLAS_STATUS_SUCCESS) return ATL_CUBLAS_ERROR + s;
    int device = 0;
    e = cudaGetDevice(&device);
    if (e != cudaSuccess) return e;
    e = cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, device);
    if (e != cudaSuccess) return e;
    e = cudaMalloc(&g_flash_tickets, FLASH_TICKETS * sizeof(unsigned int));
    if (e != cudaSuccess) return e;
    return cudaMemset(g_flash_tickets, 0, FLASH_TICKETS * sizeof(unsigned int));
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
        matvec_kernel<<<blocks, BLOCK, 0, g_stream>>>(w, x, out, outs, cols);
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

// Half-precision weights, float activations and sums, for up to W16_ROWS
// rows (a few sequences decoding): one warp per output, R rows per pass with R a power of two
// fixed at compile time, so a single sequence keeps one sum in a register and
// not sixteen. The block's 8 warps share the activations: a tile of W16_TILE
// columns of every row is staged in shared memory once, then each warp reads
// its weight row's tile once, two halves at a time, for all R rows. The
// weights are the bulk of what a decoding step reads, so storing them as half
// nearly halves its time.
// Past 4 rows the tensor-core path below is faster on a T4 (SmolLM2: a
// 32-row step took 6.6 ms there, an 8-row step 7.3 ms here).
constexpr int W16_ROWS = 4;
constexpr int W16_TILE = 512;

template <int R>
__global__ void matmul_w16_kernel(const __half* w, const float* x, float* out, int rows, int cols,
                                  int outs) {
    __shared__ float xs[R * W16_TILE];
    int lane = threadIdx.x % WARP;
    int o = blockIdx.x * OUTS_PER_BLOCK + threadIdx.x / WARP;
    bool active = o < outs;  // every thread still loads and waits with the block
    const __half* w_row = w + static_cast<size_t>(active ? o : 0) * cols;
    bool pairs = cols % 2 == 0;
    bool eights = cols % 8 == 0;  // rows then start 16-byte aligned
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int c0 = 0; c0 < cols; c0 += W16_TILE) {
        int n = cols - c0 < W16_TILE ? cols - c0 : W16_TILE;
        for (int i = threadIdx.x; i < R * W16_TILE; i += blockDim.x) {
            int r = i / W16_TILE;
            int c = i % W16_TILE;
            xs[i] = r < rows && c < n ? x[static_cast<size_t>(r) * cols + c0 + c] : 0.0f;
        }
        __syncthreads();
        if (active && eights) {
            // Eight halves (16 bytes) a load: n is a multiple of 8 here.
            const uint4* w8 = reinterpret_cast<const uint4*>(w_row + c0);
#pragma unroll 2
            for (int c8 = lane; c8 < n / 8; c8 += WARP) {
                uint4 raw = w8[c8];
                const __half2* h = reinterpret_cast<const __half2*>(&raw);
                float2 w01 = __half22float2(h[0]);
                float2 w23 = __half22float2(h[1]);
                float2 w45 = __half22float2(h[2]);
                float2 w67 = __half22float2(h[3]);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float4* xr = reinterpret_cast<const float4*>(xs + r * W16_TILE) + 2 * c8;
                    float4 a = xr[0];
                    float4 b = xr[1];
                    acc[r] += w01.x * a.x + w01.y * a.y + w23.x * a.z + w23.y * a.w +
                              w45.x * b.x + w45.y * b.y + w67.x * b.z + w67.y * b.w;
                }
            }
        } else if (active && pairs) {
            // n is even here: W16_TILE is even, and so is cols.
            const __half2* w2 = reinterpret_cast<const __half2*>(w_row + c0);
#pragma unroll 4
            for (int c2 = lane; c2 < n / 2; c2 += WARP) {
                float2 wv = __half22float2(w2[c2]);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float2 xv = reinterpret_cast<const float2*>(xs + r * W16_TILE)[c2];
                    acc[r] += wv.x * xv.x + wv.y * xv.y;
                }
            }
        } else if (active) {
            for (int c = lane; c < n; c += WARP) {
                float wv = __half2float(w_row[c0 + c]);
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r] += wv * xs[r * W16_TILE + c];
            }
        }
        __syncthreads();
    }
    if (!active) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = warp_sum(acc[r]);
        if (lane == 0 && r < rows) out[static_cast<size_t>(r) * outs + o] = sum;
    }
}

template <int R>
static int launch_w16(const __half* w, const float* x, float* out, int rows, int cols, int outs) {
    int blocks = (outs + OUTS_PER_BLOCK - 1) / OUTS_PER_BLOCK;
    matmul_w16_kernel<R><<<blocks, BLOCK, 0, g_stream>>>(w, x, out, rows, cols, outs);
    return launch_status();
}

// Larger batches (prefill, and decoding many sequences) go to the tensor cores: the activations are
// rounded to half into a scratch buffer and cuBLAS multiplies half by half
// with float sums and a float result. The scratch only grows, and never
// while a graph is being captured: a capture that needs more fails, and the
// caller runs the step without a graph. A buffer it outgrows is kept, not
// freed: a graph recorded earlier still points at it, and replays into it.
static __half* half_scratch = nullptr;
static size_t half_scratch_len = 0;

__global__ void to_half_kernel(const float* x, __half* out, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = __float2half_rn(x[i]);
}

static int reserve_half_scratch(size_t n) {
    if (n <= half_scratch_len) return 0;
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    cudaError_t e = cudaStreamIsCapturing(g_stream, &capturing);
    if (e != cudaSuccess) return e;
    if (capturing != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
    // Grow by at least half, so a run of growing prompts makes few buffers.
    size_t len = n > half_scratch_len + half_scratch_len / 2 ? n : half_scratch_len + half_scratch_len / 2;
    __half* grown = nullptr;
    e = cudaMalloc(&grown, len * sizeof(__half));
    if (e != cudaSuccess) return e;
    half_scratch = grown;  // the old one is kept: graphs may replay into it
    half_scratch_len = len;
    return 0;
}

int atl_matmul_w16(const void* w, const float* x, float* out, int rows, int cols, int outs) {
    if (rows == 0 || outs == 0) return 0;
    const __half* wh = static_cast<const __half*>(w);
    if (rows == 1) return launch_w16<1>(wh, x, out, rows, cols, outs);
    if (rows == 2) return launch_w16<2>(wh, x, out, rows, cols, outs);
    if (rows <= W16_ROWS) return launch_w16<W16_ROWS>(wh, x, out, rows, cols, outs);
    if (blas == nullptr) return ATL_CUBLAS_ERROR + CUBLAS_STATUS_NOT_INITIALIZED;
    size_t n = static_cast<size_t>(rows) * cols;
    int e = reserve_half_scratch(n);
    if (e != 0) return e;
    to_half_kernel<<<blocks_for(rows * cols), BLOCK, 0, g_stream>>>(x, half_scratch, n);
    e = launch_status();
    if (e != 0) return e;
    // The same transposition as atl_matmul's SGEMM.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outs, rows, cols, &alpha, w,
                                    CUDA_R_16F, cols, half_scratch, CUDA_R_16F, cols, &beta, out,
                                    CUDA_R_32F, outs, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return s == CUBLAS_STATUS_SUCCESS ? launch_status() : ATL_CUBLAS_ERROR + s;
}
