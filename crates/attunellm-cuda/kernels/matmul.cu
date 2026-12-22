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

// Quantized weights (QuantMatrix in attunellm-core): int8 made at load, and
// the 4- and 8-bit integers of AWQ and GPTQ and the fp8 of FP8 checkpoints.
// Value (o, c) is (code - zero) * scale, one scale (and zero) per block of
// block_rows rows × `group` columns, numbered along the flat array when
// block_rows is 1. The T4 has no fp8 or int4 math: every path dequantizes to
// f32 or f16 as it reads, weight-only (activations stay f32, or f16 for the
// tensor cores).
//
// - Up to Q_ROWS rows: one warp per output reads its row of codes once for
//   all rows, a 16-byte load (16 codes, 32 for uint4) a lane at a time, all
//   in one block, the activations staged in shared memory as in the f16
//   kernel.
// - Up to Q_MMA_ROWS rows: tensor cores (WMMA 16×16×16), each block
//   dequantizing a 64 × 64 tile of codes to f16 in shared memory as it goes:
//   the codes are read from memory once per 64 rows.
// - More rows (a long prompt): the codes are dequantized to f16 a chunk of
//   outputs at a time, then cuBLAS's GEMM as for f16 weights.

#include <mma.h>

enum { Q_I8 = 0, Q_U4 = 1, Q_U8 = 2, Q_F8 = 3 };

constexpr int Q_ROWS = 16;
constexpr int Q_MMA_ROWS = 256;
// Values dequantized at a time for the cuBLAS path (32 MB of f16).
constexpr size_t Q_CHUNK = 16u << 20;

struct QMat {
    const unsigned char* codes;
    const void* scales;  // __half, or float for fp8
    const unsigned char* zeros;  // uint4 and uint8 only
    int group;
    int block_rows;
    int block_cols;  // blocks across a row of blocks: ceil(cols / group)
};

// Codes in one 16-byte load.
template <int C>
struct QVals {
    static constexpr int N = C == Q_U4 ? 32 : 16;
};

__device__ __forceinline__ size_t q_block(const QMat& m, size_t o, size_t c, size_t cols) {
    return m.block_rows == 1 ? (o * cols + c) / m.group
                             : (o / m.block_rows) * m.block_cols + c / m.group;
}

// The block's scale (fp8's with the 2^8 its decoding below leaves out).
template <int C>
__device__ __forceinline__ float q_scale(const QMat& m, size_t b) {
    if (C == Q_F8) return static_cast<const float*>(m.scales)[b] * 256.0f;
    return __half2float(static_cast<const __half*>(m.scales)[b]);
}

// What a block's codes, as q_raw reads them, subtract: its zero (uint4,
// uint8), 128 (int8, read as uint8 with the sign bit flipped), or none.
template <int C>
__device__ __forceinline__ float q_offset(const QMat& m, size_t b) {
    if (C == Q_U4 || C == Q_U8) return static_cast<float>(m.zeros[b]);
    if (C == Q_I8) return 128.0f;
    return 0.0f;
}

// Code j of a 32-bit word of codes (8 nibbles, or 4 bytes), as a float. An
// integer n < 2^23 is 2^23 + n in a float's mantissa: two instructions. An
// fp8 e4m3 byte, moved into an f16's sign, exponent and top mantissa bits,
// is its value over 2^8 (subnormals included), which q_scale puts back.
template <int C>
__device__ __forceinline__ float q_raw(unsigned int w, int j) {
    if (C == Q_U4) return __uint_as_float(0x4B000000u | ((w >> (4 * j)) & 15u)) - 8388608.0f;
    unsigned int b = (w >> (8 * j)) & 255u;
    if (C == Q_F8) {
        unsigned short h = static_cast<unsigned short>(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
        return __half2float(__ushort_as_half(h));
    }
    if (C == Q_I8) b ^= 0x80u;
    return __uint_as_float(0x4B000000u | b) - 8388608.0f;
}

// Value (o, c), one at a time (shapes the 16-byte loads do not fit).
template <int C>
__device__ __forceinline__ float q_value(const QMat& m, size_t o, size_t c, size_t cols) {
    size_t i = o * cols + c;
    unsigned int w = C == Q_U4 ? m.codes[i / 2] : m.codes[i];
    size_t b = q_block(m, o, c, cols);
    return (q_raw<C>(w, C == Q_U4 ? static_cast<int>(i % 2) : 0) - q_offset<C>(m, b)) *
           q_scale<C>(m, b);
}

// Word k of a 16-byte load.
__device__ __forceinline__ unsigned int q_word(const int4& raw, int k) {
    unsigned int w = static_cast<unsigned int>(raw.x);
    w = k == 1 ? static_cast<unsigned int>(raw.y) : w;
    w = k == 2 ? static_cast<unsigned int>(raw.z) : w;
    return k == 3 ? static_cast<unsigned int>(raw.w) : w;
}

template <int C, int R>
__global__ void matmul_q_kernel(QMat m, const float* x, float* out, int rows, int cols, int outs,
                                bool fast) {
    constexpr int V = QVals<C>::N;
    constexpr int PER_WORD = V / 4;
    __shared__ float xs[R * W16_TILE];
    int lane = threadIdx.x % WARP;
    int o = blockIdx.x * OUTS_PER_BLOCK + threadIdx.x / WARP;
    bool active = o < outs;
    size_t row0 = static_cast<size_t>(active ? o : 0) * cols;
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
        if (active && fast) {
            const int4* w4 =
                reinterpret_cast<const int4*>(m.codes + (row0 + c0) * (C == Q_U4 ? 4 : 8) / 8);
            for (int v = lane; v < n / V; v += WARP) {
                int4 raw = w4[v];
                size_t b = q_block(m, o, c0 + static_cast<size_t>(v) * V, cols);
                float s = q_scale<C>(m, b);
                float off = q_offset<C>(m, b);
                float part[R];
#pragma unroll
                for (int r = 0; r < R; ++r) part[r] = 0.0f;
                // The words in an order rotated by lane, so the lanes of a
                // quarter warp read different banks of `xs`.
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    int k = (k4 + lane) & 3;
                    unsigned int w = q_word(raw, k);
                    float wv[PER_WORD];
#pragma unroll
                    for (int j = 0; j < PER_WORD; ++j) wv[j] = q_raw<C>(w, j) - off;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float4* xr = reinterpret_cast<const float4*>(
                            xs + r * W16_TILE + v * V + k * PER_WORD);
#pragma unroll
                        for (int t = 0; t < PER_WORD / 4; ++t) {
                            float4 a = xr[t];
                            part[r] += wv[4 * t] * a.x + wv[4 * t + 1] * a.y + wv[4 * t + 2] * a.z +
                                       wv[4 * t + 3] * a.w;
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r] += part[r] * s;
            }
        } else if (active) {
            for (int c = lane; c < n; c += WARP) {
                float wv = q_value<C>(m, o, c0 + c, cols);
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

template <int C, int R>
static int launch_q(const QMat& m, const float* x, float* out, int rows, int cols, int outs,
                    bool fast) {
    int blocks = (outs + OUTS_PER_BLOCK - 1) / OUTS_PER_BLOCK;
    matmul_q_kernel<C, R><<<blocks, BLOCK, 0, g_stream>>>(m, x, out, rows, cols, outs, fast);
    return launch_status();
}

// The tensor-core kernel: a block of 4 warps makes a 64 × 64 tile of `out`
// (QM_BM rows × QM_BN outputs), each warp 32 × 32 of it.
constexpr int QM_BM = 64;
constexpr int QM_BN = 64;
constexpr int QM_BK = 64;
constexpr int QM_LD = QM_BK + 8;  // halves; rows stay 16-byte aligned, banks spread
constexpr int QM_THREADS = 128;
constexpr int QM_CLD = QM_BN + 4;  // floats, for the output tile

template <int C>
__global__ void __launch_bounds__(QM_THREADS)
    matmul_q_mma_kernel(QMat m, const float* x, float* out, int rows, int cols, int outs,
                        bool fast) {
    using namespace nvcuda;
    constexpr int V = QVals<C>::N;
    constexpr int PER_WORD = V / 4;
    // The two input tiles, then (reusing their memory) the output tile.
    constexpr int TILE_BYTES = 2 * QM_BM * QM_LD * 2;
    constexpr int OUT_BYTES = QM_BM * QM_CLD * 4;
    __shared__ __align__(32) unsigned char smem[TILE_BYTES > OUT_BYTES ? TILE_BYTES : OUT_BYTES];
    __half* xs = reinterpret_cast<__half*>(smem);
    __half* ws = xs + QM_BM * QM_LD;
    float* cs = reinterpret_cast<float*>(smem);
    int r0 = blockIdx.y * QM_BM;
    int o0 = blockIdx.x * QM_BN;
    int warp = threadIdx.x / WARP;
    int wm = warp / 2;
    int wn = warp % 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    bool x4 = cols % 4 == 0;
    for (int k0 = 0; k0 < cols; k0 += QM_BK) {
        // Activations: 64 rows × 64 columns, to f16.
        for (int i = threadIdx.x; i < QM_BM * QM_BK / 4; i += QM_THREADS) {
            int r = i / (QM_BK / 4);
            int c = (i % (QM_BK / 4)) * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r0 + r < rows) {
                const float* src = x + static_cast<size_t>(r0 + r) * cols + k0 + c;
                if (x4 && k0 + c + 3 < cols) {
                    v = *reinterpret_cast<const float4*>(src);
                } else {
                    v.x = k0 + c < cols ? src[0] : 0.0f;
                    v.y = k0 + c + 1 < cols ? src[1] : 0.0f;
                    v.z = k0 + c + 2 < cols ? src[2] : 0.0f;
                    v.w = k0 + c + 3 < cols ? src[3] : 0.0f;
                }
            }
            __half* dst = xs + r * QM_LD + c;
            dst[0] = __float2half_rn(v.x);
            dst[1] = __float2half_rn(v.y);
            dst[2] = __float2half_rn(v.z);
            dst[3] = __float2half_rn(v.w);
        }
        // Weights: 64 outputs × 64 columns of codes, dequantized to f16.
        if (fast) {
            for (int i = threadIdx.x; i < QM_BN * (QM_BK / V); i += QM_THREADS) {
                int n = i / (QM_BK / V);
                int c = (i % (QM_BK / V)) * V;
                size_t o = static_cast<size_t>(o0) + n;
                __half* dst = ws + n * QM_LD + c;
                if (o < static_cast<size_t>(outs) && k0 + c < cols) {
                    size_t first = o * cols + k0 + c;
                    int4 raw = *reinterpret_cast<const int4*>(m.codes +
                                                              first * (C == Q_U4 ? 4 : 8) / 8);
                    size_t b = q_block(m, o, k0 + c, cols);
                    float s = q_scale<C>(m, b);
                    float off = q_offset<C>(m, b);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        unsigned int w = q_word(raw, k);
#pragma unroll
                        for (int j = 0; j < PER_WORD; j += 2) {
                            *reinterpret_cast<__half2*>(dst + k * PER_WORD + j) =
                                __floats2half2_rn((q_raw<C>(w, j) - off) * s,
                                                  (q_raw<C>(w, j + 1) - off) * s);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < V; ++j) dst[j] = __float2half_rn(0.0f);
                }
            }
        } else {
            for (int i = threadIdx.x; i < QM_BN * QM_BK; i += QM_THREADS) {
                int n = i / QM_BK;
                int c = i % QM_BK;
                size_t o = static_cast<size_t>(o0) + n;
                float v = o < static_cast<size_t>(outs) && k0 + c < cols
                              ? q_value<C>(m, o, k0 + c, cols)
                              : 0.0f;
                ws[n * QM_LD + c] = __float2half_rn(v);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < QM_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                wmma::load_matrix_sync(a[i], xs + (wm * 32 + i * 16) * QM_LD + kk, QM_LD);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(b[j], ws + (wn * 32 + j * 16) * QM_LD + kk, QM_LD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(cs + (wm * 32 + i * 16) * QM_CLD + wn * 32 + j * 16, acc[i][j],
                                    QM_CLD, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < QM_BM * QM_BN; i += QM_THREADS) {
        int r = i / QM_BN;
        int n = i % QM_BN;
        if (r0 + r < rows && o0 + n < outs)
            out[static_cast<size_t>(r0 + r) * outs + o0 + n] = cs[r * QM_CLD + n];
    }
}

// Outputs [o0, o0 + n / cols) of the matrix, dequantized to f16.
template <int C>
__global__ void dequant_q_kernel(QMat m, size_t o0, int cols, size_t n, __half* out) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2half_rn(q_value<C>(m, o0 + i / cols, i % cols, cols));
    }
}

static __half* q_scratch = nullptr;
static size_t q_scratch_len = 0;

template <int C>
static int matmul_q(const QMat& m, const float* x, float* out, int rows, int cols, int outs) {
    constexpr int V = QVals<C>::N;
    // Whole 16-byte loads, each inside one block.
    bool fast = cols % V == 0 && m.group % V == 0;
    if (rows == 1) return launch_q<C, 1>(m, x, out, rows, cols, outs, fast);
    if (rows == 2) return launch_q<C, 2>(m, x, out, rows, cols, outs, fast);
    if (rows <= 4) return launch_q<C, 4>(m, x, out, rows, cols, outs, fast);
    if (rows <= 8) return launch_q<C, 8>(m, x, out, rows, cols, outs, fast);
    if (rows <= Q_ROWS) return launch_q<C, Q_ROWS>(m, x, out, rows, cols, outs, fast);
    if (rows <= Q_MMA_ROWS) {
        dim3 grid((outs + QM_BN - 1) / QM_BN, (rows + QM_BM - 1) / QM_BM);
        matmul_q_mma_kernel<C><<<grid, QM_THREADS, 0, g_stream>>>(m, x, out, rows, cols, outs,
                                                                  fast);
        return launch_status();
    }
    if (blas == nullptr) return ATL_CUBLAS_ERROR + CUBLAS_STATUS_NOT_INITIALIZED;
    size_t n = static_cast<size_t>(rows) * cols;
    int e = reserve_half_scratch(n);
    if (e != 0) return e;
    // The chunk: whole output rows, at most Q_CHUNK values (at least one row).
    size_t chunk_outs = Q_CHUNK / cols > 0 ? Q_CHUNK / cols : 1;
    if (chunk_outs > static_cast<size_t>(outs)) chunk_outs = outs;
    size_t chunk = chunk_outs * cols;
    if (chunk > q_scratch_len) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(g_stream, &capturing);
        if (ce != cudaSuccess) return ce;
        if (capturing != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
        __half* grown = nullptr;
        ce = cudaMalloc(&grown, chunk * sizeof(__half));
        if (ce != cudaSuccess) return ce;
        q_scratch = grown;  // the old one is kept: graphs may replay into it
        q_scratch_len = chunk;
    }
    to_half_kernel<<<blocks_for(rows * cols), BLOCK, 0, g_stream>>>(x, half_scratch, n);
    e = launch_status();
    if (e != 0) return e;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (size_t o0 = 0; o0 < static_cast<size_t>(outs); o0 += chunk_outs) {
        size_t mo = outs - o0 < chunk_outs ? outs - o0 : chunk_outs;
        size_t vals = mo * cols;
        dequant_q_kernel<C><<<blocks_for(static_cast<int>(vals < (1u << 30) ? vals : (1u << 30))),
                              BLOCK, 0, g_stream>>>(m, o0, cols, vals, q_scratch);
        e = launch_status();
        if (e != 0) return e;
        // As atl_matmul_w16's GEMM, for outputs [o0, o0 + mo): column-major
        // out (outs × rows) from row o0, leading dimension outs.
        cublasStatus_t s = cublasGemmEx(
            blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(mo), rows, cols, &alpha, q_scratch,
            CUDA_R_16F, cols, half_scratch, CUDA_R_16F, cols, &beta, out + o0, CUDA_R_32F, outs,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) return ATL_CUBLAS_ERROR + s;
    }
    return launch_status();
}

// GGUF's block formats, kept in their blocks (ggml types: Q4_0 2, Q4_1 3,
// Q5_0 6, Q5_1 7, Q8_0 8, Q2_K 10, Q3_K 11, Q4_K 12, Q5_K 13, Q6_K 14). Every
// kernel decodes 8 consecutive values at a time (as attunellm-quant's
// dequantize_block, after llama.cpp's dequantize_row_*): 8 values aligned to
// 8 never cross a sub-block, so their scale (and min) are worked out once.

template <int T>
struct GgmlBlock;
template <> struct GgmlBlock<2> { static constexpr int VALUES = 32, BYTES = 18; };
template <> struct GgmlBlock<3> { static constexpr int VALUES = 32, BYTES = 20; };
template <> struct GgmlBlock<6> { static constexpr int VALUES = 32, BYTES = 22; };
template <> struct GgmlBlock<7> { static constexpr int VALUES = 32, BYTES = 24; };
template <> struct GgmlBlock<8> { static constexpr int VALUES = 32, BYTES = 34; };
template <> struct GgmlBlock<10> { static constexpr int VALUES = 256, BYTES = 84; };
template <> struct GgmlBlock<11> { static constexpr int VALUES = 256, BYTES = 110; };
template <> struct GgmlBlock<12> { static constexpr int VALUES = 256, BYTES = 144; };
template <> struct GgmlBlock<13> { static constexpr int VALUES = 256, BYTES = 176; };
template <> struct GgmlBlock<14> { static constexpr int VALUES = 256, BYTES = 210; };

__device__ __forceinline__ float g_half(const unsigned char* b, int at) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(b[at] | (b[at + 1] << 8))));
}

__device__ __forceinline__ void g_scale_min_k4(int j, const unsigned char* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Values e0 .. e0 + 7 (e0 a multiple of 8) of block `b`.
template <int T>
__device__ __forceinline__ void g_decode8(const unsigned char* b, int e0, float* v) {
    if (T == 2 || T == 3) {  // Q4_0, Q4_1
        float d = g_half(b, 0);
        const unsigned char* qs = b + (T == 3 ? 4 : 2);
        int hi = e0 >= 16;
        int j0 = e0 - 16 * hi;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int q = (qs[j0 + k] >> (4 * hi)) & 15;
            v[k] = T == 3 ? static_cast<float>(q) * d + g_half(b, 2) : static_cast<float>(q - 8) * d;
        }
    } else if (T == 6 || T == 7) {  // Q5_0, Q5_1
        float d = g_half(b, 0);
        int at = T == 7 ? 4 : 2;
        float m = T == 7 ? g_half(b, 2) : 0.0f;
        unsigned int qh = b[at] | (b[at + 1] << 8) | (b[at + 2] << 16) | (static_cast<unsigned int>(b[at + 3]) << 24);
        const unsigned char* qs = b + at + 4;
        int hi = e0 >= 16;
        int j0 = e0 - 16 * hi;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int j = j0 + k;
            int x = ((qs[j] >> (4 * hi)) & 15) | (((qh >> (j + 16 * hi)) & 1) << 4);
            v[k] = T == 7 ? static_cast<float>(x) * d + m : static_cast<float>(x - 16) * d;
        }
    } else if (T == 8) {  // Q8_0
        float d = g_half(b, 0);
        const signed char* qs = reinterpret_cast<const signed char*>(b + 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = static_cast<float>(qs[e0 + k]) * d;
    } else if (T == 10) {  // Q2_K
        int n = e0 / 128, r = e0 % 128, j = r / 32, h = (r % 32) / 16, l0 = r % 16;
        int sc = b[n * 8 + j * 2 + h];
        float dl = g_half(b, 80) * static_cast<float>(sc & 0xF);
        float ml = g_half(b, 82) * static_cast<float>(sc >> 4);
        const unsigned char* q = b + 16 + 32 * n + 16 * h + l0;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = dl * static_cast<float>((q[k] >> (2 * j)) & 3) - ml;
    } else if (T == 11) {  // Q3_K
        int n = e0 / 128, r = e0 % 128, j = r / 32, h = (r % 32) / 16, l0 = r % 16;
        int is = n * 8 + j * 2 + h;
        const unsigned char* raw = b + 96;
        int low = is < 8 ? raw[is] & 0xF : raw[is - 8] >> 4;
        int high = (raw[8 + is % 4] >> (2 * (is / 4))) & 3;
        float dl = g_half(b, 108) * static_cast<float>(static_cast<signed char>(low | (high << 4)) - 32);
        const unsigned char* q = b + 32 + 32 * n + 16 * h + l0;
        const unsigned char* hm = b + 16 * h + l0;
        int bit = 1 << (4 * n + j);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            v[k] = dl * static_cast<float>(((q[k] >> (2 * j)) & 3) - ((hm[k] & bit) ? 0 : 4));
    } else if (T == 12 || T == 13) {  // Q4_K, Q5_K
        int j = e0 / 64, hi = (e0 % 64) / 32, l0 = e0 % 32;
        int sc, mn;
        g_scale_min_k4(2 * j + hi, b + 4, sc, mn);
        float d1 = g_half(b, 0) * static_cast<float>(sc);
        float m1 = g_half(b, 2) * static_cast<float>(mn);
        const unsigned char* q = b + (T == 13 ? 48 : 16) + 32 * j + l0;
        const unsigned char* qh = b + 16 + l0;
        int bit = 1 << (2 * j + hi);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int x = (q[k] >> (4 * hi)) & 15;
            if (T == 13 && (qh[k] & bit)) x += 16;
            v[k] = d1 * static_cast<float>(x) - m1;
        }
    } else if (T == 14) {  // Q6_K
        int n = e0 / 128, r = e0 % 128, quarter = r / 32, l0 = r % 32;
        float d = g_half(b, 208);
        float scale = d * static_cast<float>(static_cast<signed char>(b[192 + 8 * n + l0 / 16 + 2 * quarter]));
        const unsigned char* ql = b + 64 * n + 32 * (quarter & 1) + l0;
        const unsigned char* qh = b + 128 + 32 * n + l0;
        int shift = 4 * (quarter >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int x = ((ql[k] >> shift) & 15) | (((qh[k] >> (2 * quarter)) & 3) << 4);
            v[k] = scale * static_cast<float>(x - 32);
        }
    }
}

// Values (o, c .. c + 7) of a block-format matrix of `cols` columns.
template <int T>
__device__ __forceinline__ void g_values8(const unsigned char* codes, size_t o, size_t c, size_t cols,
                                          float* v) {
    size_t i = o * cols + c;
    size_t block = i / GgmlBlock<T>::VALUES;
    g_decode8<T>(codes + block * GgmlBlock<T>::BYTES, static_cast<int>(i % GgmlBlock<T>::VALUES), v);
}

// Up to Q_ROWS rows: a warp per output, each lane 8 values a step.
template <int T, int R>
__global__ void matmul_g_kernel(const unsigned char* codes, const float* x, float* out, int rows,
                                int cols, int outs) {
    __shared__ float xs[R * W16_TILE];
    int lane = threadIdx.x % WARP;
    int o = blockIdx.x * OUTS_PER_BLOCK + threadIdx.x / WARP;
    bool active = o < outs;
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
        if (active) {
            for (int c = 8 * lane; c < n; c += 8 * WARP) {
                float v[8];
                g_values8<T>(codes, o, c0 + c, cols, v);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float4* xr = reinterpret_cast<const float4*>(xs + r * W16_TILE + c);
                    float4 a = xr[0];
                    float4 b = xr[1];
                    acc[r] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x +
                              v[5] * b.y + v[6] * b.z + v[7] * b.w;
                }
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

template <int T, int R>
static int launch_g(const unsigned char* codes, const float* x, float* out, int rows, int cols, int outs) {
    int blocks = (outs + OUTS_PER_BLOCK - 1) / OUTS_PER_BLOCK;
    matmul_g_kernel<T, R><<<blocks, BLOCK, 0, g_stream>>>(codes, x, out, rows, cols, outs);
    return launch_status();
}

// The tensor-core kernel for blocks: as matmul_q_mma_kernel, decoding 8
// values at a time into the f16 tile.
template <int T>
__global__ void __launch_bounds__(QM_THREADS)
    matmul_g_mma_kernel(const unsigned char* codes, const float* x, float* out, int rows, int cols,
                        int outs) {
    using namespace nvcuda;
    constexpr int TILE_BYTES = 2 * QM_BM * QM_LD * 2;
    constexpr int OUT_BYTES = QM_BM * QM_CLD * 4;
    __shared__ __align__(32) unsigned char smem[TILE_BYTES > OUT_BYTES ? TILE_BYTES : OUT_BYTES];
    __half* xs = reinterpret_cast<__half*>(smem);
    __half* ws = xs + QM_BM * QM_LD;
    float* cs = reinterpret_cast<float*>(smem);
    int r0 = blockIdx.y * QM_BM;
    int o0 = blockIdx.x * QM_BN;
    int warp = threadIdx.x / WARP;
    int wm = warp / 2;
    int wn = warp % 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < cols; k0 += QM_BK) {
        for (int i = threadIdx.x; i < QM_BM * QM_BK / 4; i += QM_THREADS) {
            int r = i / (QM_BK / 4);
            int c = (i % (QM_BK / 4)) * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r0 + r < rows && k0 + c < cols)
                v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(r0 + r) * cols + k0 + c);
            __half* dst = xs + r * QM_LD + c;
            dst[0] = __float2half_rn(v.x);
            dst[1] = __float2half_rn(v.y);
            dst[2] = __float2half_rn(v.z);
            dst[3] = __float2half_rn(v.w);
        }
        for (int i = threadIdx.x; i < QM_BN * QM_BK / 8; i += QM_THREADS) {
            int n = i / (QM_BK / 8);
            int c = (i % (QM_BK / 8)) * 8;
            size_t o = static_cast<size_t>(o0) + n;
            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (o < static_cast<size_t>(outs) && k0 + c < cols) g_values8<T>(codes, o, k0 + c, cols, v);
            __half* dst = ws + n * QM_LD + c;
#pragma unroll
            for (int k = 0; k < 8; k += 2)
                *reinterpret_cast<__half2*>(dst + k) = __floats2half2_rn(v[k], v[k + 1]);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < QM_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                wmma::load_matrix_sync(a[i], xs + (wm * 32 + i * 16) * QM_LD + kk, QM_LD);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(b[j], ws + (wn * 32 + j * 16) * QM_LD + kk, QM_LD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(cs + (wm * 32 + i * 16) * QM_CLD + wn * 32 + j * 16, acc[i][j],
                                    QM_CLD, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < QM_BM * QM_BN; i += QM_THREADS) {
        int r = i / QM_BN;
        int n = i % QM_BN;
        if (r0 + r < rows && o0 + n < outs)
            out[static_cast<size_t>(r0 + r) * outs + o0 + n] = cs[r * QM_CLD + n];
    }
}

// Outputs [o0, o0 + n / cols) dequantized to f16, 8 values a thread.
template <int T>
__global__ void dequant_g_kernel(const unsigned char* codes, size_t o0, int cols, size_t n, __half* out) {
    for (size_t i = 8 * (blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x); i < n;
         i += 8 * static_cast<size_t>(gridDim.x) * blockDim.x) {
        float v[8];
        g_values8<T>(codes, o0 + i / cols, i % cols, cols, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) out[i + k] = __float2half_rn(v[k]);
    }
}

template <int T>
static int matmul_g(const unsigned char* codes, const float* x, float* out, int rows, int cols, int outs) {
    if (cols % 8 != 0) return cudaErrorInvalidValue;  // GGUF rows are whole blocks
    if (rows == 1) return launch_g<T, 1>(codes, x, out, rows, cols, outs);
    if (rows == 2) return launch_g<T, 2>(codes, x, out, rows, cols, outs);
    if (rows <= 4) return launch_g<T, 4>(codes, x, out, rows, cols, outs);
    if (rows <= 8) return launch_g<T, 8>(codes, x, out, rows, cols, outs);
    if (rows <= Q_ROWS) return launch_g<T, Q_ROWS>(codes, x, out, rows, cols, outs);
    if (rows <= Q_MMA_ROWS) {
        dim3 grid((outs + QM_BN - 1) / QM_BN, (rows + QM_BM - 1) / QM_BM);
        matmul_g_mma_kernel<T><<<grid, QM_THREADS, 0, g_stream>>>(codes, x, out, rows, cols, outs);
        return launch_status();
    }
    if (blas == nullptr) return ATL_CUBLAS_ERROR + CUBLAS_STATUS_NOT_INITIALIZED;
    size_t n = static_cast<size_t>(rows) * cols;
    int e = reserve_half_scratch(n);
    if (e != 0) return e;
    size_t chunk_outs = Q_CHUNK / cols > 0 ? Q_CHUNK / cols : 1;
    if (chunk_outs > static_cast<size_t>(outs)) chunk_outs = outs;
    size_t chunk = chunk_outs * cols;
    if (chunk > q_scratch_len) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(g_stream, &capturing);
        if (ce != cudaSuccess) return ce;
        if (capturing != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
        __half* grown = nullptr;
        ce = cudaMalloc(&grown, chunk * sizeof(__half));
        if (ce != cudaSuccess) return ce;
        q_scratch = grown;  // the old one is kept: graphs may replay into it
        q_scratch_len = chunk;
    }
    to_half_kernel<<<blocks_for(rows * cols), BLOCK, 0, g_stream>>>(x, half_scratch, n);
    e = launch_status();
    if (e != 0) return e;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (size_t o0 = 0; o0 < static_cast<size_t>(outs); o0 += chunk_outs) {
        size_t mo = outs - o0 < chunk_outs ? outs - o0 : chunk_outs;
        size_t vals = mo * cols;
        size_t threads = vals / 8;
        dequant_g_kernel<T><<<blocks_for(static_cast<int>(threads < (1u << 30) ? threads : (1u << 30))),
                              BLOCK, 0, g_stream>>>(codes, o0, cols, vals, q_scratch);
        e = launch_status();
        if (e != 0) return e;
        cublasStatus_t s = cublasGemmEx(
            blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(mo), rows, cols, &alpha, q_scratch,
            CUDA_R_16F, cols, half_scratch, CUDA_R_16F, cols, &beta, out + o0, CUDA_R_32F, outs,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) return ATL_CUBLAS_ERROR + s;
    }
    return launch_status();
}

int atl_matmul_q(int code, const void* codes, const void* scales, const void* zeros, int group,
                 int block_rows, const float* x, float* out, int rows, int cols, int outs) {
    if (rows == 0 || outs == 0) return 0;
    if (code < 100 && (group <= 0 || block_rows <= 0)) return cudaErrorInvalidValue;
    QMat m{static_cast<const unsigned char*>(codes), scales,
           static_cast<const unsigned char*>(zeros), group, block_rows, (cols + group - 1) / group};
    switch (code) {
        case Q_I8:
            return matmul_q<Q_I8>(m, x, out, rows, cols, outs);
        case Q_U4:
            return matmul_q<Q_U4>(m, x, out, rows, cols, outs);
        case Q_U8:
            return matmul_q<Q_U8>(m, x, out, rows, cols, outs);
        case Q_F8:
            return matmul_q<Q_F8>(m, x, out, rows, cols, outs);
        // GGUF blocks: 100 + the ggml type.
        case 102: return matmul_g<2>(m.codes, x, out, rows, cols, outs);
        case 103: return matmul_g<3>(m.codes, x, out, rows, cols, outs);
        case 106: return matmul_g<6>(m.codes, x, out, rows, cols, outs);
        case 107: return matmul_g<7>(m.codes, x, out, rows, cols, outs);
        case 108: return matmul_g<8>(m.codes, x, out, rows, cols, outs);
        case 110: return matmul_g<10>(m.codes, x, out, rows, cols, outs);
        case 111: return matmul_g<11>(m.codes, x, out, rows, cols, outs);
        case 112: return matmul_g<12>(m.codes, x, out, rows, cols, outs);
        case 113: return matmul_g<13>(m.codes, x, out, rows, cols, outs);
        case 114: return matmul_g<14>(m.codes, x, out, rows, cols, outs);
        default:
            return cudaErrorNotSupported;
    }
}
