// `out[r] = w · x[r]` for each row of the batch.
//
// One row (a single sequence decoding) is a matrix-vector product, bound by
// reading the weights once: our own kernel, one warp per output. More rows
// reuse every weight they read, and cuBLAS's SGEMM does that best.

#include <cublas_v2.h>

#include "common.cuh"
#include "experts.cuh"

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
    const int experts = experts_init();
    if (experts != 0) return experts;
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

// The usual case of the above (cols a multiple of 8, x on 16 bytes): no
// shared memory and no barriers. Each lane keeps two 16-byte loads of
// weights in flight and reads x through the cache, so no warp waits at a
// barrier for the slowest of its block.
template <int R>
__global__ void __launch_bounds__(BLOCK)
    matvec_w16_kernel(const __half* __restrict__ w, const float* __restrict__ x, float* out, int rows,
                      int cols, int outs) {
    constexpr int AHEAD = 2;
    int lane = threadIdx.x % WARP;
    int o = blockIdx.x * OUTS_PER_BLOCK + threadIdx.x / WARP;
    if (o >= outs) return;  // the whole warp leaves together
    const uint4* w8 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(o) * cols);
    int chunks = cols / 8;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int c0 = lane; c0 < chunks; c0 += AHEAD * WARP) {
        uint4 raw[AHEAD];
#pragma unroll
        for (int u = 0; u < AHEAD; ++u)
            if (c0 + u * WARP < chunks) raw[u] = __ldg(w8 + c0 + u * WARP);
#pragma unroll
        for (int u = 0; u < AHEAD; ++u) {
            int c8 = c0 + u * WARP;
            if (c8 >= chunks) break;
            const __half2* h = reinterpret_cast<const __half2*>(&raw[u]);
            float2 w01 = __half22float2(h[0]);
            float2 w23 = __half22float2(h[1]);
            float2 w45 = __half22float2(h[2]);
            float2 w67 = __half22float2(h[3]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                // Rows past `rows` (R rounds up) read row 0 again; never written.
                const float4* xr = reinterpret_cast<const float4*>(
                                       x + static_cast<size_t>(r < rows ? r : 0) * cols) +
                                   2 * c8;
                float4 a = __ldg(xr);
                float4 b = __ldg(xr + 1);
                acc[r] += w01.x * a.x + w01.y * a.y + w23.x * a.z + w23.y * a.w + w45.x * b.x +
                          w45.y * b.y + w67.x * b.z + w67.y * b.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = warp_sum(acc[r]);
        if (lane == 0 && r < rows) out[static_cast<size_t>(r) * outs + o] = sum;
    }
}

template <int R>
static int launch_w16(const __half* w, const float* x, float* out, int rows, int cols, int outs) {
    int blocks = (outs + OUTS_PER_BLOCK - 1) / OUTS_PER_BLOCK;
    if (cols % 8 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(w) % 16 == 0) {
        matvec_w16_kernel<R><<<blocks, BLOCK, 0, g_stream>>>(w, x, out, rows, cols, outs);
    } else {
        matmul_w16_kernel<R><<<blocks, BLOCK, 0, g_stream>>>(w, x, out, rows, cols, outs);
    }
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

int atl_reserve_scratch(size_t inputs, size_t cached) {
    const int e = reserve_half_scratch(inputs);
    float* kv = nullptr;
    return e != 0 || cached == 0 ? e : int8_cache_scratch(cached, &kv);
}

int half_activations(const Inputs& x, int rows, int cols, const __half** out) {
    if (x.half) {
        *out = static_cast<const __half*>(x.at);
        return 0;
    }
    size_t n = static_cast<size_t>(rows) * cols;
    int e = reserve_half_scratch(n);
    if (e != 0) return e;
    to_half_kernel<<<blocks_for(rows * cols), BLOCK, 0, g_stream>>>(x.floats(), half_scratch, n);
    *out = half_scratch;
    return launch_status();
}

// Probabilities as halves: times 2^15, so that one of 1 still fits and those
// down to 2e-12 are not lost; the product is divided by as much.
constexpr float SHARE_SCALE = 32768.0f;

__global__ void shares_to_half_kernel(const float* x, __half* out, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = __float2half_rn(x[i] * SHARE_SCALE);
}

// Row-major shares (rows x tokens) times a row-major table (tokens x row_len):
// for column-major cuBLAS the table stands left, and neither is transposed.
int atl_mix_table(const float* shares, const void* table, int half, int tokens, int row_len, int rows, float* out) {
    if (rows == 0) return 0;
    if (blas == nullptr) return ATL_CUBLAS_ERROR + CUBLAS_STATUS_NOT_INITIALIZED;
    const float one = 1.0f, back = 1.0f / SHARE_SCALE, beta = 0.0f;
    if (!half) {
        const cublasStatus_t s = cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, row_len, rows, tokens, &one,
                                             static_cast<const float*>(table), row_len, shares, tokens, &beta, out,
                                             row_len);
        return s == CUBLAS_STATUS_SUCCESS ? launch_status() : ATL_CUBLAS_ERROR + s;
    }
    const size_t n = static_cast<size_t>(rows) * tokens;
    const int e = reserve_half_scratch(n);
    if (e != 0) return e;
    shares_to_half_kernel<<<blocks_for(rows * tokens), BLOCK, 0, g_stream>>>(shares, half_scratch, n);
    const int launched = launch_status();
    if (launched != 0) return launched;
    const cublasStatus_t s =
        cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, row_len, rows, tokens, &back, table, CUDA_R_16F, row_len,
                     half_scratch, CUDA_R_16F, tokens, &beta, out, CUDA_R_32F, row_len, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT);
    return s == CUBLAS_STATUS_SUCCESS ? launch_status() : ATL_CUBLAS_ERROR + s;
}

int atl_matmul_w16(const void* w, const void* x, int x_half, void* out, int out_half, int rows, int cols, int outs) {
    if (rows == 0 || outs == 0) return 0;
    const __half* wh = static_cast<const __half*>(w);
    const Inputs in{x, x_half != 0};
    const Outputs to{out, out_half != 0};
    if (rows <= W16_ROWS) {
        if (in.half || to.half) return cudaErrorInvalidValue;
        if (rows == 1) return launch_w16<1>(wh, in.floats(), to.floats(), rows, cols, outs);
        if (rows == 2) return launch_w16<2>(wh, in.floats(), to.floats(), rows, cols, outs);
        return launch_w16<W16_ROWS>(wh, in.floats(), to.floats(), rows, cols, outs);
    }
    const __half* xh = nullptr;
    const int e = half_activations(in, rows, cols, &xh);
    // The same transposition as atl_matmul's SGEMM.
    return e != 0 ? e : gemm_halves(wh, xh, to, 0, rows, cols, outs, outs);
}

// Quantized weights (QuantMatrix in attunellm-core): int8 made at load, and
// the 4- and 8-bit integers of AWQ and GPTQ and the fp8 of FP8 checkpoints.
// Value (o, c) is (code - zero) * scale, one scale (and zero) per block of
// block_rows rows × `group` columns, numbered along the flat array when
// block_rows is 1. The T4 has no fp8 or int4 math: every path dequantizes to
// f32 or f16 as it reads, weight-only (activations stay f32, or f16 for the
// tensor cores).
//
// - Up to Q_ROWS rows (decoding a few sequences): one warp per output reads
//   its row of codes once for all rows, a 16-byte load (16 codes, 32 for
//   uint4) a lane at a time, all in one block, f32 activations staged in
//   shared memory as in the f16 kernel.
// - Up to Q_MMA_ROWS rows (many sequences, short prompts): tensor cores
//   (WMMA 16×16×16, matmul_k2_kernel): the codes are dequantized to f16 in
//   shared memory as they are read, once per 16, 32 or 64 rows.
// - More rows (a long prompt): the codes are dequantized to f16 a chunk of
//   outputs at a time, then cuBLAS's GEMM as for f16 weights.

#include <mma.h>

enum { Q_I8 = 0, Q_U4 = 1, Q_U8 = 2, Q_F8 = 3, Q_F4 = 4 };

// Two codes a byte.
template <int C>
constexpr bool Q_NIBBLES = C == Q_U4 || C == Q_F4;

constexpr int Q_ROWS = 4;
constexpr int Q_MMA_ROWS = 256;
// Values dequantized at a time for the cuBLAS path (32 MB of f16).
constexpr size_t Q_CHUNK = 16u << 20;

struct QMat {
    const unsigned char* codes;
    const void* scales;  // __half, or float for fp8 and fp4
    const unsigned char* zeros;  // uint4 and uint8 only
    int group;
    int block_rows;
    int block_cols;  // blocks across a row of blocks: ceil(cols / group)
};

// Codes in one 16-byte load.
template <int C>
struct QVals {
    static constexpr int N = Q_NIBBLES<C> ? 32 : 16;
};

__device__ __forceinline__ size_t q_block(const QMat& m, size_t o, size_t c, size_t cols) {
    return m.block_rows == 1 ? (o * cols + c) / m.group
                             : (o / m.block_rows) * m.block_cols + c / m.group;
}

// The block's scale (fp8's with the 2^8 its decoding below leaves out).
template <int C>
__device__ __forceinline__ float q_scale(const QMat& m, size_t b) {
    if (C == Q_F8) return static_cast<const float*>(m.scales)[b] * 256.0f;
    if (C == Q_F4) return static_cast<const float*>(m.scales)[b];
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
    if (C == Q_F4) {
        // Sign, exponent and mantissa in an f16's places: the value over 2^14.
        const unsigned int b = (w >> (4 * j)) & 15u;
        return __half2float(__ushort_as_half(static_cast<unsigned short>((b & 8u) << 12 | (b & 7u) << 9))) * 16384.0f;
    }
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
    unsigned int w = Q_NIBBLES<C> ? m.codes[i / 2] : m.codes[i];
    size_t b = q_block(m, o, c, cols);
    return (q_raw<C>(w, Q_NIBBLES<C> ? static_cast<int>(i % 2) : 0) - q_offset<C>(m, b)) *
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
                reinterpret_cast<const int4*>(m.codes + (row0 + c0) * (Q_NIBBLES<C> ? 4 : 8) / 8);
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

// Decoding a few sequences, the usual case (16-byte loads fit, x on 16
// bytes): a warp per output as above, but no shared memory and no barriers.
// Each lane keeps two 16-byte loads of codes in flight and reads x through
// the cache, so a warp is never held at a barrier waiting for the slowest
// of its block; a block's scale index is worked out from the output's first
// block, not by a 64-bit division per load.
template <int C, int R>
__global__ void __launch_bounds__(BLOCK)
    matvec_q_kernel(QMat m, const float* __restrict__ x, float* out, int rows, int cols, int outs) {
    constexpr int V = QVals<C>::N;
    constexpr int PER_WORD = V / 4;
    constexpr int AHEAD = 2;
    int lane = threadIdx.x % WARP;
    int o = blockIdx.x * OUTS_PER_BLOCK + threadIdx.x / WARP;
    if (o >= outs) return;  // the whole warp leaves together
    const int4* w4 =
        reinterpret_cast<const int4*>(m.codes + static_cast<size_t>(o) * cols * (Q_NIBBLES<C> ? 4 : 8) / 8);
    // Block (o, c) is first + c / group, unless a row's groups run on into
    // the next row (block_rows 1, cols not a multiple of group).
    bool whole = m.block_rows > 1 || cols % m.group == 0;
    size_t first = m.block_rows > 1 ? static_cast<size_t>(o / m.block_rows) * m.block_cols
                                    : static_cast<size_t>(o) * (cols / m.group);
    int chunks = cols / V;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int v0 = lane; v0 < chunks; v0 += AHEAD * WARP) {
        int4 raw[AHEAD];
        float s[AHEAD], off[AHEAD];
#pragma unroll
        for (int u = 0; u < AHEAD; ++u) {
            int v = v0 + u * WARP;
            if (v < chunks) {
                raw[u] = __ldg(w4 + v);
                size_t c = static_cast<size_t>(v) * V;
                size_t b = whole ? first + c / m.group : q_block(m, o, c, cols);
                s[u] = q_scale<C>(m, b);
                off[u] = q_offset<C>(m, b);
            }
        }
#pragma unroll
        for (int u = 0; u < AHEAD; ++u) {
            int v = v0 + u * WARP;
            if (v >= chunks) break;
            float part[R];
#pragma unroll
            for (int r = 0; r < R; ++r) part[r] = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned int w = q_word(raw[u], k);
                float wv[PER_WORD];
#pragma unroll
                for (int j = 0; j < PER_WORD; ++j) wv[j] = q_raw<C>(w, j) - off[u];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    // Rows past `rows` (R rounds up) read row 0 again; never written.
                    const float4* xr = reinterpret_cast<const float4*>(
                        x + static_cast<size_t>(r < rows ? r : 0) * cols + v * V + k * PER_WORD);
#pragma unroll
                    for (int t = 0; t < PER_WORD / 4; ++t) {
                        float4 a = __ldg(xr + t);
                        part[r] += wv[4 * t] * a.x + wv[4 * t + 1] * a.y + wv[4 * t + 2] * a.z +
                                   wv[4 * t + 3] * a.w;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] += part[r] * s[u];
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = warp_sum(acc[r]);
        if (lane == 0 && r < rows) out[static_cast<size_t>(r) * outs + o] = sum;
    }
}

template <int C, int R>
static int launch_vq(const QMat& m, const float* x, float* out, int rows, int cols, int outs) {
    int blocks = (outs + OUTS_PER_BLOCK - 1) / OUTS_PER_BLOCK;
    matvec_q_kernel<C, R><<<blocks, BLOCK, 0, g_stream>>>(m, x, out, rows, cols, outs);
    return launch_status();
}

static bool on16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

// A tile policy's per-warp state (fetched codes), by policy and tile width.
template <class Tile, int BN>
struct TileState;

// The tensor-core kernel: a block of K2_WARPS warps makes a (16·MT) × BN
// tile of `out`, the warps splitting the inputs between them in chunks of
// K2_BK and adding their tiles at the end. Each warp writes its chunk of
// activations (rounded to f16 once, in half_scratch) and of weights
// (dequantized to f16 by the tile policy) to shared memory of its own, and
// fetches its next chunk while the tensor cores work on this one.
constexpr int K2_WARPS = 4;
constexpr int K2_BK = 32;
constexpr int K2_LD = K2_BK + 8;  // halves: rows stay 16-byte aligned, banks spread

// Separate-scale codes (int8, uint4, uint8, fp8): each lane fetches 16-byte
// loads of codes with their block's scale and offset, then decodes them.
template <int C>
struct ScaledTile {
    struct Params {
        QMat m;
        int cols;
        int outs;
    };
    static constexpr int V = QVals<C>::N;
    static constexpr int PER_OUT = K2_BK / V;  // loads a row of the chunk: 2, or 1 (uint4)
    static constexpr int PER_WORD = V / 4;
};

template <int C, int BN>
struct ScaledTileState {
    using T = ScaledTile<C>;
    static constexpr int LOADS = BN * T::PER_OUT / WARP;
    const typename T::Params& p;
    int4 raw[LOADS];
    float scale[LOADS];
    float off[LOADS];
    __device__ explicit ScaledTileState(const typename T::Params& params) : p(params) {}
    __device__ void fetch(int o0, int k0, int lane) {
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            int i = lane + WARP * j;
            int n = i / T::PER_OUT;
            int c = k0 + (i % T::PER_OUT) * T::V;
            size_t o = static_cast<size_t>(o0) + n;
            if (o < static_cast<size_t>(p.outs)) {
                raw[j] = *reinterpret_cast<const int4*>(p.m.codes + (o * p.cols + c) * (Q_NIBBLES<C> ? 4 : 8) / 8);
                size_t b = q_block(p.m, o, c, p.cols);
                scale[j] = q_scale<C>(p.m, b);
                off[j] = q_offset<C>(p.m, b);
            } else {
                raw[j] = make_int4(0, 0, 0, 0);
                scale[j] = 0.0f;
                off[j] = 0.0f;
            }
        }
    }
    __device__ void store(__half* ws, int lane) const {
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            int i = lane + WARP * j;
            __half* dst = ws + (i / T::PER_OUT) * K2_LD + (i % T::PER_OUT) * T::V;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned int w = q_word(raw[j], k);
#pragma unroll
                for (int t = 0; t < T::PER_WORD; t += 2)
                    *reinterpret_cast<__half2*>(dst + k * T::PER_WORD + t) =
                        __floats2half2_rn((q_raw<C>(w, t) - off[j]) * scale[j],
                                          (q_raw<C>(w, t + 1) - off[j]) * scale[j]);
            }
        }
    }
};

template <int C, int BN>
struct TileState<ScaledTile<C>, BN> : ScaledTileState<C, BN> {
    __device__ explicit TileState(const typename ScaledTile<C>::Params& p) : ScaledTileState<C, BN>(p) {}
};

template <class Tile, int MT, int BN>
__global__ void __launch_bounds__(K2_WARPS * WARP)
    matmul_k2_kernel(typename Tile::Params p, const __half* xh, float* out, int rows, int cols,
                     int outs) {
    using namespace nvcuda;
    constexpr int BM = 16 * MT;
    constexpr int A_HALVES = BM * K2_LD;
    constexpr int WARP_HALVES = A_HALVES + BN * K2_LD;
    constexpr int TILE_BYTES = K2_WARPS * WARP_HALVES * 2;
    constexpr int RED_BYTES = BM * BN * 4;
    __shared__ __align__(32) unsigned char smem[TILE_BYTES > RED_BYTES ? TILE_BYTES : RED_BYTES];
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    __half* xs = reinterpret_cast<__half*>(smem) + warp * WARP_HALVES;
    __half* ws = xs + A_HALVES;
    int r0 = blockIdx.y * BM;
    int o0 = blockIdx.x * BN;
    TileState<Tile, BN> tile(p);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MT][BN / 16];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < BN / 16; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    // This chunk's activations: BM rows of K2_BK halves, MT·2 16-byte loads a lane.
    int4 a[MT * 2];
    auto fetch_a = [&](int k0) {
#pragma unroll
        for (int j = 0; j < MT * 2; ++j) {
            int i = lane + WARP * j;
            int r = r0 + i / 4;
            a[j] = r < rows ? *reinterpret_cast<const int4*>(xh + static_cast<size_t>(r) * cols + k0 + 8 * (i % 4))
                            : make_int4(0, 0, 0, 0);
        }
    };
    int chunks = cols / K2_BK;
    if (warp < chunks) {
        fetch_a(warp * K2_BK);
        tile.fetch(o0, warp * K2_BK, lane);
    }
    for (int c = warp; c < chunks; c += K2_WARPS) {
#pragma unroll
        for (int j = 0; j < MT * 2; ++j) {
            int i = lane + WARP * j;
            *reinterpret_cast<int4*>(xs + (i / 4) * K2_LD + 8 * (i % 4)) = a[j];
        }
        tile.store(ws, lane);
        __syncwarp();
        int next = c + K2_WARPS;
        if (next < chunks) {
            fetch_a(next * K2_BK);
            tile.fetch(o0, next * K2_BK, lane);
        }
#pragma unroll
        for (int kk = 0; kk < K2_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[MT];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[BN / 16];
#pragma unroll
            for (int i = 0; i < MT; ++i) wmma::load_matrix_sync(fa[i], xs + 16 * i * K2_LD + kk, K2_LD);
#pragma unroll
            for (int j = 0; j < BN / 16; ++j) wmma::load_matrix_sync(fb[j], ws + 16 * j * K2_LD + kk, K2_LD);
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < BN / 16; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncwarp();
    }
    // The warps' tiles added, one warp after another, in shared memory.
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    for (int w = 0; w < K2_WARPS; ++w) {
        if (warp == w) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < BN / 16; ++j) {
                    float* at = red + 16 * i * BN + 16 * j;
                    if (w > 0) {
                        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sum;
                        wmma::load_matrix_sync(sum, at, BN, wmma::mem_row_major);
#pragma unroll
                        for (int e = 0; e < sum.num_elements; ++e) acc[i][j].x[e] += sum.x[e];
                    }
                    wmma::store_matrix_sync(at, acc[i][j], BN, wmma::mem_row_major);
                }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < BM * BN; i += blockDim.x) {
        int r = i / BN;
        int n = i % BN;
        if (r0 + r < rows && o0 + n < outs) out[static_cast<size_t>(r0 + r) * outs + o0 + n] = red[i];
    }
}

// Activations to f16 once, then the kernel with the tile that fits `rows`.
template <class Tile>
static int launch_k2(typename Tile::Params p, const Inputs& x, float* out, int rows, int cols, int outs) {
    const __half* xh = nullptr;
    const int e = half_activations(x, rows, cols, &xh);
    if (e != 0) return e;
    if (rows <= 16) {
        matmul_k2_kernel<Tile, 1, 64><<<dim3((outs + 63) / 64), K2_WARPS * WARP, 0, g_stream>>>(
            p, xh, out, rows, cols, outs);
    } else if (rows <= 32) {
        matmul_k2_kernel<Tile, 2, 64><<<dim3((outs + 63) / 64), K2_WARPS * WARP, 0, g_stream>>>(
            p, xh, out, rows, cols, outs);
    } else {
        matmul_k2_kernel<Tile, 4, 32><<<dim3((outs + 31) / 32, (rows + 63) / 64), K2_WARPS * WARP, 0,
                                        g_stream>>>(p, xh, out, rows, cols, outs);
    }
    return launch_status();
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

// Whole output rows of `cols` weights as plain halves, at most Q_CHUNK of
// them (at least one row): how many, and the scratch they go to.
int plain_weights(int cols, int outs, size_t* chunk_outs, __half** out) {
    *chunk_outs = min(max(Q_CHUNK / cols, static_cast<size_t>(1)), static_cast<size_t>(outs));
    // Whole tiles of the packed weights, which are 64 outputs.
    if (*chunk_outs < static_cast<size_t>(outs) && *chunk_outs >= 64) *chunk_outs -= *chunk_outs % 64;
    const size_t chunk = *chunk_outs * cols;
    if (chunk > q_scratch_len) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        cudaError_t e = cudaStreamIsCapturing(g_stream, &capturing);
        if (e != cudaSuccess) return e;
        if (capturing != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
        __half* grown = nullptr;
        e = cudaMalloc(&grown, chunk * sizeof(__half));
        if (e != cudaSuccess) return e;
        q_scratch = grown;  // the old one is kept: graphs may replay into it
        q_scratch_len = chunk;
    }
    *out = q_scratch;
    return 0;
}

int gemm_halves(const __half* w, const __half* x, const Outputs& out, size_t o0, int rows, int cols, int outs,
                int stride) {
    if (blas == nullptr) return ATL_CUBLAS_ERROR + CUBLAS_STATUS_NOT_INITIALIZED;
    const float alpha = 1.0f, beta = 0.0f;
    void* to = static_cast<char*>(out.at) + o0 * (out.half ? sizeof(__half) : sizeof(float));
    const cublasStatus_t s =
        cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outs, rows, cols, &alpha, w, CUDA_R_16F, cols, x, CUDA_R_16F,
                     cols, &beta, to, out.half ? CUDA_R_16F : CUDA_R_32F, stride, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT);
    return s == CUBLAS_STATUS_SUCCESS ? launch_status() : ATL_CUBLAS_ERROR + s;
}

template <int C>
static int matmul_q(const QMat& m, const Inputs& in, float* out, int rows, int cols, int outs) {
    if (in.half && rows <= Q_ROWS) return cudaErrorInvalidValue;
    const float* x = in.floats();
    constexpr int V = QVals<C>::N;
    // Whole 16-byte loads, each inside one block.
    bool fast = cols % V == 0 && m.group % V == 0;
    // Not uint4: a lane's 16 bytes are 32 values, so a warp's reads of x spread
    // over 32 cache lines, and one row took 1.8 times int8's time on a T4.
    if (!Q_NIBBLES<C> && fast && on16(x) && on16(m.codes)) {
        if (rows == 1) return launch_vq<C, 1>(m, x, out, rows, cols, outs);
        if (rows == 2) return launch_vq<C, 2>(m, x, out, rows, cols, outs);
        if (rows <= Q_ROWS) return launch_vq<C, Q_ROWS>(m, x, out, rows, cols, outs);
    }
    if (rows == 1) return launch_q<C, 1>(m, x, out, rows, cols, outs, fast);
    if (rows == 2) return launch_q<C, 2>(m, x, out, rows, cols, outs, fast);
    if (rows <= Q_ROWS) return launch_q<C, Q_ROWS>(m, x, out, rows, cols, outs, fast);
    if (rows <= Q_MMA_ROWS && fast && cols % K2_BK == 0)
        return launch_k2<ScaledTile<C>>({m, cols, outs}, in, out, rows, cols, outs);
    const __half* xh = nullptr;
    int e = half_activations(in, rows, cols, &xh);
    if (e != 0) return e;
    size_t chunk_outs = 0;
    __half* plain = nullptr;
    e = plain_weights(cols, outs, &chunk_outs, &plain);
    if (e != 0) return e;
    for (size_t o0 = 0; o0 < static_cast<size_t>(outs); o0 += chunk_outs) {
        size_t mo = outs - o0 < chunk_outs ? outs - o0 : chunk_outs;
        size_t vals = mo * cols;
        dequant_q_kernel<C><<<blocks_for(static_cast<int>(vals < (1u << 30) ? vals : (1u << 30))),
                              BLOCK, 0, g_stream>>>(m, o0, cols, vals, plain);
        e = launch_status();
        if (e != 0) return e;
        // As atl_matmul_w16's GEMM, for outputs [o0, o0 + mo): column-major
        // out (outs × rows) from row o0, leading dimension outs.
        e = gemm_halves(plain, xh, {out, false}, o0, rows, cols, static_cast<int>(mo), outs);
        if (e != 0) return e;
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
// VALUES a block, BYTES as GGUF stores it, STRIDE as the GPU does (Q6_K's
// 210 padded to 224 at upload, buffer.rs, so its blocks start on 16 bytes;
// Q8_0 and Q4_0 are uploaded as int8 and uint4 and never come here).
template <> struct GgmlBlock<2> { static constexpr int VALUES = 32, BYTES = 18, STRIDE = 18; };
template <> struct GgmlBlock<3> { static constexpr int VALUES = 32, BYTES = 20, STRIDE = 20; };
template <> struct GgmlBlock<6> { static constexpr int VALUES = 32, BYTES = 22, STRIDE = 22; };
template <> struct GgmlBlock<7> { static constexpr int VALUES = 32, BYTES = 24, STRIDE = 24; };
template <> struct GgmlBlock<8> { static constexpr int VALUES = 32, BYTES = 34, STRIDE = 34; };
template <> struct GgmlBlock<10> { static constexpr int VALUES = 256, BYTES = 84, STRIDE = 84; };
template <> struct GgmlBlock<11> { static constexpr int VALUES = 256, BYTES = 110, STRIDE = 110; };
template <> struct GgmlBlock<12> { static constexpr int VALUES = 256, BYTES = 144, STRIDE = 144; };
template <> struct GgmlBlock<13> { static constexpr int VALUES = 256, BYTES = 176, STRIDE = 176; };
template <> struct GgmlBlock<14> { static constexpr int VALUES = 256, BYTES = 210, STRIDE = 224; };

// Byte k of an 8-byte load.
__device__ __forceinline__ int g_byte(uint2 w, int k) {
    return static_cast<int>(((k < 4 ? w.x : w.y) >> (8 * (k & 3))) & 0xFF);
}

// Byte k of a 16-byte load.
__device__ __forceinline__ int g_byte16(int4 w, int k) {
    unsigned int word = static_cast<unsigned int>(k < 4 ? w.x : k < 8 ? w.y : k < 12 ? w.z : w.w);
    return static_cast<int>((word >> (8 * (k & 3))) & 0xFF);
}

// The f16 at bytes k, k + 1 of a 16-byte load (k even).
__device__ __forceinline__ float g_half16(int4 w, int k) {
    unsigned int word = static_cast<unsigned int>(k < 4 ? w.x : k < 8 ? w.y : k < 12 ? w.z : w.w);
    return __half2float(__ushort_as_half(static_cast<unsigned short>(word >> (8 * (k & 3)))));
}

__device__ __forceinline__ float g_half(const unsigned char* b, int at) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(b[at] | (b[at + 1] << 8))));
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
    } else if (T == 12 || T == 13) {  // Q4_K, Q5_K: blocks on 16 bytes, 2 or 3 loads for 8 values
        int j = e0 / 64, hi = (e0 % 64) / 32, l0 = e0 % 32;
        int4 head = *reinterpret_cast<const int4*>(b);  // d, dmin, then 12 bytes of scales
        int is = 2 * j + hi, sc, mn;
        if (is < 4) {
            sc = g_byte16(head, 4 + is) & 63;
            mn = g_byte16(head, 8 + is) & 63;
        } else {
            sc = (g_byte16(head, 8 + is) & 0xF) | ((g_byte16(head, is) >> 6) << 4);
            mn = (g_byte16(head, 8 + is) >> 4) | ((g_byte16(head, 4 + is) >> 6) << 4);
        }
        float d1 = g_half16(head, 0) * static_cast<float>(sc);
        float m1 = g_half16(head, 2) * static_cast<float>(mn);
        uint2 q = *reinterpret_cast<const uint2*>(b + (T == 13 ? 48 : 16) + 32 * j + l0);
        uint2 qh = make_uint2(0, 0);
        if (T == 13) qh = *reinterpret_cast<const uint2*>(b + 16 + l0);
        int bit = 1 << is;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int x = (g_byte(q, k) >> (4 * hi)) & 15;
            if (T == 13 && (g_byte(qh, k) & bit)) x += 16;
            v[k] = d1 * static_cast<float>(x) - m1;
        }
    } else if (T == 14) {  // Q6_K, at its 224-byte stride: two 8-byte loads for 8 values
        int n = e0 / 128, r = e0 % 128, quarter = r / 32, l0 = r % 32;
        float d = g_half(b, 208);
        float scale = d * static_cast<float>(static_cast<signed char>(b[192 + 8 * n + l0 / 16 + 2 * quarter]));
        uint2 ql = *reinterpret_cast<const uint2*>(b + 64 * n + 32 * (quarter & 1) + l0);
        uint2 qh = *reinterpret_cast<const uint2*>(b + 128 + 32 * n + l0);
        int shift = 4 * (quarter >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int x = ((g_byte(ql, k) >> shift) & 15) | (((g_byte(qh, k) >> (2 * quarter)) & 3) << 4);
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
    g_decode8<T>(codes + block * GgmlBlock<T>::STRIDE, static_cast<int>(i % GgmlBlock<T>::VALUES), v);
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

// Decoding a few sequences with Q4_K, Q5_K or Q6_K weights (most of a
// Q4_K_M or Q5_K_M file): a warp per output, each lane a "unit" of a block
// at a time, read in whole 16-byte loads, two units in flight, x through
// the cache, no shared memory or barriers. A Q4_K or Q5_K unit is 16 bytes
// of codes, 32 values in two sub-blocks (8 units a block); a Q6_K unit is
// 16 of each 32 low and high codes, 64 values in four sub-blocks (4 units
// a block). The scale and min multiply each sub-block's sums once:
// d sc Σ q x − dmin m Σ x, not d sc q − dmin m for every value.
template <int T>
struct GUnits;
template <> struct GUnits<12> { static constexpr int N = 8; };
template <> struct GUnits<13> { static constexpr int N = 8; };
template <> struct GUnits<14> { static constexpr int N = 4; };

struct GFetch {
    int4 a, b, c, d;
    float dd;
};

template <int T>
__device__ __forceinline__ GFetch g_fetch(const unsigned char* blk, int k) {
    const int4* p = reinterpret_cast<const int4*>(blk);
    GFetch f;
    if (T == 12) {  // head (d, dmin, scales) at 0; qs at 16 + 32 j + 16 h
        f.a = __ldg(p);
        f.b = __ldg(p + 1 + k);
    } else if (T == 13) {  // head at 0; qh at 16 + 16 h; qs at 48 + 32 j + 16 h
        f.a = __ldg(p);
        f.b = __ldg(p + 3 + k);
        f.c = __ldg(p + 1 + k % 2);
    } else {  // Q6_K at 224 bytes: ql at 64 n + 16 h and + 32; qh at 128 + 32 n + 16 h; scales at 192; d at 208
        int n = k / 2, h = k % 2;
        f.a = __ldg(p + 4 * n + h);
        f.b = __ldg(p + 4 * n + 2 + h);
        f.c = __ldg(p + 8 + 2 * n + h);
        f.d = __ldg(p + 12);
        f.dd = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(blk + 208))));
    }
    return f;
}

// Sub-block `is`'s 6-bit scale and min of a Q4_K or Q5_K head.
__device__ __forceinline__ void g_scale_min(int4 head, int is, float* sc, float* mn) {
    int s, m;
    if (is < 4) {
        s = g_byte16(head, 4 + is) & 63;
        m = g_byte16(head, 8 + is) & 63;
    } else {
        s = (g_byte16(head, 8 + is) & 0xF) | ((g_byte16(head, is) >> 6) << 4);
        m = (g_byte16(head, 8 + is) >> 4) | ((g_byte16(head, 4 + is) >> 6) << 4);
    }
    *sc = static_cast<float>(s);
    *mn = static_cast<float>(m);
}

// A small integer as a float: 2^23 + n's mantissa.
__device__ __forceinline__ float g_int(unsigned int n) {
    return __uint_as_float(0x4B000000u | n) - 8388608.0f;
}

template <int T, int R>
__device__ __forceinline__ void g_unit(const GFetch& f, int k, const float* x, int rows, int cols,
                                       float* acc) {
    if (T == 12 || T == 13) {
        int j = k / 2, h = k % 2;
        float sa, ma, sb, mb;
        g_scale_min(f.a, 2 * j, &sa, &ma);
        g_scale_min(f.a, 2 * j + 1, &sb, &mb);
        float d = g_half16(f.a, 0), dmin = g_half16(f.a, 2);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* xa = reinterpret_cast<const float4*>(
                x + static_cast<size_t>(r < rows ? r : 0) * cols + 64 * j + 16 * h);
            const float4* xb = xa + 8;  // 32 values on
            float qa = 0.0f, xs_a = 0.0f, qb = 0.0f, xs_b = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                unsigned int q = q_word(f.b, w);
                unsigned int hb = T == 13 ? q_word(f.c, w) : 0u;
                float4 a = __ldg(xa + w);
                float4 b = __ldg(xb + w);
                float av[4] = {a.x, a.y, a.z, a.w};
                float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    unsigned int lo = (q >> (8 * i)) & 15u;
                    unsigned int hi = (q >> (8 * i + 4)) & 15u;
                    if (T == 13) {
                        lo |= ((hb >> (8 * i + 2 * j)) & 1u) << 4;
                        hi |= ((hb >> (8 * i + 2 * j + 1)) & 1u) << 4;
                    }
                    qa += g_int(lo) * av[i];
                    qb += g_int(hi) * bv[i];
                    xs_a += av[i];
                    xs_b += bv[i];
                }
            }
            acc[r] += d * (sa * qa + sb * qb) - dmin * (ma * xs_a + mb * xs_b);
        }
    } else {  // Q6_K
        int n = k / 2, h = k % 2;
        float s1 = static_cast<float>(static_cast<signed char>(g_byte16(f.d, 8 * n + h)));
        float s2 = static_cast<float>(static_cast<signed char>(g_byte16(f.d, 8 * n + h + 2)));
        float s3 = static_cast<float>(static_cast<signed char>(g_byte16(f.d, 8 * n + h + 4)));
        float s4 = static_cast<float>(static_cast<signed char>(g_byte16(f.d, 8 * n + h + 6)));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* x1 = reinterpret_cast<const float4*>(
                x + static_cast<size_t>(r < rows ? r : 0) * cols + 128 * n + 16 * h);
            float q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f;
            float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                unsigned int la = q_word(f.a, w), lb = q_word(f.b, w), hb = q_word(f.c, w);
                float4 a1 = __ldg(x1 + w), a2 = __ldg(x1 + 8 + w), a3 = __ldg(x1 + 16 + w),
                       a4 = __ldg(x1 + 24 + w);
                float v1[4] = {a1.x, a1.y, a1.z, a1.w};
                float v2[4] = {a2.x, a2.y, a2.z, a2.w};
                float v3[4] = {a3.x, a3.y, a3.z, a3.w};
                float v4[4] = {a4.x, a4.y, a4.z, a4.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    unsigned int hh = hb >> (8 * i);
                    q1 += g_int(((la >> (8 * i)) & 15u) | ((hh & 3u) << 4)) * v1[i];
                    q2 += g_int(((lb >> (8 * i)) & 15u) | (((hh >> 2) & 3u) << 4)) * v2[i];
                    q3 += g_int(((la >> (8 * i + 4)) & 15u) | (((hh >> 4) & 3u) << 4)) * v3[i];
                    q4 += g_int(((lb >> (8 * i + 4)) & 15u) | (((hh >> 6) & 3u) << 4)) * v4[i];
                    t1 += v1[i];
                    t2 += v2[i];
                    t3 += v3[i];
                    t4 += v4[i];
                }
            }
            acc[r] += f.dd * (s1 * (q1 - 32.0f * t1) + s2 * (q2 - 32.0f * t2) +
                              s3 * (q3 - 32.0f * t3) + s4 * (q4 - 32.0f * t4));
        }
    }
}

template <int T, int R>
__global__ void __launch_bounds__(BLOCK)
    matvec_g_kernel(const unsigned char* __restrict__ codes, const float* __restrict__ x, float* out,
                    int rows, int cols, int outs) {
    constexpr int U = GUnits<T>::N;
    // A Q6_K unit is already five loads (80 bytes); Q4_K and Q5_K two or three.
    constexpr int AHEAD = T == 14 ? 1 : 2;
    int lane = threadIdx.x % WARP;
    int o = blockIdx.x * OUTS_PER_BLOCK + threadIdx.x / WARP;
    if (o >= outs) return;  // the whole warp leaves together
    int blocks = cols / GgmlBlock<T>::VALUES;
    const unsigned char* row = codes + static_cast<size_t>(o) * blocks * GgmlBlock<T>::STRIDE;
    int units = blocks * U;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int u0 = lane; u0 < units; u0 += AHEAD * WARP) {
        GFetch f[AHEAD];
#pragma unroll
        for (int a = 0; a < AHEAD; ++a) {
            int u = u0 + a * WARP;
            if (u < units) f[a] = g_fetch<T>(row + static_cast<size_t>(u / U) * GgmlBlock<T>::STRIDE, u % U);
        }
#pragma unroll
        for (int a = 0; a < AHEAD; ++a) {
            int u = u0 + a * WARP;
            if (u >= units) break;
            g_unit<T, R>(f[a], u % U, x + (u / U) * GgmlBlock<T>::VALUES, rows, cols, acc);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = warp_sum(acc[r]);
        if (lane == 0 && r < rows) out[static_cast<size_t>(r) * outs + o] = sum;
    }
}

template <int T, int R>
static int launch_vg(const unsigned char* codes, const float* x, float* out, int rows, int cols, int outs) {
    int blocks = (outs + OUTS_PER_BLOCK - 1) / OUTS_PER_BLOCK;
    matvec_g_kernel<T, R><<<blocks, BLOCK, 0, g_stream>>>(codes, x, out, rows, cols, outs);
    return launch_status();
}

// GGUF blocks: each lane decodes 8 values at a time straight into shared
// memory (a chunk of K2_BK values never crosses a block).
template <int T>
struct BlockTile {
    struct Params {
        const unsigned char* codes;
        int cols;
        int outs;
    };
};

template <int T, int BN>
struct TileState<BlockTile<T>, BN> {
    const typename BlockTile<T>::Params& p;
    int o0 = 0;
    int k0 = 0;
    __device__ explicit TileState(const typename BlockTile<T>::Params& params) : p(params) {}
    __device__ void fetch(int o, int k, int) {
        o0 = o;
        k0 = k;
    }
    __device__ void store(__half* ws, int lane) const {
#pragma unroll
        for (int j = 0; j < BN * (K2_BK / 8) / WARP; ++j) {
            int i = lane + WARP * j;
            int n = i / (K2_BK / 8);
            int c = 8 * (i % (K2_BK / 8));
            size_t o = static_cast<size_t>(o0) + n;
            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (o < static_cast<size_t>(p.outs)) g_values8<T>(p.codes, o, k0 + c, p.cols, v);
            __half* dst = ws + n * K2_LD + c;
#pragma unroll
            for (int k = 0; k < 8; k += 2)
                *reinterpret_cast<__half2*>(dst + k) = __floats2half2_rn(v[k], v[k + 1]);
        }
    }
};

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
static int matmul_g(const unsigned char* codes, const Inputs& in, float* out, int rows, int cols, int outs) {
    if (in.half && rows <= Q_ROWS) return cudaErrorInvalidValue;
    const float* x = in.floats();
    if (cols % 8 != 0) return cudaErrorInvalidValue;  // GGUF rows are whole blocks
    // Q4_K, Q5_K, Q6_K: the unit kernel (VT only names a kernel that exists).
    constexpr bool UNITS = T == 12 || T == 13 || T == 14;
    constexpr int VT = UNITS ? T : 12;
    if (UNITS && cols % 256 == 0 && on16(x) && on16(codes)) {
        if (rows == 1) return launch_vg<VT, 1>(codes, x, out, rows, cols, outs);
        if (rows == 2) return launch_vg<VT, 2>(codes, x, out, rows, cols, outs);
        if (rows <= Q_ROWS) return launch_vg<VT, Q_ROWS>(codes, x, out, rows, cols, outs);
    }
    if (rows == 1) return launch_g<T, 1>(codes, x, out, rows, cols, outs);
    if (rows == 2) return launch_g<T, 2>(codes, x, out, rows, cols, outs);
    if (rows <= Q_ROWS) return launch_g<T, Q_ROWS>(codes, x, out, rows, cols, outs);
    if (rows <= Q_MMA_ROWS && cols % K2_BK == 0)
        return launch_k2<BlockTile<T>>({codes, cols, outs}, in, out, rows, cols, outs);
    const __half* xh = nullptr;
    int e = half_activations(in, rows, cols, &xh);
    if (e != 0) return e;
    size_t chunk_outs = 0;
    __half* plain = nullptr;
    e = plain_weights(cols, outs, &chunk_outs, &plain);
    if (e != 0) return e;
    for (size_t o0 = 0; o0 < static_cast<size_t>(outs); o0 += chunk_outs) {
        size_t mo = outs - o0 < chunk_outs ? outs - o0 : chunk_outs;
        size_t vals = mo * cols;
        size_t threads = vals / 8;
        dequant_g_kernel<T><<<blocks_for(static_cast<int>(threads < (1u << 30) ? threads : (1u << 30))),
                              BLOCK, 0, g_stream>>>(codes, o0, cols, vals, plain);
        e = launch_status();
        if (e != 0) return e;
        e = gemm_halves(plain, xh, {out, false}, o0, rows, cols, static_cast<int>(mo), outs);
        if (e != 0) return e;
    }
    return launch_status();
}

// The whole matrix as f16, for experts whose format has no kernel of theirs.
template <int C>
static int dequant_q(const QMat& m, int cols, int outs, __half* out) {
    const size_t n = static_cast<size_t>(outs) * cols;
    dequant_q_kernel<C><<<blocks_for(static_cast<int>(n < (1u << 30) ? n : (1u << 30))), BLOCK, 0, g_stream>>>(
        m, 0, cols, n, out);
    return launch_status();
}

template <int T>
static int dequant_g(const QMat& m, int cols, int outs, __half* out) {
    if (cols % 8 != 0) return cudaErrorInvalidValue;
    const size_t n = static_cast<size_t>(outs) * cols;
    dequant_g_kernel<T><<<blocks_for(static_cast<int>(n / 8 < (1u << 30) ? n / 8 : (1u << 30))), BLOCK, 0, g_stream>>>(
        m.codes, 0, cols, n, out);
    return launch_status();
}

int atl_dequantize(int code, const void* codes, const void* scales, const void* zeros, int group, int block_rows,
                   int cols, int outs, void* out) {
    if (cols == 0 || outs == 0) return 0;
    if (code < 100 && (group <= 0 || block_rows <= 0)) return cudaErrorInvalidValue;
    const QMat m{static_cast<const unsigned char*>(codes), scales, static_cast<const unsigned char*>(zeros), group,
                 block_rows, group > 0 ? (cols + group - 1) / group : 0};
    __half* to = static_cast<__half*>(out);
    switch (code) {
        case Q_I8: return dequant_q<Q_I8>(m, cols, outs, to);
        case Q_U4: return dequant_q<Q_U4>(m, cols, outs, to);
        case Q_U8: return dequant_q<Q_U8>(m, cols, outs, to);
        case Q_F8: return dequant_q<Q_F8>(m, cols, outs, to);
        case Q_F4: return dequant_q<Q_F4>(m, cols, outs, to);
        case 102: return dequant_g<2>(m, cols, outs, to);
        case 103: return dequant_g<3>(m, cols, outs, to);
        case 106: return dequant_g<6>(m, cols, outs, to);
        case 107: return dequant_g<7>(m, cols, outs, to);
        case 108: return dequant_g<8>(m, cols, outs, to);
        case 110: return dequant_g<10>(m, cols, outs, to);
        case 111: return dequant_g<11>(m, cols, outs, to);
        case 112: return dequant_g<12>(m, cols, outs, to);
        case 113: return dequant_g<13>(m, cols, outs, to);
        case 114: return dequant_g<14>(m, cols, outs, to);
        default: return cudaErrorNotSupported;
    }
}

int atl_matmul_q(int code, const void* codes, const void* scales, const void* zeros, int group,
                 int block_rows, const void* x, int x_half, float* out, int rows, int cols, int outs) {
    if (rows == 0 || outs == 0) return 0;
    if (code < 100 && (group <= 0 || block_rows <= 0)) return cudaErrorInvalidValue;
    const Inputs in{x, x_half != 0};
    QMat m{static_cast<const unsigned char*>(codes), scales,
           static_cast<const unsigned char*>(zeros), group, block_rows, (cols + group - 1) / group};
    switch (code) {
        case Q_I8:
            return matmul_q<Q_I8>(m, in, out, rows, cols, outs);
        case Q_U4:
            return matmul_q<Q_U4>(m, in, out, rows, cols, outs);
        case Q_U8:
            return matmul_q<Q_U8>(m, in, out, rows, cols, outs);
        case Q_F8:
            return matmul_q<Q_F8>(m, in, out, rows, cols, outs);
        case Q_F4:
            return matmul_q<Q_F4>(m, in, out, rows, cols, outs);
        // GGUF blocks: 100 + the ggml type.
        case 102: return matmul_g<2>(m.codes, in, out, rows, cols, outs);
        case 103: return matmul_g<3>(m.codes, in, out, rows, cols, outs);
        case 106: return matmul_g<6>(m.codes, in, out, rows, cols, outs);
        case 107: return matmul_g<7>(m.codes, in, out, rows, cols, outs);
        case 108: return matmul_g<8>(m.codes, in, out, rows, cols, outs);
        case 110: return matmul_g<10>(m.codes, in, out, rows, cols, outs);
        case 111: return matmul_g<11>(m.codes, in, out, rows, cols, outs);
        case 112: return matmul_g<12>(m.codes, in, out, rows, cols, outs);
        case 113: return matmul_g<13>(m.codes, in, out, rows, cols, outs);
        case 114: return matmul_g<14>(m.codes, in, out, rows, cols, outs);
        default:
            return cudaErrorNotSupported;
    }
}
