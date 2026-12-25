// `out[r] = w · x[r]` for quantized weights packed for the tensor cores
// (src/packed.rs has the layout): every number of rows, one kernel.
//
// A lane's 16-byte load of codes is, bit for bit, its share of the weight
// operand of `mma.m16n8k16` for 8 output tiles, so codes become f16 weights
// in registers, two at a time with a shift, a LOP3 and two f16 operations,
// and never pass through shared memory. One sequence decoding is then bound
// by reading the weights, and many by the tensor cores. (After Marlin,
// Frantar et al. 2024: github.com/IST-DASLab/marlin.)
//
// Activations are rounded to f16 once; sums are f32. A block's warps are
// NW × KW: NW neighbouring tiles of 64 outputs, sharing the activations they
// read, times KW shares of the inputs, added up at the end.
//
// Fragments (PTX ISA, "Matrix fragments for mma.m16n8k16 with floating point
// type"), lane l: weights as in packed.rs; activations rows l / 4 and + 8,
// inputs 2 (l % 4) and + 8, as `ldmatrix.m8n8.x4` loads them; sums rows
// l / 4 and + 8, outputs 2 (l % 4) and + 1.

#include "common.cuh"

namespace {

enum { P_U4 = 0, P_U8 = 1, P_I8 = 2, P_F8 = 3, P_U4MIN = 4, P_I8HALVES = 5 };

constexpr int P_OUTS = 64;   // outputs a tile
constexpr int P_CHUNK = 32;  // inputs a chunk: two halves of 16
constexpr int P_LD = 40;     // halves between rows in shared memory: banks spread

struct PMat {
    const int4* codes;
    const int4* scales;
    const int4* bias;  // null for int8 and fp8; Q6_K's scales of second halves
    int group;         // inputs a scale covers
    int groups;        // of them a row
    int tiles;
};

template <int C>
struct PCode {
    static constexpr int LOADS = C == P_U4 || C == P_U4MIN ? 1 : 2;  // a half chunk, a lane
    static constexpr bool BIAS = C == P_U4 || C == P_U8 || C == P_U4MIN || C == P_I8HALVES;
};

__device__ __forceinline__ void p_mma(const unsigned int (&a)[4], __half2 b0, __half2 b1, float (&c)[4]) {
    const unsigned int w0 = *reinterpret_cast<const unsigned int*>(&b0);
    const unsigned int w1 = *reinterpret_cast<const unsigned int*>(&b1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Turing has the instruction for 8 inputs: the same registers, by half.
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(w0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(w1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(w0), "r"(w1));
#endif
}

// Rows 0..16 × inputs 0..16 at `p`, each lane naming one row of one half.
__device__ __forceinline__ void p_load_a(unsigned int (&a)[4], const __half* p) {
    const unsigned int at = static_cast<unsigned int>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(at));
}

__device__ __forceinline__ __half2 as_half2(unsigned int w) { return *reinterpret_cast<__half2*>(&w); }

__device__ __forceinline__ unsigned int p_word(const int4& v, int k) {
    return static_cast<unsigned int>(k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w);
}

// Half k (0..8) of a 16-byte load, twice.
__device__ __forceinline__ __half2 p_both(const int4& v, int k) {
    const unsigned int w = p_word(v, k / 2);
    const unsigned int h = k % 2 == 0 ? w & 0xFFFFu : w >> 16;
    return as_half2(h | (h << 16));
}

// Register r of output tile `sub`: two weights. An integer n < 1024 is
// 1024 + n in an f16's mantissa; subtracting 1024 + zero is exact, so a
// weight is rounded once, by its scale.
template <int C>
__device__ __forceinline__ __half2 p_weights(const int4* raw, int sub, int r, __half2 scale, __half2 bias) {
    if (C == P_U4 || C == P_U4MIN) {
        const unsigned int w = p_word(raw[0], sub / 2) >> (4 * (2 * (sub % 2) + r));
        const __half2 n = as_half2((w & 0x000F000Fu) | 0x64006400u);
        if (C == P_U4) return __hmul2(__hsub2(n, bias), scale);
        return __hfma2(__hsub2(n, as_half2(0x64006400u)), scale, bias);
    }
    const unsigned int w = p_word(raw[sub / 4], sub % 4) >> (8 * r);
    if (C == P_F8) {
        // Sign, exponent and mantissa moved into an f16's: the value over 2^8.
        return __hmul2(as_half2(((w & 0x00800080u) << 8) | ((w & 0x007F007Fu) << 7)), scale);
    }
    const __half2 n = as_half2((w & 0x00FF00FFu) | 0x64006400u);
    // 0x6480 is 1024 + 128.
    return __hmul2(__hsub2(n, C == P_U8 ? bias : as_half2(0x64806480u)), scale);
}

// One chunk's codes, scales and biases, in flight or held by a lane.
template <int C>
struct PChunk {
    int4 raw[2 * PCode<C>::LOADS];
    int4 scale;
    int4 bias;
    __device__ __forceinline__ void fetch(const PMat& m, int chunks, int tile, int chunk, int lane) {
        const int4* w = m.codes + (static_cast<size_t>(tile) * chunks + chunk) * (2 * PCode<C>::LOADS * WARP) + lane;
#pragma unroll
        for (int j = 0; j < 2 * PCode<C>::LOADS; ++j) raw[j] = w[j * WARP];
        const size_t g = (static_cast<size_t>(tile) * m.groups + chunk * P_CHUNK / m.group) * 8 + lane / 4;
        scale = m.scales[g];
        if (PCode<C>::BIAS) bias = m.bias[g];
    }
};

template <int C, int MT, int NW, int KW>
__global__ void __launch_bounds__(NW * KW * WARP)
    matmul_p_kernel(PMat m, const __half* __restrict__ x, float* __restrict__ out, int rows, int cols, int outs) {
    constexpr int BM = 16 * MT;
    constexpr int A_HALVES = BM * P_LD;         // a team's activations for a chunk
    constexpr int A_LOADS = 2 * MT / NW;        // 16-byte loads of them a lane
    constexpr int SUMS = KW > 1 ? NW * WARP * (P_OUTS / 8) : 0;  // float4: a team's sums for 16 rows
    static_assert(A_LOADS > 0, "more tiles than activations to load");
    __shared__ __align__(16) unsigned char smem[KW * A_HALVES * 2 > SUMS * 16 ? KW * A_HALVES * 2 : SUMS * 16];

    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int team = warp / NW;  // its share of the inputs
    const int member = threadIdx.x % (NW * WARP);
    const int r0 = blockIdx.y * BM;
    const int own = blockIdx.x * NW + warp % NW;
    const int tile = own < m.tiles ? own : 0;  // past the last: works on tile 0, writes nothing
    __half* xs = reinterpret_cast<__half*>(smem) + team * A_HALVES;
    // A warp alone in its team waits for itself only.
    auto team_sync = [] {
        if (NW == 1)
            __syncwarp();
        else
            __syncthreads();
    };

    float acc[MT][P_OUTS / 8][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < P_OUTS / 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int chunks = cols / P_CHUNK;
    const int steps = (chunks + KW - 1) / KW;  // the same for every team: barriers match
    int4 a_next[A_LOADS];
    PChunk<C> next;
    auto fetch = [&](int step) {
        const int chunk = step * KW + team;
        const bool real = chunk < chunks;
#pragma unroll
        for (int j = 0; j < A_LOADS; ++j) {
            const int i = member + NW * WARP * j;
            const int r = r0 + i / 4;
            a_next[j] = real && r < rows
                            ? *reinterpret_cast<const int4*>(x + static_cast<size_t>(r) * cols + chunk * P_CHUNK + 8 * (i % 4))
                            : make_int4(0, 0, 0, 0);
        }
        next.fetch(m, chunks, tile, real ? chunk : 0, lane);
    };
    fetch(0);
    for (int step = 0; step < steps; ++step) {
#pragma unroll
        for (int j = 0; j < A_LOADS; ++j) {
            const int i = member + NW * WARP * j;
            *reinterpret_cast<int4*>(xs + (i / 4) * P_LD + 8 * (i % 4)) = a_next[j];
        }
        const PChunk<C> now = next;
        team_sync();
        if (step + 1 < steps) fetch(step + 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __half2 w[P_OUTS / 8][2];
#pragma unroll
            for (int j = 0; j < P_OUTS / 8; ++j) {
                const __half2 scale = p_both(C == P_I8HALVES && h == 1 ? now.bias : now.scale, j);
                const __half2 bias = PCode<C>::BIAS ? p_both(now.bias, j) : scale;
#pragma unroll
                for (int r = 0; r < 2; ++r) w[j][r] = p_weights<C>(now.raw + h * PCode<C>::LOADS, j, r, scale, bias);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                unsigned int a[4];
                // ldmatrix.x4 takes row addresses from 8 lanes a matrix: rows
                // 0-7 then 8-15 of the first 8 inputs, then of the next 8.
                p_load_a(a, xs + (16 * i + lane % 16) * P_LD + 16 * h + 8 * (lane / 16));
#pragma unroll
                for (int j = 0; j < P_OUTS / 8; ++j) p_mma(a, w[j][0], w[j][1], acc[i][j]);
            }
        }
        team_sync();
    }

    // The teams' sums, 16 rows at a time, one team after another.
    if (KW > 1) {
        float4* sums = reinterpret_cast<float4*>(smem) + member * (P_OUTS / 8);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int t = KW - 1; t >= 0; --t) {
                if (team == t) {
#pragma unroll
                    for (int j = 0; j < P_OUTS / 8; ++j) {
                        if (t < KW - 1) {
                            const float4 s = sums[j];
                            acc[i][j][0] += s.x;
                            acc[i][j][1] += s.y;
                            acc[i][j][2] += s.z;
                            acc[i][j][3] += s.w;
                        }
                        if (t > 0) sums[j] = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    }
                }
                __syncthreads();
            }
        }
        if (team > 0) return;
    }
    if (own >= m.tiles) return;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = r0 + 16 * i + lane / 4 + 8 * (e / 2);
            if (r >= rows) continue;
            float* to = out + static_cast<size_t>(r) * outs + own * P_OUTS + 2 * (lane % 4) + e % 2;
            const int left = outs - (own * P_OUTS + 2 * (lane % 4) + e % 2);
#pragma unroll
            for (int j = 0; j < P_OUTS / 8; ++j)
                if (8 * j < left) to[8 * j] = acc[i][j][e];
        }
}

template <int C, int MT, int NW, int KW>
void launch_shape(const PMat& m, const __half* x, float* out, int rows, int cols, int outs) {
    const dim3 blocks((m.tiles + NW - 1) / NW, (rows + 16 * MT - 1) / (16 * MT));
    matmul_p_kernel<C, MT, NW, KW><<<blocks, NW * KW * WARP, 0, g_stream>>>(m, x, out, rows, cols, outs);
}

template <int C>
int matmul_p(const PMat& m, const float* x, float* out, int rows, int cols, int outs) {
    const __half* xh = nullptr;
    const int e = half_activations(x, rows, cols, &xh);
    if (e != 0) return e;
    // Bigger blocks read and unpack the weights and the activations fewer
    // times, which on a card at its power limit is speed: Qwen3-8B AWQ's step
    // for 64 sequences on a T4 took 85 ms with 4 tiles by 64 rows and 96 ms
    // with 2 by 32. They need to fill the GPU, two blocks a multiprocessor;
    // 64 rows of a narrow matrix do not (4096 outputs: 294 us, against 142).
    const int full = 2 * g_sms;
    const int by32 = (rows + 31) / 32, by64 = (rows + 63) / 64;
    // Rows padded to 64s must cost less than the ninth the big blocks save.
    const bool tall = rows > 32 && 16 * by64 <= 9 * by32;
    if (rows <= 16) {
        launch_shape<C, 1, 1, 4>(m, xh, out, rows, cols, outs);
    } else if (tall && m.tiles / 4 * by64 >= full) {
        launch_shape<C, 4, 4, 1>(m, xh, out, rows, cols, outs);
    } else if (m.tiles / 2 * by32 >= full) {
        launch_shape<C, 2, 2, 2>(m, xh, out, rows, cols, outs);
    } else {
        launch_shape<C, 2, 1, 4>(m, xh, out, rows, cols, outs);
    }
    return launch_status();
}

}  // namespace

int atl_matmul_p(int code, const void* codes, const void* scales, const void* bias, int group, const float* x,
                 float* out, int rows, int cols, int outs) {
    if (rows == 0 || outs == 0) return 0;
    if (group <= 0 || group % P_CHUNK != 0 || cols % P_CHUNK != 0) return cudaErrorInvalidValue;
    const PMat m{static_cast<const int4*>(codes), static_cast<const int4*>(scales), static_cast<const int4*>(bias),
                 group, (cols + group - 1) / group, (outs + P_OUTS - 1) / P_OUTS};
    switch (code) {
        case P_U4: return matmul_p<P_U4>(m, x, out, rows, cols, outs);
        case P_U8: return matmul_p<P_U8>(m, x, out, rows, cols, outs);
        case P_I8: return matmul_p<P_I8>(m, x, out, rows, cols, outs);
        case P_F8: return matmul_p<P_F8>(m, x, out, rows, cols, outs);
        case P_U4MIN: return matmul_p<P_U4MIN>(m, x, out, rows, cols, outs);
        case P_I8HALVES: return matmul_p<P_I8HALVES>(m, x, out, rows, cols, outs);
        default: return cudaErrorNotSupported;
    }
}
