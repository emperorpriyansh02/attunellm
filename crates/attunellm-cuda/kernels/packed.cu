// `out[r] = w · x[r]` for quantized weights packed for the tensor cores
// (src/packed.rs has the layout). `matmul_p_kernel` takes any number of rows;
// `matmul_p_few_kernel`, below it, up to 8 for half the instructions.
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

//
// f16 weights have an order of their own, which cuBLAS reads too, so that a
// long prompt's multiplications need no copy of them: bands of up to
// `m.group` outputs, each a column-major matrix (an input's weights for all
// its outputs, then the next input's). They pass through shared memory, where
// a transposed `ldmatrix` makes the same operand of them.

#include "common.cuh"
#include "experts.cuh"

namespace {

enum { P_U4 = 0, P_U8 = 1, P_I8 = 2, P_F8 = 3, P_U4MIN = 4, P_I8HALVES = 5, P_U8MIN = 6, P_U4HALVES = 7, P_F16 = 8 };

constexpr int P_OUTS = 64;   // outputs a tile
constexpr int P_CHUNK = 32;  // inputs a chunk: two halves of 16
constexpr int P_LD = 40;     // halves between rows in shared memory: banks spread
constexpr int P_WLD = 72;    // the same for a chunk of f16 weights, an input a row

struct PMat {
    const int4* codes;
    const int4* scales;  // null for f16
    const int4* bias;    // null for int8 and fp8; the scales of second halves (Q6_K, Q3_K)
    int group;         // inputs a scale covers; of f16 weights, outputs a band has
    int groups;        // of them a row
    int tiles;
};

template <int C>
struct PCode {
    static constexpr bool NIBBLES = C == P_U4 || C == P_U4MIN || C == P_U4HALVES;
    static constexpr bool HALVES = C == P_I8HALVES || C == P_U4HALVES;  // `bias` is a scale
    static constexpr bool FLOATS = C == P_F8 || C == P_F16;  // no zeros
    static constexpr int LOADS = NIBBLES ? 1 : C == P_F16 ? 4 : 2;  // 16-byte loads of half a chunk, a lane
    static constexpr bool SCALE = C != P_F16;
    static constexpr bool BIAS = !FLOATS && C != P_I8;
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

// Four 8 x 8 matrices whose rows the lanes name, eight each, transposed: of
// each, this lane's register has rows 2 (lane % 4) and + 1 of column lane / 4.
__device__ __forceinline__ void p_load_w(unsigned int (&w)[4], const __half* p) {
    const unsigned int at = static_cast<unsigned int>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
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

// Where the weights of a tile's outputs for input 0 are in f16 weights, and how
// many halves further those for the next input.
struct PBand {
    const __half* at;
    int stride;
    __device__ __forceinline__ PBand(const PMat& m, int cols, int tile) {
        const int out = tile * P_OUTS, first = out / m.group * m.group;
        stride = min(m.group, m.tiles * P_OUTS - first);
        at = reinterpret_cast<const __half*>(m.codes) + static_cast<size_t>(first) * cols + (out - first);
    }
    // Load i of the inputs from `input` on: outputs 8 (i % 8) to + 7 of input i / 8.
    __device__ __forceinline__ const int4* load(int input, int i) const {
        return reinterpret_cast<const int4*>(at + static_cast<size_t>(input + i / 8) * stride + 8 * (i % 8));
    }
};

// Register r of output tile `sub`: two weights. An integer n < 1024 is
// 1024 + n in an f16's mantissa; subtracting 1024 + zero is exact, so a
// weight is rounded once, by its scale.
template <int C>
__device__ __forceinline__ __half2 p_weights(const int4* raw, int sub, int r, __half2 scale, __half2 bias) {
    if (PCode<C>::NIBBLES) {
        const unsigned int w = p_word(raw[0], sub / 2) >> (4 * (2 * (sub % 2) + r));
        const __half2 n = as_half2((w & 0x000F000Fu) | 0x64006400u);
        if (C == P_U4) return __hmul2(__hsub2(n, bias), scale);
        if (C == P_U4HALVES) return __hmul2(__hsub2(n, as_half2(0x64046404u)), scale);  // 1024 + 4
        return __hfma2(__hsub2(n, as_half2(0x64006400u)), scale, bias);
    }
    const unsigned int w = p_word(raw[sub / 4], sub % 4) >> (8 * r);
    if (C == P_F8) {
        // Sign, exponent and mantissa moved into an f16's: the value over 2^8.
        return __hmul2(as_half2(((w & 0x00800080u) << 8) | ((w & 0x007F007Fu) << 7)), scale);
    }
    const __half2 n = as_half2((w & 0x00FF00FFu) | 0x64006400u);
    if (C == P_U8MIN) return __hfma2(__hsub2(n, as_half2(0x64006400u)), scale, bias);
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
        if constexpr (C == P_F16) {
            const PBand band(m, chunks * P_CHUNK, tile);
#pragma unroll
            for (int j = 0; j < 2 * PCode<C>::LOADS; ++j) raw[j] = *band.load(chunk * P_CHUNK, lane + WARP * j);
            return;
        }
        const int4* w = m.codes + (static_cast<size_t>(tile) * chunks + chunk) * (2 * PCode<C>::LOADS * WARP) + lane;
#pragma unroll
        for (int j = 0; j < 2 * PCode<C>::LOADS; ++j) raw[j] = w[j * WARP];
        if (!PCode<C>::SCALE) return;
        const size_t g = (static_cast<size_t>(tile) * m.groups + chunk * P_CHUNK / m.group) * 8 + lane / 4;
        scale = m.scales[g];
        if (PCode<C>::BIAS) bias = m.bias[g];
    }
};

// The body of `matmul_p_kernel` and of the experts' kernel: a block's tiles
// of outputs from `tile0`, its rows from `r0`.
template <int C, int MT, int NW, int KW>
__device__ __forceinline__ void p_many(const PMat& m, const __half* __restrict__ x, float* __restrict__ out, int rows,
                                       int cols, int outs, int tile0, int r0) {
    constexpr int BM = 16 * MT;
    constexpr int A_HALVES = BM * P_LD;         // a team's activations for a chunk
    constexpr int A_LOADS = 2 * MT / NW;        // 16-byte loads of them a lane
    constexpr int SUMS = KW > 1 ? NW * WARP * (P_OUTS / 8) : 0;  // float4: a team's sums for 16 rows
    constexpr int W_HALVES = C == P_F16 ? P_CHUNK * P_WLD : 0;  // a warp's weights for a chunk
    constexpr int STAGED = (KW * A_HALVES + NW * KW * W_HALVES) * 2;
    static_assert(A_LOADS > 0, "more tiles than activations to load");
    __shared__ __align__(16) unsigned char smem[STAGED > SUMS * 16 ? STAGED : SUMS * 16];

    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int team = warp / NW;  // its share of the inputs
    const int member = threadIdx.x % (NW * WARP);
    const int own = tile0 + warp % NW;
    const int tile = own < m.tiles ? own : 0;  // past the last: works on tile 0, writes nothing
    __half* xs = reinterpret_cast<__half*>(smem) + team * A_HALVES;
    __half* ws = reinterpret_cast<__half*>(smem) + KW * A_HALVES + warp * W_HALVES;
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
        if constexpr (C == P_F16) {
#pragma unroll
            for (int j = 0; j < 2 * PCode<C>::LOADS; ++j) {
                const int i = lane + WARP * j;
                *reinterpret_cast<int4*>(ws + (i / 8) * P_WLD + 8 * (i % 8)) = now.raw[j];
            }
        }
        team_sync();
        if (step + 1 < steps) fetch(step + 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __half2 w[P_OUTS / 8][2];
            if constexpr (C == P_F16) {
                // Matrix lane / 8 of a load: inputs 8 r to + 7, output tile j.
#pragma unroll
                for (int j = 0; j < P_OUTS / 8; j += 2) {
                    unsigned int t[4];
                    p_load_w(t, ws + (16 * h + lane % 16) * P_WLD + 8 * (j + lane / 16));
#pragma unroll
                    for (int k = 0; k < 4; ++k) w[j + k / 2][k % 2] = as_half2(t[k]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < P_OUTS / 8; ++j) {
                    const __half2 scale =
                        PCode<C>::SCALE ? p_both(PCode<C>::HALVES && h == 1 ? now.bias : now.scale, j) : __half2{};
                    const __half2 bias = PCode<C>::BIAS ? p_both(now.bias, j) : scale;
#pragma unroll
                    for (int r = 0; r < 2; ++r)
                        w[j][r] = p_weights<C>(now.raw + h * PCode<C>::LOADS, j, r, scale, bias);
                }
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
__global__ void __launch_bounds__(NW * KW * WARP)
    matmul_p_kernel(PMat m, const __half* __restrict__ x, float* __restrict__ out, int rows, int cols, int outs) {
    p_many<C, MT, NW, KW>(m, x, out, rows, cols, outs, blockIdx.y * NW, blockIdx.x * 16 * MT);
}

// Register r of output tile `sub`: two codes as the f16s that count from
// BASE, 64 + n in 4 bits and 1024 + n in 8, whose mantissas hold n where some
// of the codes already are; fp8 as its value over 2^8. `base` is BASE in a
// register (see the kernel).
template <int C>
struct PCount {
    static constexpr bool NIBBLES = PCode<C>::NIBBLES;
    static constexpr unsigned int BASE = NIBBLES ? 0x54005400u : 0x64006400u;
    static constexpr bool MIN = C == P_U4MIN || C == P_U8MIN;  // `bias` is added
    // What a code of weight 0 counts, less `bias` (1024 + zero) where it has one.
    static constexpr float ZERO = C == P_U4 ? 64.0f - 1024.0f : C == P_U8 ? 0.0f
                                : C == P_U4MIN ? 64.0f : C == P_U8MIN ? 1024.0f : 1024.0f + 128.0f;
};
template <int C>
__device__ __forceinline__ unsigned int p_counts(const int4* raw, int sub, int r, unsigned int base) {
    if (PCount<C>::NIBBLES) {
        const unsigned int w = p_word(raw[0], sub / 2);
        const int at = 4 * (2 * (sub % 2) + r);  // to bits 4-7
        return ((at == 0 ? w << 4 : w >> (at - 4 & 31)) & 0x00F000F0u) | base;
    }
    const unsigned int w = p_word(raw[sub / 4], sub % 4);
    if (C == P_F8) {  // the sign to bit 15, where the high codes have it
        return ((r == 0 ? w << 8 : w) & 0x80008000u) | ((r == 0 ? w << 7 : w >> 1) & 0x3F803F80u);
    }
    return ((w >> (8 * r)) & 0x00FF00FFu) | base;
}

// Up to 8 rows. The weights are the operand of 16 rows and the activations
// that of 8 columns: the same registers, two output tiles an instruction, so
// half the instructions of `matmul_p_kernel`, whose 16 rows would be mostly
// zeros. A share of the inputs is runs of RUN chunks with one scale: scales
// and zeros multiply a run's sums, not each weight, whose codes then take a
// shift and a LOP3 a pair.
//
// With w = (n - zero) · scale: w · x = scale · Σ n x - zero · scale · Σ x,
// and Σ x comes from a multiplication by ones. Codes count from 64 or 1024,
// so the difference costs an f32 sum about four bits of its 24.
template <int C, int RUN, int NW, int KW>
__device__ __forceinline__ void p_few(const PMat& m, const __half* __restrict__ x, float* __restrict__ out, int rows,
                                      int cols, int outs, int tile0) {
    constexpr int ROWS = 8;
    constexpr int PAIRS = P_OUTS / 16;
    constexpr int LOADS = 2 * PCode<C>::LOADS;
    constexpr int A_HALVES = ROWS * P_LD;
    constexpr int SUMS = KW > 1 ? NW * WARP * PAIRS : 0;
    __shared__ __align__(16) unsigned char smem[KW * A_HALVES * 2 > SUMS * 16 ? KW * A_HALVES * 2 : SUMS * 16];

    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int team = warp / NW;
    const int own = tile0 + warp % NW;
    const int tile = own < m.tiles ? own : 0;
    __half* xs = reinterpret_cast<__half*>(smem) + team * A_HALVES;
    const bool loads_x = warp % NW == 0;  // 8 rows are one load a lane, of one warp
    auto team_sync = [] {
        if (NW == 1)
            __syncwarp();
        else
            __syncthreads();
    };

    float acc[PAIRS][4];
#pragma unroll
    for (int j = 0; j < PAIRS; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;

    const int chunks = cols / P_CHUNK;
    const int runs = (chunks + RUN - 1) / RUN;
    const int steps = (runs + KW - 1) / KW * RUN;  // the same for every team
    // blockIdx.z is 0, which the compiler does not know: it keeps `base` in a
    // register, and `(w & mask) | base` is one LOP3, which has room for one
    // constant, where two constants would make it two.
    const unsigned int base = PCount<C>::BASE | blockIdx.z;
    int4 x_next, raw_next[LOADS];
    auto fetch = [&](int step) {
        const int chunk = (step / RUN * KW + team) * RUN + step % RUN;
        const bool real = chunk < chunks;
        if (loads_x)
            x_next = real && lane / 4 < rows
                         ? *reinterpret_cast<const int4*>(x + static_cast<size_t>(lane / 4) * cols + chunk * P_CHUNK + 8 * (lane % 4))
                         : make_int4(0, 0, 0, 0);
        const int4* w = m.codes + (static_cast<size_t>(tile) * chunks + (real ? chunk : 0)) * (LOADS * WARP) + lane;
#pragma unroll
        for (int j = 0; j < LOADS; ++j) raw_next[j] = w[j * WARP];
    };
    fetch(0);
    for (int step = 0; step < steps; step += RUN) {
        const int first = (step / RUN * KW + team) * RUN;
        const size_t g = (static_cast<size_t>(tile) * m.groups + (first < chunks ? first * P_CHUNK / m.group : 0)) * 8 + lane / 4;
        const int4 scale = PCode<C>::SCALE ? m.scales[g] : int4{};
        const int4 bias = PCode<C>::BIAS ? m.bias[g] : scale;
        float sum[PAIRS][4], xsum[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            xsum[e] = 0.0f;
#pragma unroll
            for (int j = 0; j < PAIRS; ++j) sum[j][e] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < RUN; ++c) {
            if (loads_x) *reinterpret_cast<int4*>(xs + (lane / 4) * P_LD + 8 * (lane % 4)) = x_next;
            int4 raw[LOADS];
#pragma unroll
            for (int j = 0; j < LOADS; ++j) raw[j] = raw_next[j];
            team_sync();
            if (step + c + 1 < steps) fetch(step + c + 1);
            // Four matrices of 8 rows by 8 inputs: this lane's of each is row
            // lane / 4, inputs 2 (lane % 4) and + 1.
            unsigned int b[4];
            p_load_a(b, xs + (lane % 8) * P_LD + 8 * (lane / 8));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const __half2 b0 = as_half2(b[2 * h]), b1 = as_half2(b[2 * h + 1]);
#pragma unroll
                for (int j = 0; j < PAIRS; ++j) {
                    const int4* half = raw + h * PCode<C>::LOADS;
                    const unsigned int a[4] = {p_counts<C>(half, 2 * j, 0, base), p_counts<C>(half, 2 * j + 1, 0, base),
                                               p_counts<C>(half, 2 * j, 1, base), p_counts<C>(half, 2 * j + 1, 1, base)};
                    p_mma(a, b0, b1, sum[j]);
                }
                if (!PCode<C>::FLOATS) {
                    const unsigned int ones[4] = {0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u};
                    p_mma(ones, b0, b1, xsum);
                }
            }
            team_sync();
        }
#pragma unroll
        for (int j = 0; j < PAIRS; ++j)
#pragma unroll
            for (int up = 0; up < 2; ++up) {
                const float s = PCode<C>::SCALE ? __half2float(__low2half(p_both(scale, 2 * j + up))) : 1.0f;
                float shift = 0.0f;  // what Σ x is multiplied by
                if (!PCode<C>::FLOATS) {
                    const float z = PCode<C>::BIAS ? __half2float(__low2half(p_both(bias, 2 * j + up))) : 0.0f;
                    shift = PCount<C>::MIN ? z - PCount<C>::ZERO * s : -(z + PCount<C>::ZERO) * s;
                }
#pragma unroll
                for (int e = 2 * up; e < 2 * up + 2; ++e) {
                    acc[j][e] += s * sum[j][e];
                    if (!PCode<C>::FLOATS) acc[j][e] += shift * xsum[e];
                }
            }
    }

    // The teams' sums, one team after another.
    if (KW > 1) {
        float4* sums = reinterpret_cast<float4*>(smem) + (threadIdx.x % (NW * WARP)) * PAIRS;
        __syncthreads();
#pragma unroll
        for (int t = KW - 1; t >= 0; --t) {
            if (team == t) {
#pragma unroll
                for (int j = 0; j < PAIRS; ++j) {
                    if (t < KW - 1) {
                        const float4 s = sums[j];
                        acc[j][0] += s.x;
                        acc[j][1] += s.y;
                        acc[j][2] += s.z;
                        acc[j][3] += s.w;
                    }
                    if (t > 0) sums[j] = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
                }
            }
            __syncthreads();
        }
        if (team > 0) return;
    }
    if (own >= m.tiles) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int r = 2 * (lane % 4) + e;
        if (r >= rows) continue;
#pragma unroll
        for (int j = 0; j < P_OUTS / 8; ++j) {
            const int o = own * P_OUTS + 8 * j + lane / 4;
            if (o < outs) out[static_cast<size_t>(r) * outs + o] = acc[j / 2][2 * (j % 2) + e];
        }
    }
}

template <int C, int RUN, int NW, int KW>
__global__ void __launch_bounds__(NW * KW * WARP)
    matmul_p_few_kernel(PMat m, const __half* __restrict__ x, float* __restrict__ out, int rows, int cols, int outs) {
    p_few<C, RUN, NW, KW>(m, x, out, rows, cols, outs, blockIdx.x * NW);
}

// Up to 4 rows by f16 weights, with f32 activations and no tensor cores: a
// sequence decoding is bound by reading the weights, and keeps its digits.
// A block is a tile of 64 outputs, its KW warps sharing the inputs; a load is
// 8 outputs of one input, 4 inputs a warp.
template <int R, int KW>
__global__ void __launch_bounds__(KW * WARP)
    matmul_p_f16_rows_kernel(PMat m, const float* __restrict__ x, float* __restrict__ out, int rows, int cols,
                             int outs) {
    constexpr int LOADS = PCode<P_F16>::LOADS;
    __shared__ float sums[KW][R * P_OUTS];
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const PBand band(m, cols, blockIdx.x);
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    for (int input = warp * (P_CHUNK / 2); input < cols; input += KW * (P_CHUNK / 2)) {
        int4 raw[LOADS];
        float xr[R][LOADS];
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            raw[j] = __ldg(band.load(input, lane + WARP * j));
            // Rows past `rows` (R rounds up) read row 0 again; never written.
#pragma unroll
            for (int r = 0; r < R; ++r)
                xr[r][j] = __ldg(x + static_cast<size_t>(r < rows ? r : 0) * cols + input + 4 * j + lane / 8);
        }
#pragma unroll
        for (int j = 0; j < LOADS; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 w = __half22float2(as_half2(p_word(raw[j], e)));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][2 * e] += w.x * xr[r][j];
                    acc[r][2 * e + 1] += w.y * xr[r][j];
                }
            }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float s = acc[r][e];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
            if (lane < 8) sums[warp][r * P_OUTS + 8 * lane + e] = s;
        }
    __syncthreads();
    const int at = threadIdx.x, r = at / P_OUTS, o = blockIdx.x * P_OUTS + at % P_OUTS;
    if (at >= R * P_OUTS || r >= rows || o >= outs) return;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KW; ++k) s += sums[k][at];
    out[static_cast<size_t>(r) * outs + o] = s;
}

// Tiles of quantized weights from `tile0` on as plain rows of f16, a tile a block: each
// warp takes every UNPACK_WARPS-th chunk through shared memory.
constexpr int UNPACK_WARPS = 4;

template <int C>
__global__ void __launch_bounds__(UNPACK_WARPS * WARP)
    unpack_kernel(PMat m, __half* __restrict__ out, int cols, int outs, int tile0) {
    __shared__ __align__(16) __half smem[UNPACK_WARPS][P_OUTS][P_CHUNK];
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int tile = tile0 + blockIdx.x;
    const int chunks = cols / P_CHUNK;
    __half(*s)[P_CHUNK] = smem[warp];
    for (int chunk = warp; chunk < chunks; chunk += UNPACK_WARPS) {
        PChunk<C> now;
        now.fetch(m, chunks, tile, chunk, lane);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < P_OUTS / 8; ++j) {
                const __half2 scale =
                    PCode<C>::SCALE ? p_both(PCode<C>::HALVES && h == 1 ? now.bias : now.scale, j) : __half2{};
                const __half2 bias = PCode<C>::BIAS ? p_both(now.bias, j) : scale;
                // Outputs 8 j + lane / 4, inputs 2 (lane % 4) and + 1, then + 8.
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *reinterpret_cast<__half2*>(&s[8 * j + lane / 4][P_CHUNK / 2 * h + 8 * r + 2 * (lane % 4)]) =
                        p_weights<C>(now.raw + h * PCode<C>::LOADS, j, r, scale, bias);
            }
        __syncwarp();
        for (int i = lane; i < P_OUTS * (P_CHUNK / 8); i += WARP) {
            const int o = i / (P_CHUNK / 8), at = i % (P_CHUNK / 8) * 8;
            if (tile * P_OUTS + o < outs)
                *reinterpret_cast<int4*>(out + static_cast<size_t>(blockIdx.x * P_OUTS + o) * cols + chunk * P_CHUNK + at) =
                    *reinterpret_cast<const int4*>(&s[o][at]);
        }
        __syncwarp();
    }
}

// Rows `ids` of packed f16 weights, as floats: an embedding table the output
// layer multiplies by too.
__global__ void gather_rows_p_kernel(const __half* table, int band, int padded, int cols, const unsigned int* ids,
                                     int rows, float* out) {
    const size_t n = static_cast<size_t>(rows) * cols;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int id = static_cast<int>(ids[i / cols]), first = id / band * band;
        out[i] = __half2float(table[static_cast<size_t>(first) * cols + (i % cols) * min(band, padded - first) + (id - first)]);
    }
}

// Experts (moe.cu): every block of blockIdx.y multiplies one tile's rows by
// its expert's matrix, whose address `table` has. `m` has the shape they all
// share, `scales_at` and `bias_at` where their parts are.
struct PExperts {
    const unsigned char* const* table;
    int experts;
    size_t scales_at;
    size_t bias_at;
    const unsigned int* tiles;
    int pairs;
};

template <int C, int RUN, int KW>
__global__ void __launch_bounds__(KW * WARP)
    matmul_p_experts_kernel(PMat m, PExperts e, const __half* __restrict__ x, float* __restrict__ out, int cols, int outs) {
    const ExpertTile t(e.tiles, blockIdx.y, e.experts, e.pairs);
    if (t.count == 0) return;
    const unsigned char* w = e.table[t.expert];
    m.codes = reinterpret_cast<const int4*>(w);
    m.scales = reinterpret_cast<const int4*>(w + e.scales_at);
    m.bias = reinterpret_cast<const int4*>(w + e.bias_at);
    x += static_cast<size_t>(t.first) * cols;
    out += static_cast<size_t>(t.first) * outs;
    if constexpr (PCode<C>::HALVES)
        p_many<C, 1, 1, KW>(m, x, out, t.count, cols, outs, blockIdx.x, 0);
    else
        p_few<C, RUN, 1, KW>(m, x, out, t.count, cols, outs, blockIdx.x);
}

template <int C, int MT, int NW, int KW>
void launch_shape(const PMat& m, const __half* x, float* out, int rows, int cols, int outs) {
    // Blocks start in order of x: those that read the same weights run side
    // by side and find them in the L2 cache. The other way round, a matrix
    // larger than the cache is read from memory once for every 16 MT rows
    // (22016 x 2048 f16 weights for 256 rows: 4 times 90 MB, 1.3 of 1.6 ms).
    const dim3 blocks((rows + 16 * MT - 1) / (16 * MT), (m.tiles + NW - 1) / NW);
    matmul_p_kernel<C, MT, NW, KW><<<blocks, NW * KW * WARP, 0, g_stream>>>(m, x, out, rows, cols, outs);
}

template <int C, int NW, int KW>
void launch_few(const PMat& m, const __half* x, float* out, int rows, int cols, int outs) {
    const int blocks = (m.tiles + NW - 1) / NW;
    if (m.groups == 1 || m.group % (4 * P_CHUNK) == 0)
        matmul_p_few_kernel<C, 4, NW, KW><<<blocks, NW * KW * WARP, 0, g_stream>>>(m, x, out, rows, cols, outs);
    else
        matmul_p_few_kernel<C, 1, NW, KW><<<blocks, NW * KW * WARP, 0, g_stream>>>(m, x, out, rows, cols, outs);
}

// Whole bands by cuBLAS, which reads f16 weights where they are.
int matmul_f16_blas(const PMat& m, const __half* xh, const Outputs& out, int rows, int cols, int outs) {
    const __half* w = reinterpret_cast<const __half*>(m.codes);
    for (int o0 = 0; o0 < outs; o0 += m.group) {
        const int e = gemm_halves(w + static_cast<size_t>(o0) * cols, xh, out, o0, rows, cols, min(m.group, outs - o0),
                                  outs, min(m.group, m.tiles * P_OUTS - o0));
        if (e != 0) return e;
    }
    return 0;
}

template <int R>
void launch_f16_rows(const PMat& m, const float* x, float* out, int rows, int cols, int outs) {
    // Few tiles fill the GPU with twice the warps each.
    if (m.tiles < g_sms)
        matmul_p_f16_rows_kernel<R, 16><<<m.tiles, 16 * WARP, 0, g_stream>>>(m, x, out, rows, cols, outs);
    else
        matmul_p_f16_rows_kernel<R, 8><<<m.tiles, 8 * WARP, 0, g_stream>>>(m, x, out, rows, cols, outs);
}

// Rows from which cuBLAS, which reuses the weights it reads for more rows,
// earns the time to unpack them (a prompt's chunk, not decoding).
constexpr int P_BLAS_ROWS = 1024;
constexpr int P_F16_BLAS_ROWS = 256;  // nothing to unpack
constexpr int P_BLAS_COLS = 1 << 17;

template <int C>
int matmul_p_blas(const PMat& m, const __half* xh, const Outputs& out, int rows, int cols, int outs) {
    size_t chunk = 0;
    __half* plain = nullptr;
    int e = plain_weights(cols, outs, &chunk, &plain);
    if (e != 0) return e;
    for (int o0 = 0; o0 < outs; o0 += static_cast<int>(chunk)) {
        const int some = min(static_cast<int>(chunk), outs - o0);
        unpack_kernel<C><<<(some + P_OUTS - 1) / P_OUTS, UNPACK_WARPS * WARP, 0, g_stream>>>(m, plain, cols, outs,
                                                                                            o0 / P_OUTS);
        e = launch_status();
        if (e == 0) e = gemm_halves(plain, xh, out, o0, rows, cols, some, outs);
        if (e != 0) return e;
    }
    return 0;
}

template <int C>
int matmul_p(const PMat& m, const Inputs& x, const Outputs& to, int rows, int cols, int outs) {
    // Rows so wide that not one tile of them fits stay with the kernels here.
    const bool by_blas = rows >= (C == P_F16 ? P_F16_BLAS_ROWS : P_BLAS_ROWS) && cols <= P_BLAS_COLS;
    if (to.half && !by_blas) return cudaErrorInvalidValue;
    float* out = to.floats();
    if constexpr (C == P_F16) {
        if (rows <= 4 && x.half) return cudaErrorInvalidValue;
        if (rows == 1) launch_f16_rows<1>(m, x.floats(), out, rows, cols, outs);
        else if (rows == 2) launch_f16_rows<2>(m, x.floats(), out, rows, cols, outs);
        else if (rows <= 4) launch_f16_rows<4>(m, x.floats(), out, rows, cols, outs);
        if (rows <= 4) return launch_status();
    }
    const __half* xh = nullptr;
    const int e = half_activations(x, rows, cols, &xh);
    if (e != 0) return e;
    if constexpr (C == P_F16) {
        if (by_blas) return matmul_f16_blas(m, xh, to, rows, cols, outs);
    } else {
        if (by_blas) return matmul_p_blas<C>(m, xh, to, rows, cols, outs);
    }
    // Bigger blocks read and unpack the weights and the activations fewer
    // times, which on a card at its power limit is speed, while they fill the
    // GPU: two blocks a multiprocessor where the inputs are read by one team,
    // three for every four where two teams share them. On a T4, 64 rows by
    // 4096 outputs took 592 us in blocks of 4 teams by 32 rows and 416 in 2
    // teams by 64 rows; 24576 outputs, 779 there and 739 in 4 tiles by 64.
    const int by32 = (rows + 31) / 32, by64 = (rows + 63) / 64;
    // Rows padded to 64s must cost less than the ninth the big blocks save.
    const bool tall = rows > 32 && 16 * by64 <= 9 * by32;
    const bool wide = m.tiles / 4 * (tall ? by64 : by32) >= 2 * g_sms;
    const auto fills = [&](int blocks) { return 4 * blocks >= 3 * g_sms; };
    // Q6_K and Q3_K have two scales a chunk, and f16 weights an order of their
    // own: the general kernel reads those.
    if constexpr (!PCode<C>::HALVES && C != P_F16) {
        if (rows <= 8) {
            launch_few<C, 1, 4>(m, xh, out, rows, cols, outs);
            return launch_status();
        }
    }
    if (rows <= 16) {
        launch_shape<C, 1, 1, 4>(m, xh, out, rows, cols, outs);
    } else if (tall && wide) {
        launch_shape<C, 4, 4, 1>(m, xh, out, rows, cols, outs);
    } else if (tall && fills((m.tiles + 1) / 2 * by64)) {
        launch_shape<C, 4, 2, 2>(m, xh, out, rows, cols, outs);
    } else if (wide) {
        launch_shape<C, 2, 4, 1>(m, xh, out, rows, cols, outs);
    } else if (fills((m.tiles + 1) / 2 * by32)) {
        launch_shape<C, 2, 2, 2>(m, xh, out, rows, cols, outs);
    } else {
        launch_shape<C, 2, 1, 4>(m, xh, out, rows, cols, outs);
    }
    return launch_status();
}

template <int C>
int matmul_p_experts(const PMat& m, const PExperts& e, int n_tiles, const float* x, float* out, int cols, int outs) {
    const __half* xh = nullptr;
    const int s = half_activations({x, false}, e.pairs, cols, &xh);
    if (s != 0) return s;
    const dim3 blocks(m.tiles, n_tiles);
    // One scale over 4 chunks: one multiplication by it for all of them.
    if (!PCode<C>::HALVES && (m.groups == 1 || m.group % (4 * P_CHUNK) == 0))
        matmul_p_experts_kernel<C, 4, 4><<<blocks, 4 * WARP, 0, g_stream>>>(m, e, xh, out, cols, outs);
    else
        matmul_p_experts_kernel<C, 1, 4><<<blocks, 4 * WARP, 0, g_stream>>>(m, e, xh, out, cols, outs);
    return launch_status();
}

}  // namespace

int atl_matmul_p_experts(int code, const void* table, int experts, size_t scales_at, size_t bias_at, int group,
                         const unsigned int* tiles, int n_tiles, int pairs, const float* x, float* out, int cols,
                         int outs) {
    if (pairs == 0 || outs == 0) return 0;
    if (group <= 0 || group % P_CHUNK != 0 || cols % P_CHUNK != 0) return cudaErrorInvalidValue;
    const PMat m{nullptr, nullptr, nullptr, group, (cols + group - 1) / group, (outs + P_OUTS - 1) / P_OUTS};
    const PExperts e{static_cast<const unsigned char* const*>(table), experts, scales_at, bias_at, tiles, pairs};
    switch (code) {
        case P_U4: return matmul_p_experts<P_U4>(m, e, n_tiles, x, out, cols, outs);
        case P_U8: return matmul_p_experts<P_U8>(m, e, n_tiles, x, out, cols, outs);
        case P_I8: return matmul_p_experts<P_I8>(m, e, n_tiles, x, out, cols, outs);
        case P_F8: return matmul_p_experts<P_F8>(m, e, n_tiles, x, out, cols, outs);
        case P_U4MIN: return matmul_p_experts<P_U4MIN>(m, e, n_tiles, x, out, cols, outs);
        case P_I8HALVES: return matmul_p_experts<P_I8HALVES>(m, e, n_tiles, x, out, cols, outs);
        case P_U8MIN: return matmul_p_experts<P_U8MIN>(m, e, n_tiles, x, out, cols, outs);
        case P_U4HALVES: return matmul_p_experts<P_U4HALVES>(m, e, n_tiles, x, out, cols, outs);
        default: return cudaErrorNotSupported;
    }
}

int atl_matmul_p(int code, const void* codes, const void* scales, const void* bias, int group, const void* x,
                 int x_half, void* out, int out_half, int rows, int cols, int outs) {
    if (rows == 0 || outs == 0) return 0;
    if (group <= 0 || group % (code == P_F16 ? P_OUTS : P_CHUNK) != 0 || cols % P_CHUNK != 0)
        return cudaErrorInvalidValue;
    const PMat m{static_cast<const int4*>(codes), static_cast<const int4*>(scales), static_cast<const int4*>(bias),
                 group, (cols + group - 1) / group, (outs + P_OUTS - 1) / P_OUTS};
    const Inputs in{x, x_half != 0};
    const Outputs to{out, out_half != 0};
    switch (code) {
        case P_U4: return matmul_p<P_U4>(m, in, to, rows, cols, outs);
        case P_U8: return matmul_p<P_U8>(m, in, to, rows, cols, outs);
        case P_I8: return matmul_p<P_I8>(m, in, to, rows, cols, outs);
        case P_F8: return matmul_p<P_F8>(m, in, to, rows, cols, outs);
        case P_U4MIN: return matmul_p<P_U4MIN>(m, in, to, rows, cols, outs);
        case P_I8HALVES: return matmul_p<P_I8HALVES>(m, in, to, rows, cols, outs);
        case P_U8MIN: return matmul_p<P_U8MIN>(m, in, to, rows, cols, outs);
        case P_U4HALVES: return matmul_p<P_U4HALVES>(m, in, to, rows, cols, outs);
        case P_F16: return matmul_p<P_F16>(m, in, to, rows, cols, outs);
        default: return cudaErrorNotSupported;
    }
}

int atl_gather_rows_p(const void* table, int band, int outs, int cols, const unsigned int* ids, int rows, float* out) {
    const int n = rows * cols;
    if (n == 0) return 0;
    if (cols % P_CHUNK != 0 || band <= 0) return cudaErrorInvalidValue;
    const int padded = (outs + P_OUTS - 1) / P_OUTS * P_OUTS;
    gather_rows_p_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(static_cast<const __half*>(table), band, padded, cols, ids,
                                                                rows, out);
    return launch_status();
}
