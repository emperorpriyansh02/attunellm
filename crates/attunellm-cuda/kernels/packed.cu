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
// f16 weights are plain rows, a row an output, as cuBLAS reads them: it takes
// many rows in one call. `matmul_f16_few_kernel` and `matmul_f16_rows_kernel`
// take few. What counts there is how a warp reads: neighbouring outputs lie
// thousands of bytes apart, and 64 bytes of one after 64 of the next cost up
// to 1.6 times the time of 512 or more in a run, or of tiles that lie together
// (T4, 24576 outputs by 4096 inputs: 1021 to 1681 us against 734 to 1029).

#include <cstdlib>
#include "common.cuh"
#include "experts.cuh"

namespace {

enum { P_U4 = 0, P_U8 = 1, P_I8 = 2, P_F8 = 3, P_U4MIN = 4, P_K6 = 5, P_U8MIN = 6, P_U4HALVES = 7, P_F16 = 8, P_U4EIGHT = 9, P_F4HALVES = 10,
       P_IQ4 = 11, P_IQ3 = 12, P_IQ2 = 13, P_U5MIN = 14, P_K4 = 15, P_K5 = 16, P_F4 = 17 };

constexpr int P_OUTS = 64;   // outputs a tile
constexpr int P_CHUNK = 32;  // inputs a chunk: two halves of 16
constexpr int P_LD = 40;     // halves between rows in shared memory: banks spread

struct PMat {
    const int4* codes;
    const int4* scales;  // null for f16
    const int4* bias;    // null for int8, fp8 and codes less 8; the scales of second halves (Q3_K, NVFP4, IQ2)
    int group;         // inputs a scale covers
    int groups;        // of them a row
    int tiles;
};

template <int C>
struct PCode {
    static constexpr bool NIBBLES = C == P_U4 || C == P_U4MIN || C == P_U4HALVES || C == P_U4EIGHT || C == P_F4HALVES || C == P_IQ4 ||
                                    C == P_IQ3 || C == P_IQ2 || C == P_U5MIN || C == P_K6 || C == P_K4 || C == P_K5 || C == P_F4;
    static constexpr int HIGH = C == P_U5MIN || C == P_K5 ? 1 : C == P_K6 ? 2 : 0;  // bits a code has besides its nibble
    static constexpr bool TABLE = C == P_IQ4 || C == P_IQ3 || C == P_IQ2;  // a code names a value
    static constexpr bool HALVES = C == P_K6 || C == P_U4HALVES || C == P_F4HALVES || C == P_F4 || C == P_IQ2;  // `bias` is a scale
    static constexpr bool FLOATS = C == P_F8 || C == P_F4HALVES || C == P_F4 || TABLE;  // no zeros
    static constexpr int LOADS = NIBBLES ? 1 : 2;  // 16-byte loads of half a chunk, a lane
    static constexpr int HIGH_AT = 2 * LOADS * WARP;  // where a chunk has its high bits, 8 HIGH bytes a lane
    static constexpr int CHUNK = HIGH_AT + HIGH * WARP / 2;  // 16 bytes each
    static constexpr bool ZEROS = C == P_U4 || C == P_U8;  // `bias` is a byte an output and group: its zero
    // GGUF's K formats, and NVFP4: what a run's scale and min, or its halves' two scales, are times
    // one or two f16s of 256 inputs, a byte each. `scales` has the bytes, `bias` the f16s.
    static constexpr bool K = C == P_K4 || C == P_K5 || C == P_K6 || C == P_F4;
    static constexpr bool TWO = C == P_K6 || C == P_F4;  // scales, for the halves of a chunk
    static constexpr int K_WIDE = TWO ? 1 : 2;  // f16s an output has for 256 inputs
    static constexpr bool BIAS = HALVES || (!FLOATS && C != P_I8 && C != P_U4EIGHT);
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

// The high bits of the pair of codes that is register r of output tile `sub`
// in half chunk h, at bit `to` and 16 up: register 2 sub + r has bit 2 sub + r
// of one word a half chunk, or two bits from twice that of two words.
template <int C>
__device__ __forceinline__ unsigned int p_high(const int4& high, int h, int sub, int r, int to) {
    constexpr int HIGH = PCode<C>::HIGH;
    if (HIGH == 0) return 0;
    const int pair = 2 * sub + r;
    const unsigned int w = p_word(high, HIGH == 1 ? h : 2 * h + pair / 8);
    const int from = HIGH == 1 ? pair : 2 * (pair % 8);
    const unsigned int mask = ((1u << HIGH) - 1) * 0x00010001u << to;
    return (from >= to ? w >> (from - to) : w << (to - from)) & mask;
}

// The f16 values GGUF's IQ codes name (src/packed.rs puts IQ3_XXS's and IQ2's
// grids in a nibble each, sign and magnitude), and every pair of them.
constexpr unsigned int P_IQ4_HALVES[16] = {0xD7F0, 0xD680, 0xD530, 0xD410, 0xD220, 0xD060, 0xCD80, 0xC900, 0x3C00, 0x4A80, 0x4E40, 0x50C0, 0x52A0, 0x5450, 0x5590, 0x5710};
constexpr unsigned int P_IQ3_HALVES[16] = {0x4400, 0x4A00, 0x4D00, 0x4F00, 0x5080, 0x5180, 0x5280, 0x53C0, 0xC400, 0xCA00, 0xCD00, 0xCF00, 0xD080, 0xD180, 0xD280, 0xD3C0};
constexpr unsigned int P_IQ2_HALVES[16] = {0x4800, 0x4E40, 0x5160, 0x0000, 0xC800, 0xCE40, 0xD160, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000};
#define P_PAIR(T, HI, LO) (T[HI] << 16 | T[LO])
#define P_FOUR(T, HI, LO) P_PAIR(T, HI, LO), P_PAIR(T, HI, LO + 1), P_PAIR(T, HI, LO + 2), P_PAIR(T, HI, LO + 3)
#define P_ROW(T, HI) P_FOUR(T, HI, 0), P_FOUR(T, HI, 4), P_FOUR(T, HI, 8), P_FOUR(T, HI, 12)
#define P_ROWS(T, HI) P_ROW(T, HI), P_ROW(T, HI + 1), P_ROW(T, HI + 2), P_ROW(T, HI + 3)
#define P_PAIRS(T) P_ROWS(T, 0), P_ROWS(T, 4), P_ROWS(T, 8), P_ROWS(T, 12)
__constant__ const unsigned int P_IQ4_PAIRS[256] = {P_PAIRS(P_IQ4_HALVES)};
__constant__ const unsigned int P_IQ3_PAIRS[256] = {P_PAIRS(P_IQ3_HALVES)};
__constant__ const unsigned int P_IQ2_PAIRS[256] = {P_PAIRS(P_IQ2_HALVES)};

// The pair the nibbles at bits 0 and 16 of `w` name.
template <int C>
__device__ __forceinline__ unsigned int p_named(unsigned int w) {
    const unsigned int i = (w & 0xFu) | (w >> 12 & 0xF0u);
    return C == P_IQ4 ? P_IQ4_PAIRS[i] : C == P_IQ3 ? P_IQ3_PAIRS[i] : P_IQ2_PAIRS[i];
}

// Two weights: the word that has their codes, from bit `at`. An integer n < 1024 is
// 1024 + n in an f16's mantissa; subtracting 1024 + zero is exact, so a
// weight is rounded once, by its scale. `high`: the codes' bits past their
// nibbles, in place.
template <int C>
__device__ __forceinline__ __half2 p_decode(unsigned int w, int at, __half2 scale, __half2 bias, unsigned int high = 0) {
    w >>= at;
    // Sign, exponent and mantissa moved into an f16's: the value over 2^14.
    if (C == P_F4HALVES || C == P_F4) return __hmul2(as_half2(((w & 0x00080008u) << 12) | ((w & 0x00070007u) << 9)), scale);
    if (PCode<C>::TABLE) return __hmul2(as_half2(p_named<C>(w)), scale);
    if (PCode<C>::NIBBLES) {
        const __half2 n = as_half2((w & 0x000F000Fu) | 0x64006400u | high);
        if (C == P_K6) return __hmul2(__hsub2(n, as_half2(0x64206420u)), scale);  // 1024 + 32
        if (C == P_U4) return __hmul2(__hsub2(n, bias), scale);
        if (C == P_U4HALVES) return __hmul2(__hsub2(n, as_half2(0x64046404u)), scale);  // 1024 + 4
        if (C == P_U4EIGHT) return __hmul2(__hsub2(n, as_half2(0x64086408u)), scale);  // 1024 + 8
        return __hfma2(__hsub2(n, as_half2(0x64006400u)), scale, bias);
    }
    if (C == P_F8) {
        // Sign, exponent and mantissa moved into an f16's: the value over 2^8.
        return __hmul2(as_half2(((w & 0x00800080u) << 8) | ((w & 0x007F007Fu) << 7)), scale);
    }
    const __half2 n = as_half2((w & 0x00FF00FFu) | 0x64006400u);
    if (C == P_U8MIN) return __hfma2(__hsub2(n, as_half2(0x64006400u)), scale, bias);
    // 0x6480 is 1024 + 128.
    return __hmul2(__hsub2(n, C == P_U8 ? bias : as_half2(0x64806480u)), scale);
}

// Register r of output tile `sub` in half chunk h.
template <int C>
__device__ __forceinline__ __half2 p_weights(const int4* raw, const int4& high, int h, int sub, int r, __half2 scale, __half2 bias) {
    raw += h * PCode<C>::LOADS;
    if (PCode<C>::NIBBLES)
        return p_decode<C>(p_word(raw[0], sub / 2), 4 * (2 * (sub % 2) + r), scale, bias, p_high<C>(high, h, sub, r, 4));
    return p_decode<C>(p_word(raw[sub / 4], sub % 4), 8 * r, scale, bias);
}

// A lane's high bits of a chunk of codes `w`, if its codes have any.
template <int C>
__device__ __forceinline__ int4 p_load_high(const int4* w, int lane) {
    w += PCode<C>::HIGH_AT;
    if (PCode<C>::HIGH == 2) return w[lane];
    if (PCode<C>::HIGH == 0) return make_int4(0, 0, 0, 0);
    const uint2 two = reinterpret_cast<const uint2*>(w)[lane];
    return make_int4(static_cast<int>(two.x), static_cast<int>(two.y), 0, 0);
}

// A byte that is a scale or a min, less its f16: an integer made a float by
// an f16's mantissa, as a code is (`p_decode`); NVFP4's an fp8, over 2^8.
template <int C>
__device__ __forceinline__ __half2 p_k_byte(unsigned int b) {
    if (C == P_F4) return as_half2(b * 0x00800080u);
    return __hsub2(as_half2(b * 0x00010001u | 0x64006400u),
                   as_half2(C == P_K6 ? 0x64806480u : 0x64006400u));  // Q6_K's have a sign: 128 more
}

// Byte `which` of output tile j's two in `bytes`, times its f16 in `wide`: twice.
template <int C>
__device__ __forceinline__ __half2 p_k_product(const int4& bytes, const int4& wide, int j, int which) {
    return __hmul2(p_k_byte<C>(p_word(bytes, j / 2) >> (16 * (j % 2) + 8 * which) & 0xFFu), p_both(wide, j));
}

// One chunk's codes, scales and biases, in flight or held by a lane.
template <int C>
struct PChunk {
    int4 raw[2 * PCode<C>::LOADS];
    int4 high;
    int4 scale;
    int4 bias;
    int4 mins;  // of 256 inputs (K4, K5)
    // The scale of half chunk h for output tile j, and what is added to it.
    __device__ __forceinline__ __half2 scale_of(int h, int j) const {
        if (PCode<C>::K) return p_k_product<C>(scale, bias, j, PCode<C>::TWO ? h : 0);
        return p_both(PCode<C>::HALVES && h == 1 ? bias : scale, j);
    }
    __device__ __forceinline__ __half2 bias_of(int j) const {
        if (PCode<C>::K && !PCode<C>::TWO) return p_k_product<C>(scale, mins, j, 1);
        // 1024 + the zero, as `p_decode` wants it.
        if (PCode<C>::ZEROS) return as_half2((p_word(bias, j / 4) >> (8 * (j % 4)) & 0xFFu) * 0x00010001u | 0x64006400u);
        return p_both(PCode<C>::BIAS ? bias : scale, j);
    }
    __device__ __forceinline__ void fetch_scales(const PMat& m, int tile, int chunk, int lane) {
        const size_t g = (static_cast<size_t>(tile) * m.groups + chunk * P_CHUNK / m.group) * 8 + lane / 4;
        scale = m.scales[g];
        if (PCode<C>::K) {
            const size_t at = (static_cast<size_t>(tile) * (m.groups / 8) + chunk / 8) * 8 * PCode<C>::K_WIDE + lane / 4;
            bias = m.bias[at];
            if (!PCode<C>::TWO) mins = m.bias[at + 8];
        } else if (PCode<C>::ZEROS) {
            const uint2 zeros = reinterpret_cast<const uint2*>(m.bias)[g];
            bias = make_int4(static_cast<int>(zeros.x), static_cast<int>(zeros.y), 0, 0);
        } else if (PCode<C>::BIAS) {
            bias = m.bias[g];
        }
    }
    __device__ __forceinline__ void fetch(const PMat& m, int chunks, int tile, int chunk, int lane) {
        const int4* w = m.codes + (static_cast<size_t>(tile) * chunks + chunk) * PCode<C>::CHUNK;
#pragma unroll
        for (int j = 0; j < 2 * PCode<C>::LOADS; ++j) raw[j] = w[j * WARP + lane];
        high = p_load_high<C>(w, lane);
        fetch_scales(m, tile, chunk, lane);
    }
};

// The body of `matmul_p_kernel` and of the experts' kernel: a block's tiles
// of outputs from `tile0`, its rows from `r0`.
template <int C, int MT, int NW, int KW>
__device__ __forceinline__ void p_many(const PMat& m, const __half* __restrict__ x, float* __restrict__ out, int rows,
                                       int cols, int outs, int stride, int tile0, int r0) {
    constexpr int BM = 16 * MT;
    constexpr int A_HALVES = BM * P_LD;         // a team's activations for a chunk
    constexpr int A_LOADS = 2 * MT / NW;        // 16-byte loads of them a lane
    constexpr int SUMS = KW > 1 ? NW * WARP * (P_OUTS / 8) : 0;  // float4: a team's sums for 16 rows
    constexpr int STAGED = KW * A_HALVES * 2;
    static_assert(A_LOADS > 0, "more tiles than activations to load");
    __shared__ __align__(16) unsigned char smem[STAGED > SUMS * 16 ? STAGED : SUMS * 16];

    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int team = warp / NW;  // its share of the inputs
    const int member = threadIdx.x % (NW * WARP);
    const int own = tile0 + warp % NW;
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
                const __half2 scale = now.scale_of(h, j), bias = now.bias_of(j);
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    w[j][r] = p_weights<C>(now.raw, now.high, h, j, r, scale, bias);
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
            float* to = out + static_cast<size_t>(r) * stride + own * P_OUTS + 2 * (lane % 4) + e % 2;
            const int left = outs - (own * P_OUTS + 2 * (lane % 4) + e % 2);
#pragma unroll
            for (int j = 0; j < P_OUTS / 8; ++j)
                if (8 * j < left) to[8 * j] = acc[i][j][e];
        }
}

template <int C, int MT, int NW, int KW>
__global__ void __launch_bounds__(NW * KW * WARP)
    matmul_p_kernel(PMat m, const __half* __restrict__ x, float* __restrict__ out, int rows, int cols, int outs,
                    int stride) {
    p_many<C, MT, NW, KW>(m, x, out, rows, cols, outs, stride, blockIdx.y * NW, blockIdx.x * 16 * MT);
}

// Register r of output tile `sub` in half chunk h: two codes as the f16s that count from
// BASE, 64 + n in 4 bits and 1024 + n in 8, whose mantissas hold n where some
// of the codes already are; fp8 as its value over 2^8. `base` is BASE in a
// register (see the kernel).
template <int C>
struct PCount {
    static constexpr bool NIBBLES = PCode<C>::NIBBLES;
    static constexpr unsigned int BASE = NIBBLES ? 0x54005400u : 0x64006400u;
    static constexpr bool MIN = C == P_U4MIN || C == P_U5MIN || C == P_U8MIN || C == P_K4 || C == P_K5;  // `bias` is added
    // What a code of weight 0 counts, less `bias` (1024 + zero) where it has one.
    static constexpr float ZERO = C == P_U4 ? 64.0f - 1024.0f : C == P_U8 ? 0.0f
                                : C == P_U4EIGHT ? 64.0f + 8.0f : C == P_U4MIN || C == P_U5MIN || C == P_K4 || C == P_K5 ? 64.0f : C == P_U8MIN ? 1024.0f : 1024.0f + 128.0f;
};
template <int C>
__device__ __forceinline__ unsigned int p_counts(const int4* raw, const int4& high, int h, int sub, int r, unsigned int base) {
    raw += h * PCode<C>::LOADS;
    if (PCount<C>::NIBBLES) {
        const unsigned int w = p_word(raw[0], sub / 2);
        const int at = 4 * (2 * (sub % 2) + r);  // to bits 4-7
        if (PCode<C>::TABLE) return p_named<C>(w >> at);
        return ((at == 0 ? w << 4 : w >> (at - 4 & 31)) & 0x00F000F0u) | base | p_high<C>(high, h, sub, r, 8);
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
                                      int cols, int outs, int stride, int tile0) {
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
    int4 x_next, raw_next[LOADS], high_next;
    auto fetch = [&](int step) {
        const int chunk = (step / RUN * KW + team) * RUN + step % RUN;
        const bool real = chunk < chunks;
        if (loads_x)
            x_next = real && lane / 4 < rows
                         ? *reinterpret_cast<const int4*>(x + static_cast<size_t>(lane / 4) * cols + chunk * P_CHUNK + 8 * (lane % 4))
                         : make_int4(0, 0, 0, 0);
        const int4* w = m.codes + (static_cast<size_t>(tile) * chunks + (real ? chunk : 0)) * PCode<C>::CHUNK;
#pragma unroll
        for (int j = 0; j < LOADS; ++j) raw_next[j] = w[j * WARP + lane];
        high_next = p_load_high<C>(w, lane);
    };
    fetch(0);
    for (int step = 0; step < steps; step += RUN) {
        const int first = (step / RUN * KW + team) * RUN;
        PChunk<C> of;  // its scales alone
        of.fetch_scales(m, tile, first < chunks ? first : 0, lane);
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
            const int4 high = high_next;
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
                    const unsigned int a[4] = {
                        p_counts<C>(raw, high, h, 2 * j, 0, base), p_counts<C>(raw, high, h, 2 * j + 1, 0, base),
                        p_counts<C>(raw, high, h, 2 * j, 1, base), p_counts<C>(raw, high, h, 2 * j + 1, 1, base)};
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
                const float s = __half2float(__low2half(of.scale_of(0, 2 * j + up)));
                float shift = 0.0f;  // what Σ x is multiplied by
                if (!PCode<C>::FLOATS) {
                    const float z = PCode<C>::BIAS ? __half2float(__low2half(of.bias_of(2 * j + up))) : 0.0f;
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
            if (o < outs) out[static_cast<size_t>(r) * stride + o] = acc[j / 2][2 * (j % 2) + e];
        }
    }
}

template <int C, int RUN, int NW, int KW>
__global__ void __launch_bounds__(NW * KW * WARP)
    matmul_p_few_kernel(PMat m, const __half* __restrict__ x, float* __restrict__ out, int rows, int cols, int outs,
                        int stride) {
    p_few<C, RUN, NW, KW>(m, x, out, rows, cols, outs, stride, blockIdx.x * NW);
}

// Up to R rows (4 at most) by f16 weights, with f32 activations and no tensor
// cores: a sequence decoding is bound by reading the weights, and keeps its
// digits. A warp has F16_OUTS outputs to itself and reads F16_RUN loads of 512
// bytes of each in a run.
constexpr int F16_OUTS = 4;
constexpr int F16_RUN = 4;
constexpr int F16_WARPS = 4;

template <int R>
__global__ void __launch_bounds__(F16_WARPS * WARP)
    matmul_f16_few_kernel(const __half* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows,
                          int cols, int outs, int stride) {
    const int lane = threadIdx.x % WARP;
    const int o0 = (blockIdx.x * F16_WARPS + threadIdx.x / WARP) * F16_OUTS;
    if (o0 >= outs) return;  // rows are padded to a tile: the warp's others are there
    float acc[R][F16_OUTS];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < F16_OUTS; ++j) acc[r][j] = 0.0f;
    for (int at = 8 * lane; at < cols; at += 8 * WARP * F16_RUN) {
        int4 raw[F16_OUTS][F16_RUN];
#pragma unroll
        for (int j = 0; j < F16_OUTS; ++j)
#pragma unroll
            for (int u = 0; u < F16_RUN; ++u) {
                const int i = at + 8 * WARP * u;
                raw[j][u] = i < cols ? __ldg(reinterpret_cast<const int4*>(w + static_cast<size_t>(o0 + j) * cols + i))
                                     : make_int4(0, 0, 0, 0);
            }
#pragma unroll
        for (int u = 0; u < F16_RUN; ++u) {
            const int i = at + 8 * WARP * u;
            if (i >= cols) break;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                // Rows past `rows` (R rounds up) read row 0 again; never written.
                const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(r < rows ? r : 0) * cols + i);
                const float4 x0 = __ldg(xr), x1 = __ldg(xr + 1);
#pragma unroll
                for (int j = 0; j < F16_OUTS; ++j) {
                    const float2 w0 = __half22float2(as_half2(p_word(raw[j][u], 0)));
                    const float2 w1 = __half22float2(as_half2(p_word(raw[j][u], 1)));
                    const float2 w2 = __half22float2(as_half2(p_word(raw[j][u], 2)));
                    const float2 w3 = __half22float2(as_half2(p_word(raw[j][u], 3)));
                    acc[r][j] += w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w + w2.x * x1.x + w2.y * x1.y +
                                 w3.x * x1.z + w3.y * x1.w;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < F16_OUTS; ++j) {
            float s = acc[r][j];
#pragma unroll
            for (int d = 1; d < WARP; d *= 2) s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
            if (lane == r * F16_OUTS + j && r < rows && o0 + j < outs) out[static_cast<size_t>(r) * stride + o0 + j] = s;
        }
}

// Up to 16 MT rows by f16 weights on the tensor cores. A warp has 8 T outputs
// to itself and takes RUN inputs of them a step, 2 RUN bytes of each in a run,
// through shared memory, where `ldmatrix` makes the operand of them; the NW
// warps of a block share the activations.
template <int MT, int NW, int T, int RUN>
__device__ __forceinline__ void f16_rows(const __half* __restrict__ w, const __half* __restrict__ x,
                                         float* __restrict__ out, int rows, int cols, int outs, int stride, int first,
                                         int r0) {
    constexpr int LD = RUN + 8;  // halves between rows in shared memory: banks spread
    constexpr int ROW = RUN / 8;  // 16-byte loads of a row's run
    constexpr int W_LOADS = 8 * T * ROW / WARP;
    constexpr int A_LOADS = (16 * MT * ROW + NW * WARP - 1) / (NW * WARP);
    static_assert(T % 2 == 0 && 8 * T * ROW % WARP == 0, "whole loads for every lane");
    __shared__ __align__(16) __half xs[16 * MT * LD];
    __shared__ __align__(16) __half staged[NW][8 * T * LD];
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    __half* ws = staged[warp];
    const int o0 = first + warp * 8 * T;
    const int own = o0 < outs ? o0 : 0;  // past the last: works on the first, writes nothing

    float acc[MT][T][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    int4 a_next[A_LOADS], w_next[W_LOADS];
    auto fetch = [&](int at) {
#pragma unroll
        for (int j = 0; j < A_LOADS; ++j) {
            const int i = threadIdx.x + NW * WARP * j;
            const int r = r0 + i / ROW, k = at + 8 * (i % ROW);
            a_next[j] = i < 16 * MT * ROW && r < rows && k < cols
                            ? *reinterpret_cast<const int4*>(x + static_cast<size_t>(r) * cols + k)
                            : make_int4(0, 0, 0, 0);
        }
#pragma unroll
        for (int j = 0; j < W_LOADS; ++j) {
            const int i = lane + WARP * j, k = at + 8 * (i % ROW);
            w_next[j] = k < cols ? *reinterpret_cast<const int4*>(w + static_cast<size_t>(own + i / ROW) * cols + k)
                                 : make_int4(0, 0, 0, 0);
        }
    };
    fetch(0);
    for (int at = 0; at < cols; at += RUN) {
#pragma unroll
        for (int j = 0; j < A_LOADS; ++j) {
            const int i = threadIdx.x + NW * WARP * j;
            if (i < 16 * MT * ROW) *reinterpret_cast<int4*>(xs + i / ROW * LD + 8 * (i % ROW)) = a_next[j];
        }
#pragma unroll
        for (int j = 0; j < W_LOADS; ++j) {
            const int i = lane + WARP * j;
            *reinterpret_cast<int4*>(ws + i / ROW * LD + 8 * (i % ROW)) = w_next[j];
        }
        __syncthreads();
        if (at + RUN < cols) fetch(at + RUN);
#pragma unroll
        for (int h = 0; h < RUN / 16; ++h) {
            __half2 b[T][2];
            // The four matrices of a load: output tile j, inputs 0-7 and 8-15, then j + 1.
#pragma unroll
            for (int j = 0; j < T; j += 2) {
                unsigned int t[4];
                p_load_a(t, ws + (8 * (j + lane / 16) + lane % 8) * LD + 16 * h + 8 * (lane / 8 % 2));
#pragma unroll
                for (int k = 0; k < 4; ++k) b[j + k / 2][k % 2] = as_half2(t[k]);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                unsigned int a[4];
                p_load_a(a, xs + (16 * i + lane % 16) * LD + 16 * h + 8 * (lane / 16));
#pragma unroll
                for (int j = 0; j < T; ++j) p_mma(a, b[j][0], b[j][1], acc[i][j]);
            }
        }
        __syncthreads();
    }
    if (o0 >= outs) return;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = r0 + 16 * i + lane / 4 + 8 * (e / 2);
            if (r >= rows) continue;
            const int o = o0 + 2 * (lane % 4) + e % 2;
#pragma unroll
            for (int j = 0; j < T; ++j)
                if (o + 8 * j < outs) out[static_cast<size_t>(r) * stride + o + 8 * j] = acc[i][j][e];
        }
}

template <int MT, int NW, int T, int RUN>
__global__ void __launch_bounds__(NW * WARP)
    matmul_f16_rows_kernel(const __half* __restrict__ w, const __half* __restrict__ x, float* __restrict__ out, int rows,
                           int cols, int outs, int stride) {
    f16_rows<MT, NW, T, RUN>(w, x, out, rows, cols, outs, stride, blockIdx.y * NW * 8 * T, blockIdx.x * 16 * MT);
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
                const __half2 scale = now.scale_of(h, j), bias = now.bias_of(j);
                // Outputs 8 j + lane / 4, inputs 2 (lane % 4) and + 1, then + 8.
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    *reinterpret_cast<__half2*>(&s[8 * j + lane / 4][P_CHUNK / 2 * h + 8 * r + 2 * (lane % 4)]) =
                        p_weights<C>(now.raw, now.high, h, j, r, scale, bias);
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

// Row ids[b] of quantized weights as floats, a row a block: an embedding
// table is read so, and by the output layer as any matrix. Four lanes of a
// warp hold what a row has of a chunk; the others rest.
constexpr int LOOKUP_WARPS = 4;

template <int C>
__global__ void __launch_bounds__(LOOKUP_WARPS * WARP)
    lookup_kernel(PMat m, const unsigned int* __restrict__ ids, float* __restrict__ out, int cols) {
    constexpr int LOADS = PCode<C>::LOADS, HIGH = PCode<C>::HIGH;
    const int lane = threadIdx.x % WARP;
    const int id = static_cast<int>(ids[blockIdx.x]);
    const int sub = id % P_OUTS / 8;
    if (lane / 4 != id % 8) return;
    const int chunks = cols / P_CHUNK;
    const int tile = id / P_OUTS;
    // Of each load of 16 bytes, the word with this row's codes.
    const int load = PCode<C>::NIBBLES ? 0 : sub / 4;
    const int word = PCode<C>::NIBBLES ? sub / 2 : sub % 4;
    const int at = PCode<C>::NIBBLES ? 8 * (sub % 2) : 0;
    float* row = out + static_cast<size_t>(blockIdx.x) * cols;
    auto both = [&](const int4* table, size_t g) {
        const unsigned int h = reinterpret_cast<const unsigned short*>(table + g)[sub];
        return as_half2(h | (h << 16));
    };
    for (int chunk = threadIdx.x / WARP; chunk < chunks; chunk += LOOKUP_WARPS) {
        const int4* codes = m.codes + (static_cast<size_t>(tile) * chunks + chunk) * PCode<C>::CHUNK;
        const size_t g = (static_cast<size_t>(tile) * m.groups + chunk * P_CHUNK / m.group) * 8 + lane / 4;
        const size_t wide = (static_cast<size_t>(tile) * (m.groups / 8) + chunk / 8) * 8 * PCode<C>::K_WIDE + lane / 4;
        for (int h = 0; h < 2; ++h) {
            __half2 scale, bias;
            if (PCode<C>::K) {
                const unsigned int two = reinterpret_cast<const unsigned short*>(m.scales + g)[sub];
                auto times = [&](int which, size_t at) {
                    return __hmul2(p_k_byte<C>(two >> (8 * which) & 0xFFu), both(m.bias, at));
                };
                scale = times(PCode<C>::TWO ? h : 0, wide);
                bias = PCode<C>::TWO ? scale : times(1, wide + 8);
            } else {
                scale = both(PCode<C>::HALVES && h == 1 ? m.bias : m.scales, g);
                bias = PCode<C>::ZEROS ? as_half2(reinterpret_cast<const unsigned char*>(m.bias)[8 * g + sub] * 0x00010001u | 0x64006400u)
                       : PCode<C>::BIAS ? both(m.bias, g)
                                        : scale;
            }
            const unsigned int w = reinterpret_cast<const unsigned int*>(codes + (h * LOADS + load) * WARP + lane)[word];
            // And the word of high bits, where there are any.
            const unsigned int more =
                HIGH == 0 ? 0
                          : reinterpret_cast<const unsigned int*>(codes + PCode<C>::HIGH_AT)[2 * HIGH * lane + HIGH * h + (HIGH == 2 ? sub / 4 : 0)];
            for (int r = 0; r < 2; ++r)
                *reinterpret_cast<float2*>(row + chunk * P_CHUNK + P_CHUNK / 2 * h + 8 * r + 2 * (lane % 4)) =
                    __half22float2(p_decode<C>(w, at + (PCode<C>::NIBBLES ? 4 : 8) * r, scale, bias,
                                               (more >> (HIGH == 2 ? 2 * ((2 * sub + r) % 8) : 2 * sub + r) & ((1u << HIGH) - 1) * 0x00010001u) << 4));
        }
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
    if constexpr (C == P_F16)  // a tile of outputs is 4 warps of 16
        f16_rows<1, KW, P_OUTS / 8 / KW, 256>(reinterpret_cast<const __half*>(w), x, out, t.count, cols, outs,
                                              outs, blockIdx.x * P_OUTS, 0);
    else if constexpr (PCode<C>::HALVES)
        p_many<C, 1, 1, KW>(m, x, out, t.count, cols, outs, outs, blockIdx.x, 0);
    else
        p_few<C, RUN, 1, KW>(m, x, out, t.count, cols, outs, outs, blockIdx.x);
}

template <int C, int MT, int NW, int KW>
void launch_shape(const PMat& m, const __half* x, float* out, int rows, int cols, int outs, int stride) {
    // Blocks start in order of x: those that read the same weights run side
    // by side and find them in the L2 cache. The other way round, a matrix
    // larger than the cache is read from memory once for every 16 MT rows
    // (22016 x 2048 f16 weights for 256 rows: 4 times 90 MB, 1.3 of 1.6 ms).
    const dim3 blocks((rows + 16 * MT - 1) / (16 * MT), (m.tiles + NW - 1) / NW);
    matmul_p_kernel<C, MT, NW, KW><<<blocks, NW * KW * WARP, 0, g_stream>>>(m, x, out, rows, cols, outs, stride);
}

template <int C, int NW, int KW>
void launch_few(const PMat& m, const __half* x, float* out, int rows, int cols, int outs, int stride) {
    const int blocks = (m.tiles + NW - 1) / NW;
    if (m.groups == 1 || m.group % (4 * P_CHUNK) == 0)
        matmul_p_few_kernel<C, 4, NW, KW><<<blocks, NW * KW * WARP, 0, g_stream>>>(m, x, out, rows, cols, outs, stride);
    else
        matmul_p_few_kernel<C, 1, NW, KW><<<blocks, NW * KW * WARP, 0, g_stream>>>(m, x, out, rows, cols, outs, stride);
}

template <int R>
void launch_f16_few(const __half* w, const float* x, float* out, int rows, int cols, int outs, int stride) {
    constexpr int OUTS = F16_WARPS * F16_OUTS;
    matmul_f16_few_kernel<R><<<(outs + OUTS - 1) / OUTS, F16_WARPS * WARP, 0, g_stream>>>(w, x, out, rows, cols, outs, stride);
}

template <int MT, int NW, int T, int RUN>
void launch_f16_rows(const __half* w, const __half* x, float* out, int rows, int cols, int outs, int stride) {
    constexpr int OUTS = NW * 8 * T;
    // Blocks that read the same weights run side by side, as in `launch_shape`.
    const dim3 blocks((rows + 16 * MT - 1) / (16 * MT), (outs + OUTS - 1) / OUTS);
    matmul_f16_rows_kernel<MT, NW, T, RUN><<<blocks, NW * WARP, 0, g_stream>>>(w, x, out, rows, cols, outs, stride);
}

// Rows from which cuBLAS, which reuses the weights it reads for more rows,
// earns the time to unpack them (a prompt's chunk, not decoding).
constexpr int P_BLAS_ROWS = 1024;
constexpr int P_F16_BLAS_ROWS = 33;  // nothing to unpack, and one call for the whole matrix

// Whether 33 to 64 rows by f16 weights go through `matmul_f16_rows_kernel`
// all the same: a step reads each of a model's matrices from memory once, and
// there the kernel is 5 to 10% faster than cuBLAS on an L4. (Timed again and
// again, a matrix that fits the L2 cache says otherwise.) On a T4 the largest,
// an output layer's, stay with cuBLAS, 15 to 20% faster there.
bool f16_rows_beat_blas(int rows, size_t bytes) {
    static const int major = [] {
        int device = 0, v = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return 0;
        return cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess ? v : 0;
    }();
    constexpr size_t MB = 1 << 20;
    return rows <= 64 && (major >= 8 || bytes <= 256 * MB);
}
constexpr int P_BLAS_COLS = 1 << 17;

template <int C>
int matmul_p_blas(const PMat& m, const __half* xh, const Outputs& out, int rows, int cols, int outs, int stride) {
    size_t chunk = 0;
    __half* plain = nullptr;
    int e = plain_weights(cols, outs, &chunk, &plain);
    if (e != 0) return e;
    for (int o0 = 0; o0 < outs; o0 += static_cast<int>(chunk)) {
        const int some = min(static_cast<int>(chunk), outs - o0);
        unpack_kernel<C><<<(some + P_OUTS - 1) / P_OUTS, UNPACK_WARPS * WARP, 0, g_stream>>>(m, plain, cols, outs,
                                                                                            o0 / P_OUTS);
        e = launch_status();
        if (e == 0) e = gemm_halves(plain, xh, out, o0, rows, cols, some, stride);
        if (e != 0) return e;
    }
    return 0;
}

int matmul_f16(const __half* w, const Inputs& x, const Outputs& to, int rows, int cols, int outs, int stride) {
    const size_t bytes = static_cast<size_t>(outs) * cols * sizeof(__half);
    const bool by_blas = rows >= P_F16_BLAS_ROWS && cols <= P_BLAS_COLS && !f16_rows_beat_blas(rows, bytes);
    if ((to.half && !by_blas) || (rows <= 4 && x.half)) return cudaErrorInvalidValue;
    float* out = to.floats();
    if (rows <= 4) {
        if (rows == 1) launch_f16_few<1>(w, x.floats(), out, rows, cols, outs, stride);
        else if (rows == 2) launch_f16_few<2>(w, x.floats(), out, rows, cols, outs, stride);
        else launch_f16_few<4>(w, x.floats(), out, rows, cols, outs, stride);
        return launch_status();
    }
    const __half* xh = nullptr;
    const int e = half_activations(x, rows, cols, &xh);
    if (e != 0) return e;
    if (by_blas) return gemm_halves(w, xh, to, 0, rows, cols, outs, stride);
    if (rows <= 16) launch_f16_rows<1, 4, 2, 256>(w, xh, out, rows, cols, outs, stride);
    else if (rows <= 32) launch_f16_rows<2, 2, 4, 128>(w, xh, out, rows, cols, outs, stride);
    else if (rows <= 48) launch_f16_rows<3, 4, 2, 128>(w, xh, out, rows, cols, outs, stride);
    else launch_f16_rows<4, 4, 2, 128>(w, xh, out, rows, cols, outs, stride);
    return launch_status();
}

template <int C>
int matmul_p(const PMat& m, const Inputs& x, const Outputs& to, int rows, int cols, int outs, int stride) {
    // Rows so wide that not one tile of them fits stay with the kernels here.
    const bool by_blas = rows >= P_BLAS_ROWS && cols <= P_BLAS_COLS && std::getenv("ATL_NO_BLAS") == nullptr;
    if (to.half && !by_blas) return cudaErrorInvalidValue;
    float* out = to.floats();
    const __half* xh = nullptr;
    const int e = half_activations(x, rows, cols, &xh);
    if (e != 0) return e;
    if (by_blas) return matmul_p_blas<C>(m, xh, to, rows, cols, outs, stride);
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
    // Q6_K, Q3_K, IQ2 and NVFP4 have two scales a chunk: the general kernel reads those.
    if constexpr (!PCode<C>::HALVES) {
        if (rows <= 8) {
            launch_few<C, 1, 4>(m, xh, out, rows, cols, outs, stride);
            return launch_status();
        }
    }
    if (rows <= 16) {
        launch_shape<C, 1, 1, 4>(m, xh, out, rows, cols, outs, stride);
    } else if (tall && wide) {
        launch_shape<C, 4, 4, 1>(m, xh, out, rows, cols, outs, stride);
    } else if (tall && fills((m.tiles + 1) / 2 * by64)) {
        launch_shape<C, 4, 2, 2>(m, xh, out, rows, cols, outs, stride);
    } else if (wide) {
        launch_shape<C, 2, 4, 1>(m, xh, out, rows, cols, outs, stride);
    } else if (fills((m.tiles + 1) / 2 * by32)) {
        launch_shape<C, 2, 2, 2>(m, xh, out, rows, cols, outs, stride);
    } else {
        launch_shape<C, 2, 1, 4>(m, xh, out, rows, cols, outs, stride);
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
        case P_K6: return matmul_p_experts<P_K6>(m, e, n_tiles, x, out, cols, outs);
        case P_U8MIN: return matmul_p_experts<P_U8MIN>(m, e, n_tiles, x, out, cols, outs);
        case P_U4HALVES: return matmul_p_experts<P_U4HALVES>(m, e, n_tiles, x, out, cols, outs);
        case P_U4EIGHT: return matmul_p_experts<P_U4EIGHT>(m, e, n_tiles, x, out, cols, outs);
        case P_F4HALVES: return matmul_p_experts<P_F4HALVES>(m, e, n_tiles, x, out, cols, outs);
        case P_IQ4: return matmul_p_experts<P_IQ4>(m, e, n_tiles, x, out, cols, outs);
        case P_IQ3: return matmul_p_experts<P_IQ3>(m, e, n_tiles, x, out, cols, outs);
        case P_IQ2: return matmul_p_experts<P_IQ2>(m, e, n_tiles, x, out, cols, outs);
        case P_U5MIN: return matmul_p_experts<P_U5MIN>(m, e, n_tiles, x, out, cols, outs);
        case P_K4: return matmul_p_experts<P_K4>(m, e, n_tiles, x, out, cols, outs);
        case P_K5: return matmul_p_experts<P_K5>(m, e, n_tiles, x, out, cols, outs);
        case P_F4: return matmul_p_experts<P_F4>(m, e, n_tiles, x, out, cols, outs);
        default: return cudaErrorNotSupported;
    }
}

int atl_gather_rows_p(int code, const void* codes, const void* scales, const void* bias, int group, int cols,
                      int outs, const unsigned int* ids, int rows, float* out) {
    if (rows == 0) return 0;
    if (group <= 0 || group % P_CHUNK != 0 || cols % P_CHUNK != 0) return cudaErrorInvalidValue;
    const PMat m{static_cast<const int4*>(codes), static_cast<const int4*>(scales), static_cast<const int4*>(bias),
                 group, (cols + group - 1) / group, (outs + P_OUTS - 1) / P_OUTS};
#define LOOKUP_CASE(C)                                                                        \
    case C:                                                                                   \
        lookup_kernel<C><<<rows, LOOKUP_WARPS * WARP, 0, g_stream>>>(m, ids, out, cols);       \
        return launch_status();
    switch (code) {
        LOOKUP_CASE(P_U4)
        LOOKUP_CASE(P_U8)
        LOOKUP_CASE(P_I8)
        LOOKUP_CASE(P_F8)
        LOOKUP_CASE(P_U4MIN)
        LOOKUP_CASE(P_K6)
        LOOKUP_CASE(P_U8MIN)
        LOOKUP_CASE(P_U4HALVES)
        LOOKUP_CASE(P_U4EIGHT)
        LOOKUP_CASE(P_F4HALVES)
        LOOKUP_CASE(P_IQ4)
        LOOKUP_CASE(P_IQ3)
        LOOKUP_CASE(P_IQ2)
        LOOKUP_CASE(P_U5MIN)
        LOOKUP_CASE(P_K4)
        LOOKUP_CASE(P_K5)
        LOOKUP_CASE(P_F4)
        default: return cudaErrorNotSupported;
    }
#undef LOOKUP_CASE
}

int atl_matmul_p(int code, const void* codes, const void* scales, const void* bias, int group, const void* x,
                 int x_half, void* out, int out_half, int rows, int cols, int outs, int stride) {
    if (rows == 0 || outs == 0) return 0;
    if (stride < outs) return cudaErrorInvalidValue;
    if (group <= 0 || group % P_CHUNK != 0 || cols % P_CHUNK != 0) return cudaErrorInvalidValue;
    const PMat m{static_cast<const int4*>(codes), static_cast<const int4*>(scales), static_cast<const int4*>(bias),
                 group, (cols + group - 1) / group, (outs + P_OUTS - 1) / P_OUTS};
    const Inputs in{x, x_half != 0};
    const Outputs to{out, out_half != 0};
    switch (code) {
        case P_U4: return matmul_p<P_U4>(m, in, to, rows, cols, outs, stride);
        case P_U8: return matmul_p<P_U8>(m, in, to, rows, cols, outs, stride);
        case P_I8: return matmul_p<P_I8>(m, in, to, rows, cols, outs, stride);
        case P_F8: return matmul_p<P_F8>(m, in, to, rows, cols, outs, stride);
        case P_U4MIN: return matmul_p<P_U4MIN>(m, in, to, rows, cols, outs, stride);
        case P_K6: return matmul_p<P_K6>(m, in, to, rows, cols, outs, stride);
        case P_U8MIN: return matmul_p<P_U8MIN>(m, in, to, rows, cols, outs, stride);
        case P_U4HALVES: return matmul_p<P_U4HALVES>(m, in, to, rows, cols, outs, stride);
        case P_U4EIGHT: return matmul_p<P_U4EIGHT>(m, in, to, rows, cols, outs, stride);
        case P_F4HALVES: return matmul_p<P_F4HALVES>(m, in, to, rows, cols, outs, stride);
        case P_IQ4: return matmul_p<P_IQ4>(m, in, to, rows, cols, outs, stride);
        case P_IQ3: return matmul_p<P_IQ3>(m, in, to, rows, cols, outs, stride);
        case P_IQ2: return matmul_p<P_IQ2>(m, in, to, rows, cols, outs, stride);
        case P_U5MIN: return matmul_p<P_U5MIN>(m, in, to, rows, cols, outs, stride);
        case P_K4: return matmul_p<P_K4>(m, in, to, rows, cols, outs, stride);
        case P_K5: return matmul_p<P_K5>(m, in, to, rows, cols, outs, stride);
        case P_F4: return matmul_p<P_F4>(m, in, to, rows, cols, outs, stride);
        case P_F16: return matmul_f16(reinterpret_cast<const __half*>(m.codes), in, to, rows, cols, outs, stride);
        default: return cudaErrorNotSupported;
    }
}
