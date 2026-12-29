// The halves the kernels use, for the emulator (see cuda_runtime.h).
#pragma once
#include "cuda_runtime.h"

struct __half {
    uint16_t b;
};
struct alignas(4) __half2 {
    __half x, y;
};
inline float h2f(uint16_t b) {
    _Float16 f;
    memcpy(&f, &b, 2);
    return static_cast<float>(f);
}
inline uint16_t f2h(float v) {
    const _Float16 f = static_cast<_Float16>(v);
    uint16_t b;
    memcpy(&b, &f, 2);
    return b;
}
inline float __half2float(__half h) { return h2f(h.b); }
inline __half __float2half_rn(float v) { return {f2h(v)}; }
inline __half2 __float2half2_rn(float v) { return {{f2h(v)}, {f2h(v)}}; }
inline __half2 __floats2half2_rn(float a, float b) { return {{f2h(a)}, {f2h(b)}}; }
inline float2 __half22float2(__half2 h) { return {h2f(h.x.b), h2f(h.y.b)}; }
inline __half2 __hsub2(__half2 a, __half2 b) {
    return __floats2half2_rn(h2f(a.x.b) - h2f(b.x.b), h2f(a.y.b) - h2f(b.y.b));
}
inline __half2 __hmul2(__half2 a, __half2 b) {
    return __floats2half2_rn(h2f(a.x.b) * h2f(b.x.b), h2f(a.y.b) * h2f(b.y.b));
}
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
    // In double, which holds the product and the sum: rounded once.
    auto one = [](__half p, __half q, __half r) {
        const _Float16 v = static_cast<_Float16>(double(h2f(p.b)) * h2f(q.b) + h2f(r.b));
        __half h;
        memcpy(&h, &v, 2);
        return h;
    };
    return {one(a.x, b.x, c.x), one(a.y, b.y, c.y)};
}
inline __half __low2half(__half2 h) { return h.x; }

// The tensor cores' 16 x 8 x 8 product and their loads, a warp together, as
// the PTX manual lays the operands out: of lane l, g = l / 4 and t = l % 4.
inline void emu_mma(float (&d)[4], unsigned a0, unsigned a1, unsigned b) {
    const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l / 4, t = l % 4;
    emu_box[w][l][0] = a0;
    emu_box[w][l][1] = a1;
    emu_box[w][l][2] = b;
    emu_wait(1);
    auto half = [](unsigned v, int i) { return h2f(i % 2 ? v >> 16 : v & 0xffff); };
    for (int i = 0; i < 4; ++i) {
        const int row = g + i / 2 * 8, col = 2 * t + i % 2;
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k)
            sum += half(emu_box[w][row % 8 * 4 + k / 2][row / 8], k) * half(emu_box[w][col * 4 + k / 2][2], k);
        d[i] += sum;
    }
    emu_wait(1);
}
template <int N, bool TRANSPOSED>
void emu_load(unsigned (&r)[4], const __half* row) {
    const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l / 4, t = l % 4;
    if (reinterpret_cast<uintptr_t>(row) % 16 != 0) emu_fail("ldmatrix from an address not on 16 bytes");
    memcpy(emu_box[w][l] + 4, &row, sizeof row);
    emu_wait(1);
    for (int i = 0; i < N; ++i) {
        auto at = [&](int y, int x) {
            const __half* p;
            memcpy(&p, emu_box[w][8 * i + y] + 4, sizeof p);
            return static_cast<unsigned>(p[x].b);
        };
        r[i] = TRANSPOSED ? at(2 * t, g) | at(2 * t + 1, g) << 16 : at(g, 2 * t) | at(g, 2 * t + 1) << 16;
    }
    emu_wait(1);
}
