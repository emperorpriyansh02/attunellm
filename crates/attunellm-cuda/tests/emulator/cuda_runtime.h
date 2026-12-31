// Enough of CUDA to run attention.cu, packed.cu and others on a CPU (tests/emulated.rs): a block's
// threads take turns, each until it waits for its warp or its block. Blocks
// run one after another, so races between blocks do not show. What shared
// memory holds when a block starts is not a number, as on a GPU it may be.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <functional>
#include <type_traits>
#include <utility>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
#define __shared__ static
#define __constant__ static
inline float rsqrtf(float v) { return 1.0f / sqrtf(v); }
using std::max;
using std::min;

struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(2) char2 { signed char x, y; };
struct alignas(4) char4 { signed char x, y, z, w; };
inline float2 make_float2(float a, float b) { return {a, b}; }
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
inline int4 make_int4(int a, int b, int c, int d) { return {a, b, c, d}; }
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a, b, c, d}; }
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
typedef int cudaStream_t;
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorNotSupported = 801 };
enum { cudaDevAttrComputeCapabilityMajor = 75 };
inline cudaError_t cudaGetDevice(int* d) { return *d = 0, cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, int, int) { return *v = 8, cudaSuccess; }  // an L4
extern int emu_error;
inline int cudaGetLastError() { return std::exchange(emu_error, 0); }

extern dim3 blockIdx, threadIdx, blockDim, gridDim;
extern uint32_t emu_box[32][32][8];  // what a warp's lanes hand each other
[[noreturn]] void emu_fail(const char* why);
void emu_run(dim3 grid, int threads, size_t shared_bytes, const std::function<void()>& body);
void emu_wait(int what);  // 1 for the warp, 2 for the block
inline void __syncthreads() { emu_wait(2); }
inline void __syncwarp() { emu_wait(1); }
inline void __threadfence() {}
template <typename T>
T __ldg(const T* p) { return *p; }
template <typename T>
T emu_from(T v, int lane) {
    static_assert(sizeof(T) == 4);
    const int w = threadIdx.x / 32;
    memcpy(emu_box[w][threadIdx.x % 32], &v, 4);
    emu_wait(1);
    T got;
    memcpy(&got, emu_box[w][lane], 4);
    emu_wait(1);
    return got;
}
template <typename T>
T __shfl_xor_sync(unsigned, T v, int by) { return emu_from(v, static_cast<int>(threadIdx.x % 32) ^ by); }
template <typename T>
T __shfl_down_sync(unsigned, T v, int by) {
    const int lane = threadIdx.x % 32;
    return emu_from(v, lane + by < 32 ? lane + by : lane);
}
template <typename T>
T __shfl_sync(unsigned, T v, int lane) { return emu_from(v, lane & 31); }
inline unsigned atomicAdd(unsigned* p, unsigned v) { return std::exchange(*p, *p + v); }
inline int atomicAdd(int* p, int v) { return std::exchange(*p, *p + v); }
inline unsigned __float_as_uint(float v) { unsigned b; return memcpy(&b, &v, 4), b; }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
// Every lane's answer; a lane that did not come would leave its last word.
inline unsigned __ballot_sync(unsigned, bool yes) {
    const int w = threadIdx.x / 32;
    emu_box[w][threadIdx.x % 32][0] = yes;
    emu_wait(1);
    unsigned all = 0;
    for (int i = 0; i < 32; ++i) all |= emu_box[w][i][0] << i;
    emu_wait(1);
    return all;
}
inline unsigned __byte_perm(unsigned a, unsigned b, unsigned s) {
    const uint64_t v = static_cast<uint64_t>(b) << 32 | a;
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (v >> (8 * (s >> (4 * i) & 7)) & 255) << (8 * i);
    return r;
}
