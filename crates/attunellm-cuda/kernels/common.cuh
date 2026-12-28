// Helpers shared by the kernels: block size, launch status and reductions.

#ifndef ATTUNELLM_COMMON_CUH
#define ATTUNELLM_COMMON_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "attunellm.h"

// Every kernel and copy runs on this one stream (created by atl_init), so a
// whole step can be recorded as a CUDA graph and replayed. Before atl_init it
// is 0, the default stream.
extern cudaStream_t g_stream;

// The device's streaming multiprocessors, read in atl_init.
extern int g_sms;

// Zeroed counters for the flash-decode kernel's merge (one per row and KV
// head), allocated once in atl_init: their address never changes, so CUDA
// graphs may hold it.
constexpr size_t FLASH_TICKETS = 1u << 20;
extern unsigned int* g_flash_tickets;

// Reading and writing a value stored as float or half, as float.
__device__ inline float ld(const float* p) { return *p; }
__device__ inline float ld(const __half* p) { return __half2float(*p); }
__device__ inline void st(float* p, float v) { *p = v; }
__device__ inline void st(__half* p, float v) { *p = __float2half_rn(v); }

// An int8 KV cache (kv_int8.cu writes it): each head of a slot is `1 <<
// head_shift` codes times one scale. Read like a pointer to values.
struct Int8Cache {
    signed char* codes;
    float* scales;
    int head_shift;
    size_t at;
    __device__ Int8Cache operator+(size_t n) const { return {codes, scales, head_shift, at + n}; }
};

// What the codes of p's head are times of. Floats and halves are values.
__device__ inline float unit_of(const Int8Cache& p) { return p.scales[p.at >> p.head_shift]; }
__device__ inline float unit_of(const float*) { return 1.0f; }
__device__ inline float unit_of(const __half*) { return 1.0f; }
__device__ inline float ld(const Int8Cache& p) { return p.codes[p.at] * unit_of(p); }

// Values of an int4 cache's head that share a multiplier; must match
// attunellm_core::kv_int8::INT4_GROUP.
constexpr int INT4_GROUP = 16;

// The values of an int4 KV cache, whose keys are an Int8Cache: each head of a
// slot is `1 << head_shift` codes of 4 bits plus 8, two to a byte, the first
// low. Its scales are an f32 and then a multiplier of a byte for each
// INT4_GROUP codes, whole words of them: a value is code * multiplier * f32.
struct Int4Cache {
    unsigned char* codes;
    char* scales;
    int head_shift;
    size_t at;
    __device__ Int4Cache operator+(size_t n) const { return {codes, scales, head_shift, at + n}; }
    __device__ char* scales_of(size_t head) const {
        const int mults = (1 << head_shift) / INT4_GROUP;
        return scales + head * (4 + (mults > 4 ? mults : 4));
    }
    // The multiplier of the group `at` is in.
    __device__ int mult() const {
        const size_t place = at & ((static_cast<size_t>(1) << head_shift) - 1);
        return reinterpret_cast<const signed char*>(scales_of(at >> head_shift) + 4)[place / INT4_GROUP];
    }
};

__device__ inline float unit_of(const Int4Cache& p) {
    return *reinterpret_cast<const float*>(p.scales_of(p.at >> p.head_shift));
}
__device__ inline float ld(const Int4Cache& p) {
    const int code = static_cast<int>((p.codes[p.at >> 1] >> (4 * (p.at & 1))) & 15) - 8;
    return code * p.mult() * unit_of(p);
}

// Threads per block for every kernel: 8 warps.
constexpr int BLOCK = 256;
constexpr int WARP = 32;

// Whether `p` can be read 16 bytes at a time.
__host__ __device__ inline bool on_16_bytes(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

// The status of the kernel just launched: 0, or why it could not start.
inline int launch_status() { return static_cast<int>(cudaGetLastError()); }

// A matmul's activations: floats, or halves already (then never for a kernel
// of a few rows, which reads floats).
struct Inputs {
    const void* at;
    bool half;
    const float* floats() const { return static_cast<const float*>(at); }
};

// Where a matmul writes: floats, or halves (cuBLAS's paths only).
struct Outputs {
    void* at;
    bool half;
    float* floats() const { return static_cast<float*>(at); }
};

// `rows` rows of activations as f16: where they are, or rounded into a
// scratch buffer that the next call reuses (matmul.cu). Returns a status.
int half_activations(const Inputs& x, int rows, int cols, const __half** out);

// For the paths that multiply plain halves by cuBLAS, some output rows at a
// time: how many rows of `cols` weights at once, with room for them that the
// next call reuses; and out[r * stride + o0 + o] = w[o] · x[r] for `outs` of
// them (matmul.cu), `w` being rows of `cols` weights or, with a `band`, columns
// of that many outputs. Both return a status.
int plain_weights(int cols, int outs, size_t* chunk_outs, __half** out);
int gemm_halves(const __half* w, const __half* x, const Outputs& out, size_t o0, int rows, int cols, int outs,
                int stride, int band = 0);

// Room for `n` floats that the next call reuses, and the rows' queries spread
// in place, keys and values stored in cache slot slots[r] from rows of floats,
// the values as int8 or int4 (kv_int8.cu). All return a status.
int int8_cache_scratch(size_t n, float** out);
int store_int8(float* q, const float* k, const float* v, int n_heads, int n_kv_heads, int head_dim,
               const unsigned int* slots, int rows, Int8Cache k_cache, Int8Cache v_cache);
int store_int4(float* q, const float* k, const float* v, int n_heads, int n_kv_heads, int head_dim,
               const unsigned int* slots, int rows, Int8Cache k_cache, Int4Cache v_cache);

inline int log2_of(int head_dim) {
    int shift = 0;
    while ((1 << shift) < head_dim) ++shift;
    return shift;
}

// The int8 or int4 cache at `p` with its scales `scales_at` bytes in.
inline Int8Cache int8_cache(const void* p, size_t scales_at, int head_dim) {
    char* bytes = static_cast<char*>(const_cast<void*>(p));
    return {reinterpret_cast<signed char*>(bytes), reinterpret_cast<float*>(bytes + scales_at), log2_of(head_dim), 0};
}
inline Int4Cache int4_cache(const void* p, size_t scales_at, int head_dim) {
    char* bytes = static_cast<char*>(const_cast<void*>(p));
    return {reinterpret_cast<unsigned char*>(bytes), bytes + scales_at, log2_of(head_dim), 0};
}

// Enough blocks for one thread per value, capped so huge inputs loop instead.
inline int blocks_for(int n) {
    int blocks = (n + BLOCK - 1) / BLOCK;
    return blocks < 1024 ? blocks : 1024;
}

// Sum of `v` across the 32 lanes of a warp; lane 0 holds the result.
// Two neighbouring values as floats (p even-indexed, so 8- or 4-byte aligned).
__device__ inline float2 ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ inline float2 ld2(const __half* p) {
    return __half22float2(*reinterpret_cast<const __half2*>(p));
}
__device__ inline float2 ld2(const Int8Cache& p) {
    const char2 c = *reinterpret_cast<const char2*>(p.codes + p.at);
    const float unit = unit_of(p);
    return make_float2(c.x * unit, c.y * unit);
}
__device__ inline float2 ld2(const Int4Cache& p) {
    const int two = p.codes[p.at >> 1];
    const float step = p.mult() * unit_of(p);
    return make_float2(((two & 15) - 8) * step, ((two >> 4) - 8) * step);
}

__device__ inline float warp_sum(float v) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ inline float warp_max(float v) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}

// Sum and maximum of `v` across the 32 lanes of a warp; every lane gets the result.
__device__ inline float warp_sum_all(float v) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ inline float warp_max_all(float v) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

// Sum of `v` across the whole block; every thread gets the result.
// Every thread of the block must call it.
__device__ inline float block_sum(float v) {
    __shared__ float partial[BLOCK / WARP];
    int lane = threadIdx.x % WARP;
    int warp = threadIdx.x / WARP;
    v = warp_sum(v);
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < BLOCK / WARP ? partial[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) partial[0] = v;
    }
    __syncthreads();
    float total = partial[0];
    __syncthreads();  // `partial` may be reused by the next call
    return total;
}

__device__ inline float block_max(float v) {
    __shared__ float partial[BLOCK / WARP];
    int lane = threadIdx.x % WARP;
    int warp = threadIdx.x / WARP;
    v = warp_max(v);
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < BLOCK / WARP ? partial[lane] : -INFINITY;
        v = warp_max(v);
        if (lane == 0) partial[0] = v;
    }
    __syncthreads();
    float total = partial[0];
    __syncthreads();
    return total;
}

#endif
