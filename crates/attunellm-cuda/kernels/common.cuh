// Helpers shared by the kernels: block size, launch status and reductions.

#ifndef ATTUNELLM_COMMON_CUH
#define ATTUNELLM_COMMON_CUH

#include <cuda_runtime.h>
#include <math.h>

#include "attunellm.h"

// Threads per block for every kernel: 8 warps.
constexpr int BLOCK = 256;
constexpr int WARP = 32;

// Slice 4 skeleton: what a launcher returns until it is written. 801 is CUDA's
// "operation not supported". Delete this once every TODO is filled in.
constexpr int ATL_TODO = 801;

// The status of the kernel just launched: 0, or why it could not start.
inline int launch_status() { return static_cast<int>(cudaGetLastError()); }

// Enough blocks for one thread per value, capped so huge inputs loop instead.
inline int blocks_for(int n) {
    int blocks = (n + BLOCK - 1) / BLOCK;
    return blocks < 1024 ? blocks : 1024;
}

// Sum of `v` across the 32 lanes of a warp; lane 0 holds the result.
__device__ inline float warp_sum(float v) {
    // TODO step 7: add (or max) across the 32 lanes with __shfl_down_sync.
    return v;
}

__device__ inline float warp_max(float v) {
    // TODO step 7: add (or max) across the 32 lanes with __shfl_down_sync.
    return v;
}

// Sum of `v` across the whole block; every thread gets the result.
// Every thread of the block must call it.
__device__ inline float block_sum(float v) {
    // TODO step 7: warp results into shared memory, then one warp combines them.
    return v;
}

__device__ inline float block_max(float v) {
    // TODO step 7: warp results into shared memory, then one warp combines them.
    return v;
}

#endif
