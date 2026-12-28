// One thread per value: SwiGLU and the residual add.

#include "common.cuh"

__global__ void silu_mul_kernel(const float* gate, const float* up, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

__global__ void add_kernel(float* x, const float* y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        x[i] += y[i];
    }
}

int atl_silu_mul(const float* gate, const float* up, float* out, int n) {
    if (n == 0) return 0;
    silu_mul_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(gate, up, out, n);
    return launch_status();
}

int atl_add_in_place(float* x, const float* y, int n) {
    if (n == 0) return 0;
    add_kernel<<<blocks_for(n), BLOCK, 0, g_stream>>>(x, y, n);
    return launch_status();
}

__device__ __forceinline__ float as_float(float v) { return v; }
__device__ __forceinline__ float as_float(__half v) { return __half2float(v); }
__device__ __forceinline__ void store(float* at, float v) { *at = v; }
__device__ __forceinline__ void store(__half* at, float v) { *at = __float2half_rn(v); }

struct Silu {
    static __device__ __forceinline__ float of(float g) { return g / (1.0f + expf(-g)); }
};

struct GeluTanh {
    static __device__ __forceinline__ float of(float g) {
        const float k = 0.7978845608028654f;  // sqrt(2 / pi)
        return 0.5f * g * (1.0f + tanhf(k * (g + 0.044715f * g * g * g)));
    }
};

// Rows of fused gate|up projections, ff each: out = act(gate) * up.
template <class Act, class In, class Out>
__global__ void glu_kernel(const In* gate_up, int ff, int rows, Out* out) {
    int n = rows * ff;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        int r = idx / ff;
        int i = idx % ff;
        const In* row = gate_up + static_cast<size_t>(r) * 2 * ff;
        store(out + idx, Act::of(as_float(row[i])) * as_float(row[ff + i]));
    }
}

template <class Act, class In, class Out>
static int launch_glu(const void* gate_up, int ff, int rows, void* out) {
    glu_kernel<Act><<<blocks_for(rows * ff), BLOCK, 0, g_stream>>>(static_cast<const In*>(gate_up), ff, rows,
                                                                   static_cast<Out*>(out));
    return launch_status();
}

template <class Act>
static int glu(const void* gate_up, int in_half, int ff, int rows, void* out, int out_half) {
    if (rows == 0 || ff == 0) return 0;
    if (in_half) {
        return out_half ? launch_glu<Act, __half, __half>(gate_up, ff, rows, out)
                        : launch_glu<Act, __half, float>(gate_up, ff, rows, out);
    }
    return out_half ? launch_glu<Act, float, __half>(gate_up, ff, rows, out)
                    : launch_glu<Act, float, float>(gate_up, ff, rows, out);
}

int atl_geglu(const void* gate_up, int in_half, int ff, int rows, void* out, int out_half) {
    return glu<GeluTanh>(gate_up, in_half, ff, rows, out, out_half);
}

int atl_swiglu(const void* gate_up, int in_half, int ff, int rows, void* out, int out_half) {
    return glu<Silu>(gate_up, in_half, ff, rows, out, out_half);
}
