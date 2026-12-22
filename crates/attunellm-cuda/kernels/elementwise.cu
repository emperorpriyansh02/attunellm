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

// Rows of fused gate|up projections, ff each: out = silu(gate) * up.
__global__ void swiglu_kernel(const float* gate_up, int ff, int rows, float* out) {
    int n = rows * ff;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        int r = idx / ff;
        int i = idx % ff;
        const float* row = gate_up + static_cast<size_t>(r) * 2 * ff;
        float g = row[i];
        out[idx] = g / (1.0f + expf(-g)) * row[ff + i];
    }
}

// Rows of fused gate|up projections, ff each: out = gelu_tanh(gate) * up.
__global__ void geglu_kernel(const float* gate_up, int ff, int rows, float* out) {
    int n = rows * ff;
    const float k = 0.7978845608028654f;  // sqrt(2 / pi)
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
        int r = idx / ff;
        int i = idx % ff;
        const float* row = gate_up + static_cast<size_t>(r) * 2 * ff;
        float g = row[i];
        out[idx] = 0.5f * g * (1.0f + tanhf(k * (g + 0.044715f * g * g * g))) * row[ff + i];
    }
}

int atl_geglu(const float* gate_up, int ff, int rows, float* out) {
    if (rows == 0 || ff == 0) return 0;
    geglu_kernel<<<blocks_for(rows * ff), BLOCK, 0, g_stream>>>(gate_up, ff, rows, out);
    return launch_status();
}

int atl_swiglu(const float* gate_up, int ff, int rows, float* out) {
    if (rows == 0 || ff == 0) return 0;
    swiglu_kernel<<<blocks_for(rows * ff), BLOCK, 0, g_stream>>>(gate_up, ff, rows, out);
    return launch_status();
}
