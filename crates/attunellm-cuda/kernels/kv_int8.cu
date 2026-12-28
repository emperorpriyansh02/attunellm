// Writing an int8 KV cache (attunellm_core::kv_int8 says what it holds):
// each head of each token as codes and an f32 scale, key and query heads
// spread first by random signs and a Hadamard transform.

#include "common.cuh"

static float* kv_scratch = nullptr;
static size_t kv_scratch_len = 0;

// Room for `n` floats, kept from call to call: the rows' keys and values
// before they are rounded.
int int8_cache_scratch(size_t n, float** out) {
    if (n > kv_scratch_len) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        cudaError_t e = cudaStreamIsCapturing(g_stream, &capturing);
        if (e != cudaSuccess) return e;
        if (capturing != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
        const size_t len = max(n, kv_scratch_len + kv_scratch_len / 2);
        float* grown = nullptr;
        e = cudaMalloc(&grown, len * sizeof(float));
        if (e != cudaSuccess) return e;
        kv_scratch = grown;  // the old one is kept: graphs may replay into it
        kv_scratch_len = len;
    }
    *out = kv_scratch;
    return 0;
}

// Whether place i of a head changes its sign: `flips` in kv_int8.rs.
__device__ inline bool flips(unsigned int i) {
    unsigned int x = i * 0x9E3779B1u;
    x ^= x >> 15;
    x *= 0x85EBCA77u;
    return x >> 31;
}

// One warp per head of a row, lane l holding values [l * DPL, l * DPL + DPL):
// queries are spread where they are, keys spread and rounded, values
// rounded.
template <int DPL>
__global__ void store_int8_kernel(float* q, const float* k, const float* v, int n_heads,
                                  int n_kv_heads, const unsigned int* slots, int rows,
                                  Int8Cache k_cache, Int8Cache v_cache) {
    constexpr int HD = DPL * WARP;
    const int lane = threadIdx.x % WARP;
    const int heads = n_heads + 2 * n_kv_heads;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
    if (w >= rows * heads) return;  // the whole warp leaves together
    const int r = w / heads;
    const int h = w % heads;
    const bool is_q = h < n_heads;
    const bool is_v = h >= n_heads + n_kv_heads;
    const int kvh = is_v ? h - n_heads - n_kv_heads : h - n_heads;
    float* q_head = q + (static_cast<size_t>(r) * n_heads + h) * HD + lane * DPL;
    const float* from = is_q ? q_head : (is_v ? v : k) + (static_cast<size_t>(r) * n_kv_heads + kvh) * HD + lane * DPL;
    float x[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) x[i] = from[i];
    if (!is_v) {
#pragma unroll
        for (int i = 0; i < DPL; ++i)
            if (flips(lane * DPL + i)) x[i] = -x[i];
        // Butterflies between a lane's own values, then between lanes.
#pragma unroll
        for (int half = 1; half < DPL; half *= 2)
#pragma unroll
            for (int i = 0; i < DPL; ++i)
                if (!(i & half)) {
                    const float a = x[i], b = x[i + half];
                    x[i] = a + b;
                    x[i + half] = a - b;
                }
#pragma unroll
        for (int half = 1; half < WARP; half *= 2) {
            const float sign = lane & half ? -1.0f : 1.0f;
#pragma unroll
            for (int i = 0; i < DPL; ++i) x[i] = __shfl_xor_sync(0xffffffffu, x[i], half) + sign * x[i];
        }
        const float unit = rsqrtf(static_cast<float>(HD));
#pragma unroll
        for (int i = 0; i < DPL; ++i) x[i] *= unit;
    }
    if (is_q) {
#pragma unroll
        for (int i = 0; i < DPL; ++i) q_head[i] = x[i];
        return;
    }
    float largest = 0.0f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) largest = fmaxf(largest, fabsf(x[i]));
    largest = warp_max_all(largest);
    const float scale = largest / 127.0f;
    const Int8Cache& to = is_v ? v_cache : k_cache;
    const size_t head = static_cast<size_t>(slots[r]) * n_kv_heads + kvh;
    signed char* codes = to.codes + head * HD + lane * DPL;
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        codes[i] = static_cast<signed char>(largest > 0.0f ? rintf(x[i] / scale) : 0.0f);
    if (lane == 0) to.scales[head] = scale;
}

int store_int8(float* q, const float* k, const float* v, int n_heads, int n_kv_heads, int head_dim,
               const unsigned int* slots, int rows, Int8Cache k_cache, Int8Cache v_cache) {
    const int warps = rows * (n_heads + 2 * n_kv_heads);
    if (warps == 0) return 0;
    const int blocks = (warps * WARP + BLOCK - 1) / BLOCK;
    switch (head_dim) {
#define STORE_CASE(D)                                                                       \
    case D * WARP:                                                                          \
        store_int8_kernel<D><<<blocks, BLOCK, 0, g_stream>>>(q, k, v, n_heads, n_kv_heads, \
                                                             slots, rows, k_cache, v_cache); \
        break;
        STORE_CASE(1)
        STORE_CASE(2)
        STORE_CASE(4)
        STORE_CASE(8)
        STORE_CASE(16)
#undef STORE_CASE
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return launch_status();
}
