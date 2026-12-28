// Writing an int8 or int4 KV cache (attunellm_core::kv_int8 says what they
// hold): each head of each token as codes and an f32 scale, key and query
// heads spread first by random signs and a Hadamard transform; int4 values
// also with a multiplier for each group of them.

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

// The warp's head, DPL values a lane, as head number `head` of a cache.
template <int DPL>
__device__ void put_head(const Int8Cache& to, size_t head, const float (&x)[DPL], float largest, int lane) {
    const float scale = largest / 127.0f;
    signed char* codes = to.codes + (head << to.head_shift) + lane * DPL;
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        codes[i] = static_cast<signed char>(largest > 0.0f ? rintf(x[i] / scale) : 0.0f);
    if (lane == 0) to.scales[head] = scale;
}

template <int DPL>
__device__ void put_head(const Int4Cache& to, size_t head, const float (&x)[DPL], float largest, int lane) {
    const float unit = largest / (8.0f * 127.0f);
    // The group's largest and least values, from every lane that holds some.
    float top = 0.0f, least = 0.0f;
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        top = fmaxf(top, x[i]);
        least = fminf(least, x[i]);
    }
#pragma unroll
    for (int off = 1; off * DPL < INT4_GROUP; off *= 2) {
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, off));
        least = fminf(least, __shfl_xor_sync(0xffffffffu, least, off));
    }
    // Rounded up, with the sign that puts the largest value on code -8.
    float size = largest > 0.0f ? ceilf(fmaxf(top, -least) / (8.0f * unit)) : 1.0f;
    size = fminf(fmaxf(size, 1.0f), 127.0f);
    if (top > -least) size = -size;
    const float step = size * unit;
    unsigned int code[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
        const float c = largest > 0.0f ? fminf(fmaxf(rintf(x[i] / step), -8.0f), 7.0f) : 0.0f;
        code[i] = static_cast<unsigned int>(static_cast<int>(c) + 8);
    }
    unsigned char* bytes = to.codes + (head << to.head_shift) / 2 + lane * DPL / 2;
    if constexpr (DPL == 1) {
        const unsigned int next = __shfl_xor_sync(0xffffffffu, code[0], 1);
        if (lane % 2 == 0) *bytes = static_cast<unsigned char>(code[0] | next << 4);
    } else {
#pragma unroll
        for (int i = 0; i < DPL; i += 2) bytes[i / 2] = static_cast<unsigned char>(code[i] | code[i + 1] << 4);
    }
    char* scales = to.scales_of(head);
    if (lane == 0) *reinterpret_cast<float*>(scales) = unit;
    if (lane * DPL % INT4_GROUP == 0) scales[4 + lane * DPL / INT4_GROUP] = static_cast<char>(static_cast<int>(size));
}

// One warp per head of a row, lane l holding values [l * DPL, l * DPL + DPL):
// queries are spread where they are, keys spread and rounded, values
// rounded.
template <int DPL, typename V>
__global__ void store_kernel(float* q, const float* k, const float* v, int n_heads,
                             int n_kv_heads, const unsigned int* slots, int rows,
                             Int8Cache k_cache, V v_cache) {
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
    const size_t head = static_cast<size_t>(slots[r]) * n_kv_heads + kvh;
    if (is_v)
        put_head(v_cache, head, x, largest, lane);
    else
        put_head(k_cache, head, x, largest, lane);
}

template <typename V>
static int store(float* q, const float* k, const float* v, int n_heads, int n_kv_heads, int head_dim,
                 const unsigned int* slots, int rows, Int8Cache k_cache, V v_cache) {
    const int warps = rows * (n_heads + 2 * n_kv_heads);
    if (warps == 0) return 0;
    const int blocks = (warps * WARP + BLOCK - 1) / BLOCK;
    switch (head_dim) {
#define STORE_CASE(D)                                                                       \
    case D * WARP:                                                                          \
        store_kernel<D, V><<<blocks, BLOCK, 0, g_stream>>>(q, k, v, n_heads, n_kv_heads,    \
                                                           slots, rows, k_cache, v_cache);  \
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

int store_int8(float* q, const float* k, const float* v, int n_heads, int n_kv_heads, int head_dim,
               const unsigned int* slots, int rows, Int8Cache k_cache, Int8Cache v_cache) {
    return store(q, k, v, n_heads, n_kv_heads, head_dim, slots, rows, k_cache, v_cache);
}

int store_int4(float* q, const float* k, const float* v, int n_heads, int n_kv_heads, int head_dim,
               const unsigned int* slots, int rows, Int8Cache k_cache, Int4Cache v_cache) {
    return store(q, k, v, n_heads, n_kv_heads, head_dim, slots, rows, k_cache, v_cache);
}
