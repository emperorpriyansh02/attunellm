// Mixture-of-experts layers: which experts each token goes to, the
// token-expert pairs grouped by expert, and the experts' outputs summed.
// Quantized experts are multiplied in packed.cu, f16 and f32 ones here.
// attunellm-core's moe.rs says what each computes. Nothing waits for the
// host, so a step can be recorded as a graph.

#include "common.cuh"

#include <float.h>

#include "experts.cuh"

unsigned int* g_expert_counts = nullptr;

int experts_init(void) {
    cudaError_t e = cudaMalloc(&g_expert_counts, 2 * MAX_EXPERTS * sizeof(unsigned int));
    if (e != cudaSuccess) return e;
    return cudaMemset(g_expert_counts, 0, 2 * MAX_EXPERTS * sizeof(unsigned int));
}

namespace {

// A warp a token: the softmax of its scores and its `top_k` highest, each
// counted for its expert. `chosen` gets the experts, highest first (the lower
// expert first of equal ones).
__global__ void choose_kernel(const float* scores, int rows, int experts, int top_k, int normalize,
                              const float* scale, float* weights, unsigned int* chosen, unsigned int* counts) {
    const int lane = threadIdx.x % WARP;
    const int r = blockIdx.x * (BLOCK / WARP) + threadIdx.x / WARP;
    if (r >= rows) return;
    const float* s = scores + static_cast<size_t>(r) * experts;
    // Not a number counts as the lowest score: every expert stays a candidate.
    auto score = [&](int e) { return fmaxf(s[e], -FLT_MAX); };
    float top = -INFINITY;
    for (int e = lane; e < experts; e += WARP) top = fmaxf(top, score(e));
    top = warp_max_all(top);
    float total = 0.0f;
    for (int e = lane; e < experts; e += WARP) total += expf(score(e) - top);
    total = warp_sum_all(total);

    unsigned int taken = 0;  // of this lane's experts, at most MAX_EXPERTS / WARP
    float mine = 0.0f, kept = 0.0f;  // lane c holds choice c's probability
    int expert = 0;
    for (int c = 0; c < top_k; ++c) {
        float v = -INFINITY;
        int at = INT_MAX;
        for (int e = lane, i = 0; e < experts; e += WARP, ++i) {
            const float p = score(e);
            if (!(taken >> i & 1u) && p > v) {
                v = p;
                at = e;
            }
        }
        for (int o = WARP / 2; o > 0; o /= 2) {
            const float v2 = __shfl_xor_sync(0xffffffff, v, o);
            const int at2 = __shfl_xor_sync(0xffffffff, at, o);
            if (v2 > v || (v2 == v && at2 < at)) {
                v = v2;
                at = at2;
            }
        }
        if (at % WARP == lane) taken |= 1u << (at / WARP);
        const float p = expf(v - top) / total;
        kept += p;
        if (lane == c) {
            mine = p;
            expert = at;
        }
    }
    if (lane >= top_k) return;
    if (normalize) mine /= kept;
    if (scale != nullptr) mine *= scale[expert];
    const size_t at = static_cast<size_t>(r) * top_k + lane;
    weights[at] = mine;
    chosen[at] = expert;
    atomicAdd(counts + expert, 1u);
}

// For each thread of a block, the sum of the `v` of the threads before it;
// `all` gets the whole block's. Every thread must call it.
__device__ unsigned int sum_before(unsigned int v, unsigned int& all) {
    __shared__ unsigned int of_warp[BLOCK / WARP];
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    unsigned int upto = v;
    for (int o = 1; o < WARP; o *= 2) {
        const unsigned int before = __shfl_up_sync(0xffffffff, upto, o);
        if (lane >= o) upto += before;
    }
    if (lane == WARP - 1) of_warp[warp] = upto;
    __syncthreads();
    all = 0;
    for (int w = 0; w < BLOCK / WARP; ++w) {
        if (w == warp) upto += all;
        all += of_warp[w];
    }
    __syncthreads();  // `of_warp` may be reused by the next call
    return upto - v;
}

// One block: each expert's first pair and first tile, a running sum over the
// experts, then its tiles. The counts are zeros again for the next step.
__global__ void tiles_kernel(unsigned int* counts, unsigned int* next, int experts, unsigned int* tiles, int max_tiles) {
    unsigned int pairs = 0, used = 0;  // before this block of experts
    for (int from = 0; from < experts; from += BLOCK) {
        const int e = from + threadIdx.x;
        const unsigned int n = e < experts ? counts[e] : 0u;
        const unsigned int t = (n + EXPERT_TILE - 1) / EXPERT_TILE;
        unsigned int all_n, all_t;
        const unsigned int first = pairs + sum_before(n, all_n);
        unsigned int* tile = tiles + static_cast<size_t>(TILE_FIELDS) * (used + sum_before(t, all_t));
        if (e < experts) {
            next[e] = first;
            counts[e] = 0;
            for (unsigned int i = 0; i < t; ++i, tile += TILE_FIELDS) {
                const unsigned int start = EXPERT_TILE * i;
                tile[0] = e;
                tile[1] = first + start;
                tile[2] = n - start < EXPERT_TILE ? n - start : EXPERT_TILE;
            }
        }
        pairs += all_n;
        used += all_t;
    }
    for (size_t i = static_cast<size_t>(TILE_FIELDS) * used + threadIdx.x; i < static_cast<size_t>(TILE_FIELDS) * max_tiles; i += BLOCK)
        tiles[i] = 0;
}

// A pair for each choice, among its expert's: which of them it gets changes
// no result, a row's product being the same wherever it is in a tile.
__global__ void place_kernel(unsigned int* next, unsigned int* pair_of, unsigned int* row_of, int pairs, int top_k) {
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < pairs; i += gridDim.x * BLOCK) {
        const unsigned int pair = atomicAdd(next + pair_of[i], 1u);
        pair_of[i] = pair;
        row_of[pair] = i / top_k;
    }
}

// out[p] = w_e · x[p] for the pairs of tile blockIdx.y, a warp an output,
// which reads its row of weights once for all of them.
template <class W>
__global__ void matmul_experts_kernel(const void* const* table, int experts, const unsigned int* tiles, int pairs,
                                      const float* __restrict__ x, float* __restrict__ out, int cols, int outs) {
    const ExpertTile t(tiles, blockIdx.y, experts, pairs);
    const int lane = threadIdx.x % WARP;
    const int o = blockIdx.x * (BLOCK / WARP) + threadIdx.x / WARP;
    if (t.count == 0 || o >= outs) return;
    const W* w = static_cast<const W*>(table[t.expert]) + static_cast<size_t>(o) * cols;
    x += static_cast<size_t>(t.first) * cols;
    float acc[EXPERT_TILE];
#pragma unroll
    for (int r = 0; r < EXPERT_TILE; ++r) acc[r] = 0.0f;
    if (cols % 8 == 0) {  // whole 16-byte loads: 8 halves or 4 floats
        constexpr int V = 16 / sizeof(W);
        for (int c = lane * V; c < cols; c += WARP * V) {
            const int4 raw = *reinterpret_cast<const int4*>(w + c);
            const W* v = reinterpret_cast<const W*>(&raw);
            for (int r = 0; r < t.count; ++r) {
                const float* at = x + static_cast<size_t>(r) * cols + c;
                float sum = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i += 4) {
                    const float4 a = *reinterpret_cast<const float4*>(at + i);
                    sum += ld(v + i) * a.x + ld(v + i + 1) * a.y + ld(v + i + 2) * a.z + ld(v + i + 3) * a.w;
                }
                acc[r] += sum;
            }
        }
    } else {
        for (int c = lane; c < cols; c += WARP) {
            const float v = ld(w + c);
            for (int r = 0; r < t.count; ++r) acc[r] += v * x[static_cast<size_t>(r) * cols + c];
        }
    }
    for (int r = 0; r < t.count; ++r) {
        const float sum = warp_sum(acc[r]);
        if (lane == 0) out[static_cast<size_t>(t.first + r) * outs + o] = sum;
    }
}

// Experts that do not all fit on the device: every one is in the host's
// memory, `n_slots` of them on the device too, and `table` says where a step
// finds each it uses. One block brings that up to date for the step's tiles:
// an expert that is not on the device takes the slot of the one with the
// least heat (none this step needs), or, when the step needs more experts
// than there are slots, a place in the overflow that lasts until the next
// layer. Each that moves is a job of `fetch_kernel`'s.
constexpr unsigned int NO_JOB = 0xFFFFFFFFu;

// An expert's heat: HEAT for each step that used it, less 1/2^COOL of it
// every step. Chats use some experts far more than others, so how often says
// more about the next step than how long ago.
constexpr unsigned int HEAT = 1u << 20;
constexpr int COOL = 4;

__global__ void slots_kernel(atl_expert_cache c, char* overflow, const unsigned int* tiles, int n_tiles, int max_jobs) {
    __shared__ unsigned char used[MAX_EXPERTS];
    __shared__ unsigned int heat[MAX_EXPERTS];  // by slot: its expert's
    __shared__ unsigned short free_slot[MAX_EXPERTS];
    const int id = threadIdx.x;
    for (int e = id; e < c.count; e += BLOCK) used[e] = 0;
    __syncthreads();
    for (int t = id; t < n_tiles; t += BLOCK) {
        const unsigned int* tile = tiles + static_cast<size_t>(TILE_FIELDS) * t;
        if (tile[2] > 0 && tile[0] < static_cast<unsigned int>(c.count)) used[tile[0]] = 1;
    }
    __syncthreads();
    for (int s = id; s < c.n_slots; s += BLOCK) {
        const int e = c.expert_in[s];
        heat[s] = e < 0 ? 0u : used[e] ? 0xFFFFFFFFu : c.heat[e];
    }
    __syncthreads();
    // The slots to give away, the coldest first.
    for (int s = id; s < c.n_slots; s += BLOCK) {
        if (heat[s] == 0xFFFFFFFFu) continue;
        int rank = 0;
        for (int o = 0; o < c.n_slots; ++o) rank += heat[o] < heat[s] || (heat[o] == heat[s] && o < s);
        free_slot[rank] = static_cast<unsigned short>(s);
    }
    unsigned int free_slots = 0;
    for (int s = id; s < c.n_slots; s += BLOCK) free_slots += heat[s] != 0xFFFFFFFFu;
    unsigned int all_free;
    sum_before(free_slots, all_free);

    unsigned int jobs = 0;
    for (int from = 0; from < c.count; from += BLOCK) {
        const int e = from + id;
        const bool mine = e < c.count && used[e];
        const bool missing = mine && c.slot_of[e] < 0;
        unsigned int all;
        const unsigned int job = jobs + sum_before(missing ? 1u : 0u, all);
        jobs += all;
        if (e < c.count) c.heat[e] += (mine ? HEAT : 0u) - (c.heat[e] >> COOL);
        if (!missing) continue;
        char* to;
        if (job < all_free) {
            const int s = free_slot[job];
            const int old = c.expert_in[s];
            if (old >= 0) c.slot_of[old] = -1;
            c.expert_in[s] = e;
            c.slot_of[e] = s;
            to = c.slots + s * c.stride;
        } else {
            to = overflow + (job - all_free) * c.stride;
        }
        c.table[e] = to;
        c.jobs[job] = e;
    }
    __syncthreads();
    for (int j = jobs + id; j < max_jobs; j += BLOCK) c.jobs[j] = NO_JOB;
}

// Bytes a block copies.
constexpr size_t FETCH = 64u << 10;

__global__ void fetch_kernel(atl_expert_cache c) {
    const unsigned int e = c.jobs[blockIdx.y];
    if (e == NO_JOB) return;
    const int4* from = reinterpret_cast<const int4*>(c.host + e * c.stride);
    int4* to = static_cast<int4*>(c.table[e]);
    const size_t n = c.stride / sizeof(int4);
    size_t end = (blockIdx.x + 1) * (FETCH / sizeof(int4));
    if (end > n) end = n;
    for (size_t i = blockIdx.x * (FETCH / sizeof(int4)) + threadIdx.x; i < end; i += BLOCK) to[i] = from[i];
}

__global__ void combine_kernel(const float* y, int width, int n, int top_k, const float* weights,
                               const unsigned int* pair_of, const float* shared, const float* gate, float* out) {
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += gridDim.x * BLOCK) {
        const int r = i / width, k = i % width;
        const size_t at = static_cast<size_t>(r) * top_k;
        float sum = 0.0f;
        for (int c = 0; c < top_k; ++c) sum += weights[at + c] * y[static_cast<size_t>(pair_of[at + c]) * width + k];
        if (shared != nullptr) sum += shared[i] / (1.0f + expf(-gate[r]));
        out[i] = sum;
    }
}

}  // namespace

int atl_route_experts(const float* scores, int rows, int experts, int top_k, int normalize, const float* scale,
                      float* weights, unsigned int* pair_of, unsigned int* row_of, unsigned int* tiles, int max_tiles) {
    if (rows == 0) return 0;
    if (experts > MAX_EXPERTS || top_k > WARP || top_k > experts) return cudaErrorInvalidValue;
    unsigned int* counts = g_expert_counts;
    unsigned int* next = g_expert_counts + MAX_EXPERTS;
    choose_kernel<<<(rows + BLOCK / WARP - 1) / (BLOCK / WARP), BLOCK, 0, g_stream>>>(
        scores, rows, experts, top_k, normalize, scale, weights, pair_of, counts);
    tiles_kernel<<<1, BLOCK, 0, g_stream>>>(counts, next, experts, tiles, max_tiles);
    place_kernel<<<blocks_for(rows * top_k), BLOCK, 0, g_stream>>>(next, pair_of, row_of, rows * top_k, top_k);
    return launch_status();
}

// The overflow of `slots_kernel`, for the layer that needs the most: made
// when the first step runs, after every layer has said what it needs.
static size_t overflow_need = 0;
static size_t overflow_size = 0;
static char* overflow = nullptr;

int atl_expert_overflow(size_t bytes) {
    if (bytes > overflow_need) overflow_need = bytes;
    return 0;
}

int atl_fetch_experts(const atl_expert_cache* c, const unsigned int* tiles, int n_tiles, int pairs) {
    if (pairs == 0 || c->count == 0) return 0;
    if (c->count > MAX_EXPERTS || c->stride % sizeof(int4) != 0) return cudaErrorInvalidValue;
    if (overflow_need > overflow_size) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        cudaError_t e = cudaStreamIsCapturing(g_stream, &capturing);
        if (e != cudaSuccess) return e;
        if (capturing != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
        void* grown = nullptr;
        e = cudaMalloc(&grown, overflow_need);
        if (e != cudaSuccess) return e;
        overflow = static_cast<char*>(grown);  // the old one is kept: graphs may replay into it
        overflow_size = overflow_need;
    }
    const int max_jobs = pairs < c->count ? pairs : c->count;
    slots_kernel<<<1, BLOCK, 0, g_stream>>>(*c, overflow, tiles, n_tiles, max_jobs);
    const dim3 blocks(static_cast<unsigned int>((c->stride + FETCH - 1) / FETCH), max_jobs);
    fetch_kernel<<<blocks, BLOCK, 0, g_stream>>>(*c);
    return launch_status();
}

int atl_matmul_experts(int half, const void* table, int experts, const unsigned int* tiles, int n_tiles, int pairs,
                       const float* x, float* out, int cols, int outs) {
    if (pairs == 0 || outs == 0) return 0;
    const auto* t = static_cast<const void* const*>(table);
    const dim3 blocks((outs + BLOCK / WARP - 1) / (BLOCK / WARP), n_tiles);
    if (half)
        matmul_experts_kernel<__half><<<blocks, BLOCK, 0, g_stream>>>(t, experts, tiles, pairs, x, out, cols, outs);
    else
        matmul_experts_kernel<float><<<blocks, BLOCK, 0, g_stream>>>(t, experts, tiles, pairs, x, out, cols, outs);
    return launch_status();
}

int atl_combine_experts(const float* y, int width, int rows, int top_k, const float* weights,
                        const unsigned int* pair_of, const float* shared, const float* gate, float* out) {
    if (rows == 0 || width == 0) return 0;
    combine_kernel<<<blocks_for(rows * width), BLOCK, 0, g_stream>>>(y, width, rows * width, top_k, weights, pair_of,
                                                                     shared, gate, out);
    return launch_status();
}
