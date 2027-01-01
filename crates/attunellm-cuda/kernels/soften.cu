// Probabilities from rows of logits, and what is chosen by them (DiffusionGemma).
// It must match the CPU reference in attunellm-cpu/src/soften.rs.

#include "common.cuh"

namespace {

constexpr int WARPS = BLOCK / WARP;

// Lane k holds the sum of `v` over lanes 0 to k afterwards.
__device__ __forceinline__ float warp_prefix(float v) {
    const int lane = threadIdx.x % WARP;
    for (int by = 1; by < WARP; by *= 2) {
        const float before = __shfl_up_sync(0xffffffff, v, by);
        if (lane >= by) v += before;
    }
    return v;
}

// One block a row, whose warps each have a part of it, in the order of its
// tokens: a warp reads 32 neighbours at a time. First the best token, then the
// sum of the weights, then the probabilities with each part's sum, and last the
// token at which the draw falls in the part that has it.
__global__ void soften_kernel(float* logits, int vocab, float temperature, const float* draws, unsigned int* picks,
                              float* entropy) {
    __shared__ float best_val[BLOCK];
    __shared__ int best_idx[BLOCK];
    __shared__ float part_sum[WARPS];
    __shared__ int drawn;
    const int me = threadIdx.x, lane = me % WARP, warp = me / WARP;
    const int part = ((vocab + BLOCK - 1) / BLOCK) * WARP;
    const int from = warp * part, to = from + part < vocab ? from + part : vocab;
    float* row = logits + static_cast<size_t>(blockIdx.x) * vocab;

    float v = -INFINITY;
    int idx = vocab;
    for (int i = from + lane; i < to; i += WARP) {
        if (row[i] > v || idx == vocab) {  // in order: the lowest of equals stays
            v = row[i];
            idx = i;
        }
    }
    best_val[me] = v;
    best_idx[me] = idx;
    __syncthreads();
    for (int stride = BLOCK / 2; stride > 0; stride /= 2) {
        if (me < stride) {
            const float w = best_val[me + stride];
            const int j = best_idx[me + stride];
            if (w > best_val[me] || (w == best_val[me] && j < best_idx[me])) {
                best_val[me] = w;
                best_idx[me] = j;
            }
        }
        __syncthreads();
    }
    const float max = best_val[0];
    const int best = best_idx[0];

    float sum = 0.0f;
    for (int i = from + lane; i < to; i += WARP) sum += expf((row[i] - max) / temperature);
    const float total = block_sum(sum);
    const float log_total = logf(total), scale = 1.0f / total;

    float mass = 0.0f, spread = 0.0f;
    for (int i = from + lane; i < to; i += WARP) {
        const float log = (row[i] - max) / temperature;
        const float p = expf(log) * scale;
        row[i] = p;
        mass += p;
        if (p > 0.0f) spread -= p * (log - log_total);
    }
    spread = block_sum(spread);
    mass = warp_sum_all(mass);
    if (lane == 0) part_sum[warp] = mass;
    if (me == 0) {
        entropy[blockIdx.x] = spread;
        drawn = best;  // if rounding leaves the draw past the last one
    }
    __syncthreads();

    const float draw = draws[blockIdx.x];
    float before = 0.0f;
    int mine = -1;
    for (int w = 0; w < WARPS; ++w) {
        if (before + part_sum[w] > draw) {
            mine = w;
            break;
        }
        before += part_sum[w];
    }
    if (warp == mine) {
        for (int base = from; base < to; base += WARP) {
            const float p = base + lane < to ? row[base + lane] : 0.0f;
            const float upto = before + warp_prefix(p);
            const unsigned int over = __ballot_sync(0xffffffff, base + lane < to && upto > draw);
            if (over != 0) {
                if (lane == 0) drawn = base + __ffs(over) - 1;
                break;
            }
            before = __shfl_sync(0xffffffff, upto, WARP - 1);
        }
    }
    __syncthreads();
    if (me == 0) {
        picks[2 * blockIdx.x] = static_cast<unsigned int>(best);
        picks[2 * blockIdx.x + 1] = static_cast<unsigned int>(drawn);
    }
}

}  // namespace

int atl_soften(float* logits, int vocab, int rows, float temperature, const float* draws, unsigned int* picks,
               float* entropy) {
    if (rows == 0) return 0;
    soften_kernel<<<rows, BLOCK, 0, g_stream>>>(logits, vocab, temperature, draws, picks, entropy);
    return launch_status();
}
