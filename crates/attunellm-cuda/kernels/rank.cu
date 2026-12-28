// The most likely tokens of each row of logits, for the host to sample from
// (attunellm_core::rank has the rules, and `rank_row` is the reference).

#include <float.h>

#include "common.cuh"

namespace {

constexpr int BINS = 256;  // attunellm_core::rank::BINS
constexpr float BINS_PER_UNIT = 8.0f;
constexpr int STEP = 16;  // tokens a thread takes at a time: half a mask word

// Calls f(logit, token) for this thread's share of the tokens the row may
// take: neither NaN nor minus infinity, and in the mask if there is one.
template <typename F>
__device__ __forceinline__ void possible(const float* row, int vocab, const unsigned int* mask, F f) {
    for (int i = threadIdx.x * STEP; i < vocab; i += BLOCK * STEP) {
        const unsigned int bits = mask != nullptr ? mask[i / 32] >> (i % 32) : 0xFFFFu;
        if ((bits & 0xFFFFu) == 0) continue;
        for (int j = 0; j < STEP && i + j < vocab; ++j) {
            const float x = row[i + j];
            if ((bits >> j & 1u) != 0 && x > -INFINITY) f(x, i + j);
        }
    }
}

// The step below the best a token is on, BINS or more for none.
__device__ __forceinline__ int bin_of(float max, float x) {
    const float below = (max - x) * BINS_PER_UNIT;
    return below < static_cast<float>(BINS) ? static_cast<int>(below) : BINS;
}

__global__ void edit_logits_kernel(float* logits, const atl_logit_edit* edits, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const atl_logit_edit e = edits[i];
        const float x = logits[e.at] + e.bias;
        logits[e.at] = (x > 0.0f ? x / e.repetition : x * e.repetition) - e.minus;
    }
}

// One block a row, three times over it: its best token, then the weights and
// how many tokens each step below holds, then those of the steps that fit.
__global__ void rank_rows_kernel(const float* logits, int vocab, const atl_rank_ask* asks, const unsigned int* masks,
                                 int mask_words, atl_rank_head* heads, atl_candidate* lists) {
    __shared__ float best_val[BLOCK];
    __shared__ int best_idx[BLOCK];
    __shared__ unsigned int counts[BINS];
    __shared__ unsigned int taken;
    __shared__ int bins;
    const int me = threadIdx.x;
    const float* row = logits + static_cast<size_t>(blockIdx.x) * vocab;
    const atl_rank_ask ask = asks[blockIdx.x];
    const unsigned int* mask = ask.mask == ATL_NO_MASK ? nullptr : masks + static_cast<size_t>(ask.mask) * mask_words;

    float v = -INFINITY;
    int idx = vocab;
    int seen = 0;
    possible(row, vocab, mask, [&](float x, int t) {
        ++seen;
        if (x > v) {  // tokens come in order: the lowest of equals stays
            v = x;
            idx = t;
        }
    });
    const int all = static_cast<int>(block_sum(static_cast<float>(seen)));  // exact below 2^24
    best_val[me] = v;
    best_idx[me] = idx;
    if (me < BINS) counts[me] = 0;
    if (me == 0) taken = 0;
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
    if (all == 0) {
        if (me == 0) heads[blockIdx.x] = atl_rank_head{0.0f, 0u, 0.0f, 0u, 0u, 0.0f};
        return;
    }
    const float max = best_val[0];
    const unsigned int best = static_cast<unsigned int>(best_idx[0]);

    float weights = 0.0f;
    possible(row, vocab, mask, [&](float x, int) {
        weights += expf(-(max - x) * ask.sharpness);
        const int b = bin_of(max, x);
        if (b < BINS) atomicAdd(&counts[b], 1u);
    });
    const float total = block_sum(weights);  // waits for every thread's counts
    if (me == 0) {
        unsigned int n = 0;
        int b = 0;
        while (b < BINS && n + counts[b] <= ATL_LISTED) n += counts[b++];
        bins = b;
        heads[blockIdx.x] = atl_rank_head{max, best, total, static_cast<unsigned int>(all), n, b / BINS_PER_UNIT};
    }
    __syncthreads();
    atl_candidate* list = lists + static_cast<size_t>(blockIdx.x) * ATL_LISTED;
    const int fit = bins;
    possible(row, vocab, mask, [&](float x, int t) {
        if (bin_of(max, x) < fit) list[atomicAdd(&taken, 1u)] = atl_candidate{x, static_cast<unsigned int>(t)};
    });
}

// Device memory for the asks, masks and answers of a call.
char* scratch = nullptr;
size_t scratch_len = 0;

}  // namespace

int atl_rank_rows(float* logits, int vocab, int rows, const atl_rank_ask* host_asks, const void* host_masks, int masks,
                  const atl_logit_edit* host_edits, int edits, atl_rank_head* host_heads, atl_candidate* host_lists) {
    if (rows == 0) return 0;
    const int words = (vocab + 63) / 64 * 2;  // of 32 bits, from masks of 64
    const auto part = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
    const size_t heads_len = rows * sizeof(atl_rank_head);
    const size_t lists_len = rows * sizeof(atl_candidate) * ATL_LISTED;
    const size_t asks_len = rows * sizeof(atl_rank_ask);
    const size_t masks_len = static_cast<size_t>(masks) * words * sizeof(unsigned int);
    const size_t edits_len = edits * sizeof(atl_logit_edit);
    const size_t need = part(heads_len) + part(lists_len) + part(asks_len) + part(masks_len) + part(edits_len);
    cudaError_t e = cudaSuccess;
    if (need > scratch_len) {
        // No graph holds it, so the old one can go once the stream is done.
        e = cudaStreamSynchronize(g_stream);
        if (e == cudaSuccess) e = cudaFree(scratch);
        scratch = nullptr;
        scratch_len = 0;
        if (e != cudaSuccess) return e;
        char* grown = nullptr;
        e = cudaMalloc(&grown, need);
        if (e != cudaSuccess) return e;
        scratch = grown;
        scratch_len = need;
    }
    auto* heads = reinterpret_cast<atl_rank_head*>(scratch);
    auto* lists = reinterpret_cast<atl_candidate*>(scratch + part(heads_len));
    auto* asks = reinterpret_cast<atl_rank_ask*>(scratch + part(heads_len) + part(lists_len));
    auto* bits = reinterpret_cast<unsigned int*>(scratch + part(heads_len) + part(lists_len) + part(asks_len));
    e = cudaMemcpyAsync(asks, host_asks, asks_len, cudaMemcpyHostToDevice, g_stream);
    if (e == cudaSuccess && masks > 0)
        e = cudaMemcpyAsync(bits, host_masks, masks_len, cudaMemcpyHostToDevice, g_stream);
    if (e != cudaSuccess) return e;
    if (edits > 0) {
        auto* changes = reinterpret_cast<atl_logit_edit*>(reinterpret_cast<char*>(bits) + part(masks_len));
        e = cudaMemcpyAsync(changes, host_edits, edits_len, cudaMemcpyHostToDevice, g_stream);
        if (e != cudaSuccess) return e;
        edit_logits_kernel<<<blocks_for(edits), BLOCK, 0, g_stream>>>(logits, changes, edits);
    }
    rank_rows_kernel<<<rows, BLOCK, 0, g_stream>>>(logits, vocab, asks, bits, words, heads, lists);
    const int status = launch_status();
    if (status != 0) return status;
    e = cudaMemcpyAsync(host_heads, heads, heads_len, cudaMemcpyDeviceToHost, g_stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(host_lists, lists, lists_len, cudaMemcpyDeviceToHost, g_stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(g_stream);
    return e;
}
