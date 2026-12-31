// The indexer of Qwen4's sparse attention: a key for every block of tokens,
// and the blocks each token sees. Must match the CPU reference in
// attunellm-cpu/src/blocks.rs.

#include "common.cuh"

constexpr int MAX_DIM = 512;      // values of an indexer's head: BlockIndex::valid
constexpr int MAX_QUERIES = 64;   // query heads a tile scores with, of up to TILE_VALUES values together:
constexpr int TILE_VALUES = 12288;  // must match BlockIndex::tile_rows (48 KB of floats)
constexpr int PIECE = 2048;       // blocks' keys a block of threads scores
constexpr int PICK_ROWS = 256;    // must match attunellm_core::blocks::PICK_ROWS

// Value i of a normed head of `v`, turned by `pos` in its first `rotary`
// values; `scale` is what the norm multiplies by.
__device__ inline float turned(const float* v, const float* weight, float scale, int i, int rotary, float pos,
                               float theta) {
    if (i >= rotary) return v[i] * scale * weight[i];
    const int half = rotary / 2;
    const int p = i < half ? i : i - half;
    const float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * p) / static_cast<float>(rotary));
    float sin_a, cos_a;
    sincosf(pos * inv_freq, &sin_a, &cos_a);
    const float a = v[p] * scale * weight[p];
    const float b = v[p + half] * scale * weight[p + half];
    return i < half ? a * cos_a - b * sin_a : b * cos_a + a * sin_a;
}

// One block of threads per touched block of tokens, which `finished` says it
// takes: those the step finishes, then the others, whose sums take the place
// of what the first may have read.
template <typename T>
__global__ void index_keys_kernel(const float* qk, int width, int dim, int rotary, int block, const float* weight,
                                  float eps, float theta, const unsigned int* positions, int rows,
                                  const unsigned int* touches, const unsigned int* entries, int slots, float* sums,
                                  T* cache, bool finished) {
    __shared__ float mean[MAX_DIM];
    const unsigned int* t = touches + 4 * blockIdx.x;
    const int first = static_cast<int>(t[0]), n = static_cast<int>(t[1]), before = static_cast<int>(t[2]);
    if ((before + n == block) != finished) return;
    if (first >= rows || n > rows - first || t[3] >= static_cast<unsigned int>(slots)) return;
    float* sum = sums + static_cast<size_t>(t[3]) * dim;
    float squares = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = before > 0 ? sum[i] : 0.0f;
        for (int r = first; r < first + n; ++r) v += qk[static_cast<size_t>(r + 1) * width - dim + i];
        if (finished) {
            v /= block;
            mean[i] = v;
            squares += v * v;
        } else {
            sum[i] = v;
        }
    }
    if (!finished) return;
    const float scale = 1.0f / sqrtf(block_sum(squares) / dim + eps);
    const float pos = static_cast<float>(positions[first] - before);
    T* key = cache + static_cast<size_t>(entries[blockIdx.x]) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        st(key + i, turned(mean, weight, scale, i, rotary, pos, theta));
}

// Where block k of a row's text is in the caches, in blocks.
__device__ inline unsigned int entry_of(const unsigned int* pages, int k, int per_page) {
    return pages[k / per_page] * per_page + k % per_page;
}

// scores[row - from][k] = sum over the heads of relu(q . key k), for rows
// [from, from + PICK_ROWS) and their complete blocks. One block of threads per
// tile of a chunk's rows and PIECE keys: it reads each key once for all of the
// tile's queries, a thread a key.
template <typename T>
__global__ void block_scores_kernel(const float* qk, int width, int heads, int dim, int rotary, int block,
                                    const float* weight, float eps, float theta, const unsigned int* positions,
                                    const T* cache, const unsigned int* page_table, int per_page, int max_pages,
                                    const unsigned int* seq_lens, int rows, const unsigned int* tiles, int from,
                                    float* scores, int stride) {
    extern __shared__ float shared[];
    float* queries = shared;  // [dim][query], normed and turned
    const unsigned int* tile = tiles + 2 * blockIdx.y;
    const int first = max(static_cast<int>(tile[0]), from);
    const int end = min(min(static_cast<int>(tile[0] + tile[1]), from + PICK_ROWS), rows);
    const int start = blockIdx.x * PIECE;
    if (first >= end) return;
    // A chunk's rows are in the order of its text: the last has most blocks.
    const int most = min(static_cast<int>(seq_lens[end - 1]) / block, stride);
    if (start >= most) return;
    const int n = min((end - first) * heads, min(MAX_QUERIES, TILE_VALUES / dim));
    // Each query's norm, a warp a query, and its values.
    const int lane = threadIdx.x % WARP;
    for (int g = threadIdx.x / WARP; g < n; g += blockDim.x / WARP) {
        const int r = first + g / heads;
        const float* v = qk + static_cast<size_t>(r) * width + (g % heads) * dim;
        float squares = 0.0f;
        for (int i = lane; i < dim; i += WARP) squares += v[i] * v[i];
        const float scale = 1.0f / sqrtf(warp_sum_all(squares) / dim + eps);
        for (int i = lane; i < dim; i += WARP)
            queries[i * n + g] = turned(v, weight, scale, i, rotary, static_cast<float>(positions[r]), theta);
    }
    __syncthreads();
    // The tile's rows are one chunk's: they have the same pages.
    const unsigned int* pages = page_table + static_cast<size_t>(first) * max_pages;
    for (int k = start + threadIdx.x; k < min(start + PIECE, most); k += blockDim.x) {
        const T* key = cache + static_cast<size_t>(entry_of(pages, k, per_page)) * dim;
        // Unrolled whole: registers, which no index may choose from.
        float dot[MAX_QUERIES];
#pragma unroll
        for (int g = 0; g < MAX_QUERIES; ++g) dot[g] = 0.0f;
        for (int i = 0; i < dim; i += 2) {
            const float2 v = ld2(key + i);
            const float* a = queries + i * n;
#pragma unroll
            for (int g = 0; g < MAX_QUERIES; ++g) {
                if (g >= n) break;
                dot[g] += v.x * a[g] + v.y * a[n + g];
            }
        }
        int r = first, h = 0;
        float sum = 0.0f;
#pragma unroll
        for (int g = 0; g < MAX_QUERIES; ++g) {
            if (g >= n) break;
            sum += dot[g] > 0.0f ? dot[g] : 0.0f;  // nothing of a NaN
            if (++h == heads) {
                if (k < static_cast<int>(seq_lens[r]) / block)
                    scores[static_cast<size_t>(r - from) * stride + k] = sum;
                ++r;
                h = 0;
                sum = 0.0f;
            }
        }
    }
}

// How many of the block's threads before this one said yes, and how many of
// all: `said` holds each warp's answers, a bit a lane.
__device__ inline int before_me(const unsigned int* said) {
    const int warp = threadIdx.x / WARP;
    int n = __popc(said[warp] & ((1u << (threadIdx.x % WARP)) - 1u));
    for (int w = 0; w < warp; ++w) n += __popc(said[w]);
    return n;
}

__device__ inline int in_all(const unsigned int* said) {
    int n = 0;
    for (int w = 0; w < BLOCK / WARP; ++w) n += __popc(said[w]);
    return n;
}

// One block of threads per row: the `picks` largest of its scores, the first
// of equals first, as a table of blocks in the order of the text with the
// unfinished one last. Scores are not negative, so their bits compare as they
// do: four rounds of counting by 8 bits each find the last one picked.
__global__ void pick_blocks_kernel(const float* scores, int stride, int picks, int block,
                                   const unsigned int* page_table, int per_page, int max_pages,
                                   const unsigned int* seq_lens, int from, unsigned int* table, unsigned int* lens) {
    __shared__ int counts[256];
    __shared__ unsigned int over[BLOCK / WARP];
    __shared__ unsigned int level[BLOCK / WARP];
    __shared__ unsigned int s_least;
    __shared__ int s_quota;
    const int r = from + blockIdx.x;
    const float* row = scores + static_cast<size_t>(blockIdx.x) * stride;
    const unsigned int* pages = page_table + static_cast<size_t>(r) * max_pages;
    unsigned int* own = table + static_cast<size_t>(r) * (picks + 1);
    const int len = static_cast<int>(seq_lens[r]);
    const int n = min(len / block, stride);
    const int taken = min(n, picks);
    if (threadIdx.x == 0) {
        const int tail = len % block;
        lens[r] = taken * block + tail;
        if (tail > 0) own[taken] = entry_of(pages, n, per_page);
    }
    if (n <= picks) {
        for (int k = threadIdx.x; k < n; k += blockDim.x) own[k] = entry_of(pages, k, per_page);
        return;
    }
    // `least`: the bits of the last score picked, found from the top; `quota`:
    // how many of those that share what is known of them are picked.
    unsigned int least = 0;
    int quota = picks;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) counts[i] = 0;
        __syncthreads();
        const unsigned int known = shift == 24 ? 0u : ~0u << (shift + 8);
        for (int k = threadIdx.x; k < n; k += blockDim.x) {
            const unsigned int bits = __float_as_uint(row[k]);
            if ((bits & known) == least) atomicAdd(&counts[(bits >> shift) & 255u], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int digit = 255;
            int left = quota;
            while (digit > 0 && counts[digit] < left) left -= counts[digit--];
            s_least = least | (static_cast<unsigned int>(digit) << shift);
            s_quota = left;
        }
        __syncthreads();
        least = s_least;
        quota = s_quota;
        __syncthreads();
    }
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    int done = 0, equals = 0;
    for (int k = threadIdx.x; done < picks && k - static_cast<int>(threadIdx.x) < n; k += blockDim.x) {
        const unsigned int bits = k < n ? __float_as_uint(row[k]) : 0u;
        const bool more = k < n && bits > least;
        const bool same = k < n && bits == least;
        const unsigned int said = __ballot_sync(0xffffffffu, same);
        if (lane == 0) level[warp] = said;
        __syncthreads();
        const bool take = more || (same && equals + before_me(level) < quota);
        const unsigned int took = __ballot_sync(0xffffffffu, take);
        if (lane == 0) over[warp] = took;
        __syncthreads();
        const int place = done + before_me(over);
        if (take && place < picks) own[place] = entry_of(pages, k, per_page);
        done += in_all(over);
        equals += in_all(level);
        __syncthreads();
    }
}

int atl_index_keys(const float* qk, int width, int dim, int rotary, int block, const float* weight, float eps,
                   float theta, const unsigned int* positions, int rows, const unsigned int* touches,
                   const unsigned int* entries, int n, int slots, float* sums, void* cache, int half) {
    if (dim > MAX_DIM) return static_cast<int>(cudaErrorInvalidValue);
    if (n == 0) return 0;
    for (const bool finished : {true, false}) {
        if (half) {
            index_keys_kernel<<<n, BLOCK, 0, g_stream>>>(qk, width, dim, rotary, block, weight, eps, theta, positions,
                                                         rows, touches, entries, slots, sums,
                                                         static_cast<__half*>(cache), finished);
        } else {
            index_keys_kernel<<<n, BLOCK, 0, g_stream>>>(qk, width, dim, rotary, block, weight, eps, theta, positions,
                                                         rows, touches, entries, slots, sums,
                                                         static_cast<float*>(cache), finished);
        }
        const int status = launch_status();
        if (status != 0) return status;
    }
    return 0;
}

int atl_pick_blocks(const float* qk, int width, int heads, int dim, int rotary, int block, int picks,
                    const float* weight, float eps, float theta, const unsigned int* positions, const void* cache,
                    int half, const unsigned int* page_table, int per_page, int max_pages,
                    const unsigned int* seq_lens, int rows, const unsigned int* tiles, int n_tiles, float* scores,
                    int stride, unsigned int* table, unsigned int* lens) {
    if (dim > MAX_DIM || dim % 2 != 0) return static_cast<int>(cudaErrorInvalidValue);
    if (rows == 0) return 0;
    const dim3 grid((stride + PIECE - 1) / PIECE, n_tiles);
    const size_t shared = static_cast<size_t>(min(MAX_QUERIES, TILE_VALUES / dim)) * dim * sizeof(float);
    for (int from = 0; from < rows; from += PICK_ROWS) {
        if (half) {
            block_scores_kernel<<<grid, BLOCK, shared, g_stream>>>(
                qk, width, heads, dim, rotary, block, weight, eps, theta, positions,
                static_cast<const __half*>(cache), page_table, per_page, max_pages, seq_lens, rows, tiles, from,
                scores, stride);
        } else {
            block_scores_kernel<<<grid, BLOCK, shared, g_stream>>>(
                qk, width, heads, dim, rotary, block, weight, eps, theta, positions,
                static_cast<const float*>(cache), page_table, per_page, max_pages, seq_lens, rows, tiles, from,
                scores, stride);
        }
        int status = launch_status();
        if (status != 0) return status;
        pick_blocks_kernel<<<min(PICK_ROWS, rows - from), BLOCK, 0, g_stream>>>(
            scores, stride, picks, block, page_table, per_page, max_pages, seq_lens, from, table, lens);
        status = launch_status();
        if (status != 0) return status;
    }
    return 0;
}
