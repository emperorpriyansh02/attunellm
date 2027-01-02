// Paged causal attention: every row attends to its sequence's positions
// 0..seq_lens[row], or with a window w > 0 to the last w of them,
// seq_lens[row] - w .. seq_lens[row] (Mistral's sliding window), or with w < 0
// to its range, seq_lens[rows + row] .. seq_lens[row]. Position t
// of row b lives in cache slot
//     page_table[b * max_pages + t / page_size] * page_size + t % page_size.
// Query head h reads key/value head h / (n_heads / n_kv_heads).
//
// Four kernels compute the same result and split the work differently:
//   reference  one block per (query head, row): the oracle (slice 5)
//   grouped    one block per (KV head, row): keys and values read once for
//              all query heads of the group
//   split-KV   grouped, with the context split over blocks of SPLIT_KEYS
//              positions, then merged (flash-decoding)
//   tiled      one block per (KV head, tile of a chunk's rows): keys and
//              values loaded into shared memory once for the whole tile, with
//              an online softmax (flash-attention 2)
//   flash-decode  one block per (KV head, row, split of the row's own length):
//              warps read whole key and value rows (coalesced) with an online
//              softmax for the group; the last block of a row merges
//   batch-decode  flash-decode's grid and merge, for many rows: a lane scores
//              a whole key for the group, the softmax runs per tile of 32 keys
//   tensor-decode  flash-decode's grid and merge with tensor cores: each warp
//              takes 16 keys at a time, scores the whole query group with
//              mma.m16n8k8 and sums values the same way (f16 and int8 caches only)
//   tensor-prefill  one block per (query head, tile of up to 64 of a chunk's
//              rows), 16 rows a warp: flash-attention 2 on tensor cores, keys
//              and values through shared memory 64 at a time (f16 and int8 caches only)

#include <type_traits>

#include "common.cuh"

constexpr int SPLIT_KEYS = 256;   // must match attunellm_core::backend::SPLIT_KEYS
constexpr int SPLIT_GROUP = 8;    // must match attunellm_core::backend::SPLIT_GROUP
constexpr int WARPS = BLOCK / WARP;
constexpr int MAX_QPW = 8;        // query vectors per warp in the tiled kernel (64 / 8 warps)
constexpr int MAX_DPL = 4;        // head values per lane in the tiled kernel (128 / 32)

__device__ inline size_t slot_of(const unsigned int* pages, int t, int page_size) {
    return static_cast<size_t>(pages[t / page_size]) * page_size + t % page_size;
}

// The first position a row sees: of its last `window` (0: of all), or with a
// window below 0 the one `rows` entries on in seq_lens.
__device__ inline int row_start(const unsigned int* seq_lens, int row, int rows, int window) {
    const int len = static_cast<int>(seq_lens[row]);
    if (window < 0) return min(static_cast<int>(seq_lens[rows + row]), len);
    return window > 0 && len > window ? len - window : 0;
}

// How scores differ from plain scaled dot products (Gemma): a row sees only
// its window or range (row_start), scores are soft-capped to
// softcap * tanh(s / softcap) (0: not), and q . k is multiplied by `scale`
// (resolved by the launcher: head_dim^-1/2 unless the model says).
struct ScoreRules {
    int window;
    float softcap;
    float scale;
    int rows;
    __device__ int first(const unsigned int* seq_lens, int row) const {
        return row_start(seq_lens, row, rows, window);
    }
    __device__ float cap(float s) const { return softcap > 0.0f ? softcap * tanhf(s / softcap) : s; }
};

// The first position any of rows [first, first + count) attends to.
__device__ inline int tile_start(const unsigned int* seq_lens, int first, int count, int rows,
                                 int window) {
    if (window == 0) return 0;
    int lo = 0x7fffffff;
    for (int r = first; r < first + count; ++r) lo = min(lo, row_start(seq_lens, r, rows, window));
    return lo;
}

// ---------------------------------------------------------------- reference

// K and V, here and below, are how the caches of the keys and the values are
// read: pointers to floats or halves, an Int8Cache, or an Int4Cache for V.
template <typename K, typename V>
__global__ void reference_kernel(const float* q, K k_cache, V v_cache,
                                 const unsigned int* page_table, const unsigned int* seq_lens,
                                 float* scores, float* out, int n_heads, int n_kv_heads,
                                 int head_dim, int page_size, int max_pages, ScoreRules r) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int seq_len = static_cast<int>(seq_lens[b]);
    int kv_dim = n_kv_heads * head_dim;
    int q_dim = n_heads * head_dim;
    int kv_offset = (h / (n_heads / n_kv_heads)) * head_dim;
    const unsigned int* pages = page_table + static_cast<size_t>(b) * max_pages;
    const float* q_head = q + static_cast<size_t>(b) * q_dim + h * head_dim;
    float* s = scores + (static_cast<size_t>(b) * n_heads + h) * max_pages * page_size;
    int first = r.first(seq_lens, b);

    float local_max = -INFINITY;
    for (int t = first + threadIdx.x; t < seq_len; t += blockDim.x) {
        K k = k_cache + slot_of(pages, t, page_size) * kv_dim + kv_offset;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_head[d] * ld(k + d);
        s[t] = r.cap(dot * r.scale);
        local_max = fmaxf(local_max, s[t]);
    }
    float max_score = block_max(local_max);
    float local_sum = 0.0f;
    for (int t = first + threadIdx.x; t < seq_len; t += blockDim.x) {
        s[t] = expf(s[t] - max_score);
        local_sum += s[t];
    }
    float sum = block_sum(local_sum);
    for (int t = first + threadIdx.x; t < seq_len; t += blockDim.x) s[t] /= sum;
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = first; t < seq_len; ++t) {
            acc += s[t] * ld(v_cache + slot_of(pages, t, page_size) * kv_dim + kv_offset + d);
        }
        out[static_cast<size_t>(b) * q_dim + h * head_dim + d] = acc;
    }
}

// ---------------------------------------------------------------- grouped

// Scores for positions [start, end) of row b and every query head of KV head
// kvh, one warp per position with the lanes across the head: the key is read
// once (coalesced) for the whole group. Score of head j, position t goes to
// s[j * stride + (t - start)].
template <typename K>
__device__ void group_scores(const float* qs, K k_cache, const unsigned int* pages,
                             float* s, int stride, int start, int end, int group, int head_dim,
                             int kv_dim, int kv_offset, int page_size, ScoreRules r) {
    int lane = threadIdx.x % WARP;
    for (int t = start + threadIdx.x / WARP; t < end; t += WARPS) {
        K k = k_cache + slot_of(pages, t, page_size) * kv_dim + kv_offset;
        for (int j = 0; j < group; ++j) {
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += WARP) dot += qs[j * head_dim + d] * ld(k + d);
            dot = warp_sum(dot);
            if (lane == 0) s[j * stride + (t - start)] = r.cap(dot * r.scale);
        }
    }
}

template <typename K, typename V>
__global__ void grouped_kernel(const float* q, K k_cache, V v_cache,
                               const unsigned int* page_table, const unsigned int* seq_lens,
                               float* scores, float* out, int n_heads, int n_kv_heads,
                               int head_dim, int page_size, int max_pages, ScoreRules r) {
    extern __shared__ float qs[];  // the group's queries: group × head_dim
    int kvh = blockIdx.x;
    int b = blockIdx.y;
    int group = n_heads / n_kv_heads;
    int seq_len = static_cast<int>(seq_lens[b]);
    int kv_dim = n_kv_heads * head_dim;
    int q_dim = n_heads * head_dim;
    int kv_offset = kvh * head_dim;
    int max_len = max_pages * page_size;
    const unsigned int* pages = page_table + static_cast<size_t>(b) * max_pages;
    const float* q_group = q + static_cast<size_t>(b) * q_dim + kvh * group * head_dim;
    // Head j's scores: the reference layout, row b, query head kvh * group + j.
    float* s = scores + (static_cast<size_t>(b) * n_heads + kvh * group) * max_len;
    int first = r.first(seq_lens, b);

    for (int i = threadIdx.x; i < group * head_dim; i += blockDim.x) qs[i] = q_group[i];
    __syncthreads();
    // Scores of positions [first, seq_len) at s[j * max_len + t - first].
    group_scores(qs, k_cache, pages, s, max_len, first, seq_len, group, head_dim, kv_dim,
                 kv_offset, page_size, r);
    __syncthreads();
    int n = seq_len - first;
    for (int j = 0; j < group; ++j) {
        float* sj = s + static_cast<size_t>(j) * max_len;
        float local_max = -INFINITY;
        for (int t = threadIdx.x; t < n; t += blockDim.x) local_max = fmaxf(local_max, sj[t]);
        float max_score = block_max(local_max);
        float local_sum = 0.0f;
        for (int t = threadIdx.x; t < n; t += blockDim.x) {
            sj[t] = expf(sj[t] - max_score);
            local_sum += sj[t];
        }
        float sum = block_sum(local_sum);
        for (int t = threadIdx.x; t < n; t += blockDim.x) sj[t] /= sum;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < group * head_dim; i += blockDim.x) {
        int j = i / head_dim;
        int d = i % head_dim;
        const float* sj = s + static_cast<size_t>(j) * max_len;
        float acc = 0.0f;
        for (int t = first; t < seq_len; ++t) {
            acc += sj[t - first] * ld(v_cache + slot_of(pages, t, page_size) * kv_dim + kv_offset + d);
        }
        out[static_cast<size_t>(b) * q_dim + (kvh * group + j) * head_dim + d] = acc;
    }
}

// ---------------------------------------------------------------- split-KV

// Each block handles one split of SPLIT_KEYS positions for one KV head and
// row, and writes, per query head of the group, its maximum score m, its sum
// of exp(score - m), and its unnormalised output Σ exp(score - m) · v, to
// part = scores + ((row * n_heads + head) * splits + split) * (head_dim + 2).
// An empty split writes m = -inf, sum = 0.
template <typename K, typename V>
__global__ void split_kernel(const float* q, K k_cache, V v_cache,
                             const unsigned int* page_table, const unsigned int* seq_lens,
                             float* partial, int n_heads, int n_kv_heads, int head_dim,
                             int page_size, int max_pages, int splits, ScoreRules r) {
    extern __shared__ float shared[];
    int kvh = blockIdx.x;
    int b = blockIdx.y;
    int split = blockIdx.z;
    int group = n_heads / n_kv_heads;
    int seq_len = static_cast<int>(seq_lens[b]);
    int end = min(split * SPLIT_KEYS + SPLIT_KEYS, seq_len);
    int start = max(split * SPLIT_KEYS, r.first(seq_lens, b));
    int stride = head_dim + 2;
    auto part = [&](int j) {
        return partial + ((static_cast<size_t>(b) * n_heads + kvh * group + j) * splits + split) * stride;
    };
    if (start >= end) {
        for (int j = threadIdx.x; j < group; j += blockDim.x) {
            part(j)[0] = -INFINITY;
            part(j)[1] = 0.0f;
        }
        return;  // the whole block leaves together
    }
    // Up to SPLIT_GROUP heads at a time: a whole group of 16 with heads of 512
    // (Gemma 4 12B) is more than a block's shared memory.
    int most = min(group, SPLIT_GROUP);
    float* qs = shared;                      // most × head_dim
    float* s = shared + most * head_dim;     // most × SPLIT_KEYS
    int kv_dim = n_kv_heads * head_dim;
    int kv_offset = kvh * head_dim;
    int n = end - start;
    const unsigned int* pages = page_table + static_cast<size_t>(b) * max_pages;
    const float* q_group = q + static_cast<size_t>(b) * n_heads * head_dim + kvh * group * head_dim;

    for (int first = 0; first < group; first += most) {
        int heads = min(most, group - first);
        __syncthreads();  // every thread is done with the heads before
        for (int i = threadIdx.x; i < heads * head_dim; i += blockDim.x) qs[i] = q_group[first * head_dim + i];
        __syncthreads();
        group_scores(qs, k_cache, pages, s, SPLIT_KEYS, start, end, heads, head_dim, kv_dim, kv_offset,
                     page_size, r);
        __syncthreads();
        for (int j = 0; j < heads; ++j) {
            float* sj = s + j * SPLIT_KEYS;
            float local_max = -INFINITY;
            for (int i = threadIdx.x; i < n; i += blockDim.x) local_max = fmaxf(local_max, sj[i]);
            float max_score = block_max(local_max);
            float local_sum = 0.0f;
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                sj[i] = expf(sj[i] - max_score);
                local_sum += sj[i];
            }
            float sum = block_sum(local_sum);
            if (threadIdx.x == 0) {
                part(first + j)[0] = max_score;
                part(first + j)[1] = sum;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < heads * head_dim; i += blockDim.x) {
            int j = i / head_dim;
            int d = i % head_dim;
            const float* sj = s + j * SPLIT_KEYS;
            float acc = 0.0f;
            for (int k = 0; k < n; ++k) {
                acc += sj[k] * ld(v_cache + slot_of(pages, start + k, page_size) * kv_dim + kv_offset + d);
            }
            part(first + j)[2 + d] = acc;
        }
    }
}

// One block per (query head, row): rescales every split to the common maximum
// and divides by the total.
__global__ void merge_kernel(const float* partial, float* out, int n_heads, int head_dim,
                             int splits) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int stride = head_dim + 2;
    const float* parts = partial + (static_cast<size_t>(b) * n_heads + h) * splits * stride;
    float m = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) {
        if (parts[sp * stride + 1] > 0.0f) m = fmaxf(m, parts[sp * stride]);
    }
    float total = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        float l = parts[sp * stride + 1];
        if (l > 0.0f) total += l * expf(parts[sp * stride] - m);
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int sp = 0; sp < splits; ++sp) {
            if (parts[sp * stride + 1] > 0.0f) {
                acc += parts[sp * stride + 2 + d] * expf(parts[sp * stride] - m);
            }
        }
        out[(static_cast<size_t>(b) * n_heads + h) * head_dim + d] = acc / total;
    }
}

// ---------------------------------------------------------------- tiled

// One block per (KV head, tile). A tile is up to tile_rows consecutive rows of
// one chunk: they share the chunk's page table and have consecutive positions.
// Its query vectors (rows × the group's heads) go to shared memory; each warp
// owns up to MAX_QPW of them and keeps their running maximum, sum and output
// in registers. Keys and values arrive key_tile positions at a time.
template <typename K, typename V>
__global__ void tiled_kernel(const float* q, K k_cache, V v_cache,
                             const unsigned int* page_table, const unsigned int* seq_lens,
                             const unsigned int* tiles, float* out, int n_heads, int n_kv_heads,
                             int head_dim, int page_size, int max_pages, int rows, int tile_rows,
                             int key_tile, int window) {
    extern __shared__ float shared[];
    int kvh = blockIdx.x;
    int first = static_cast<int>(tiles[2 * blockIdx.y]);
    int count = static_cast<int>(tiles[2 * blockIdx.y + 1]);
    if (first >= rows) return;
    count = min(min(count, rows - first), tile_rows);  // never past the rows or the shared memory
    if (count <= 0) return;
    int group = n_heads / n_kv_heads;
    int nq = count * group;
    int kv_dim = n_kv_heads * head_dim;
    int q_dim = n_heads * head_dim;
    int kv_offset = kvh * head_dim;
    int lane = threadIdx.x % WARP;
    int warp = threadIdx.x / WARP;
    const unsigned int* pages = page_table + static_cast<size_t>(first) * max_pages;
    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    float* qs = shared;                                        // tile_rows·group × head_dim
    float* ks = qs + tile_rows * group * head_dim;             // key_tile × (head_dim + 1)
    float* vs = ks + key_tile * (head_dim + 1);                // key_tile × head_dim
    for (int i = threadIdx.x; i < nq * head_dim; i += blockDim.x) {
        int v = i / head_dim;
        int d = i % head_dim;
        int r = first + v / group;
        qs[i] = q[static_cast<size_t>(r) * q_dim + (kvh * group + v % group) * head_dim + d];
    }
    int max_len = 0;
    for (int r = first; r < first + count; ++r) max_len = max(max_len, static_cast<int>(seq_lens[r]));

    float m[MAX_QPW], l[MAX_QPW], acc[MAX_QPW][MAX_DPL];
    int len[MAX_QPW], low[MAX_QPW];
#pragma unroll
    for (int i = 0; i < MAX_QPW; ++i) {
        int v = warp + i * WARPS;
        m[i] = -INFINITY;
        l[i] = 0.0f;
        len[i] = v < nq ? static_cast<int>(seq_lens[first + v / group]) : 0;
        low[i] = v < nq ? row_start(seq_lens, first + v / group, rows, window) : 0;
#pragma unroll
        for (int c = 0; c < MAX_DPL; ++c) acc[i][c] = 0.0f;
    }

    for (int t0 = tile_start(seq_lens, first, count, rows, window); t0 < max_len; t0 += key_tile) {
        __syncthreads();  // the previous tile is no longer read
        for (int i = threadIdx.x; i < key_tile * head_dim; i += blockDim.x) {
            int k = i / head_dim;
            int d = i % head_dim;
            int t = t0 + k;
            float kv = 0.0f, vv = 0.0f;
            if (t < max_len) {
                size_t at = slot_of(pages, t, page_size) * kv_dim + kv_offset + d;
                kv = ld(k_cache + at);
                vv = ld(v_cache + at);
            }
            ks[k * (head_dim + 1) + d] = kv;
            vs[k * head_dim + d] = vv;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < MAX_QPW; ++i) {
            int v = warp + i * WARPS;
            if (v >= nq) break;  // the same for every lane of the warp
            int t = t0 + lane;
            float s = -INFINITY;
            if (lane < key_tile && t < len[i] && t >= low[i]) {
                const float* qv = qs + v * head_dim;
                const float* kr = ks + lane * (head_dim + 1);
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qv[d] * kr[d];
                s = dot * scale;
            }
            float m_new = fmaxf(m[i], warp_max_all(s));
            if (m_new == -INFINITY) continue;  // nothing to attend to yet
            float p = s == -INFINITY ? 0.0f : expf(s - m_new);
            float corr = expf(m[i] - m_new);
            l[i] = l[i] * corr + warp_sum_all(p);
#pragma unroll
            for (int c = 0; c < MAX_DPL; ++c) acc[i][c] *= corr;
            for (int k = 0; k < key_tile; ++k) {
                float pk = __shfl_sync(0xffffffff, p, k);
                if (pk == 0.0f) continue;
#pragma unroll
                for (int c = 0; c < MAX_DPL; ++c) {
                    int d = lane + c * WARP;
                    if (d < head_dim) acc[i][c] += pk * vs[k * head_dim + d];
                }
            }
            m[i] = m_new;
        }
    }
#pragma unroll
    for (int i = 0; i < MAX_QPW; ++i) {
        int v = warp + i * WARPS;
        if (v >= nq) break;
        int r = first + v / group;
        float* o = out + static_cast<size_t>(r) * q_dim + (kvh * group + v % group) * head_dim;
#pragma unroll
        for (int c = 0; c < MAX_DPL; ++c) {
            int d = lane + c * WARP;
            if (d < head_dim) o[d] = acc[i][c] / l[i];
        }
    }
}

// ---------------------------------------------------------------- flash-decode

// The next N values of a head.
template <int N, typename P>
__device__ inline void ld_run(P p, float (&x)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) x[i] = ld(p + i);
}
template <int N>
__device__ inline void ld_run(const Int8Cache& p, float (&x)[N]) {
    const signed char* c = p.codes + p.at;
    const float unit = unit_of(p);
    if constexpr (N % 4 == 0) {
#pragma unroll
        for (int i = 0; i < N; i += 4) {
            const char4 four = *reinterpret_cast<const char4*>(c + i);
            x[i] = four.x * unit;
            x[i + 1] = four.y * unit;
            x[i + 2] = four.z * unit;
            x[i + 3] = four.w * unit;
        }
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) x[i] = c[i] * unit;
    }
}

template <int N>
__device__ inline void ld_run(const Int4Cache& p, float (&x)[N]) {
    if constexpr (N == 1 || N > INT4_GROUP || (N & (N - 1)) != 0) {
        // One value, or a head that is no power of two, which no int4 cache has.
#pragma unroll
        for (int i = 0; i < N; ++i) x[i] = ld(p + i);
    } else {
        const unsigned char* c = p.codes + (p.at >> 1);
        const float step = p.mult() * unit_of(p);
#pragma unroll
        for (int i = 0; i < N; i += 8) {
            unsigned int w;
            if constexpr (N >= 8)
                w = *reinterpret_cast<const unsigned int*>(c + i / 2);
            else if constexpr (N == 4)
                w = *reinterpret_cast<const unsigned short*>(c);
            else
                w = *c;
#pragma unroll
            for (int j = 0; j < 8 && i + j < N; ++j)
                x[i + j] = (static_cast<int>((w >> (4 * j)) & 15u) - 8) * step;
        }
    }
}

constexpr int FLASH_KEYS = 32;      // must match attunellm_core::backend::FLASH_KEYS
constexpr int FLASH_MAX_GROUP = 8;  // must match attunellm_core::backend::FLASH_MAX_GROUP
constexpr int FLASH_WARPS = 4;

// The most query heads a flash-decode block takes, with lanes of `dpl` head
// values: each holds a query and an output of so many in registers, and the
// warps' outputs meet in shared memory.
__host__ __device__ constexpr int flash_most(int dpl) { return dpl > 8 ? 4 : FLASH_MAX_GROUP; }

// In how many equal parts a KV head's query group goes to blocks.
inline int flash_parts(int group, int dpl) {
    int parts = (group + flash_most(dpl) - 1) / flash_most(dpl);
    while (group % parts != 0) ++parts;
    return parts;
}

// A load another block's writes are visible to (after its __threadfence):
// volatile reads go past the L1 cache, which is not kept coherent.
__device__ inline float load_l2(const float* p) { return *static_cast<const volatile float*>(p); }

// How many splits row b uses: enough for FLASH_KEYS keys each, at most the
// grid's. The same on every block, so they agree on who exists.
__device__ inline int flash_used(int seq_len, int grid_splits) {
    int want = (seq_len + FLASH_KEYS - 1) / FLASH_KEYS;
    want = want < 1 ? 1 : want;
    return want < grid_splits ? want : grid_splits;
}

// Merges a block's warps and then, when the row is split, its splits. Each
// warp has left its unnormalised output, maximum and total for every query
// head of the group in `shared` ([warp][g][head_dim], then [warp][g] twice).
// With one split the result goes straight to `out`. With several, each block
// leaves its sum, maximum and total in `scratch` (row b, head h has
// max_splits * (head_dim + 2) values there); the last block to finish, told
// by an atomic ticket, merges them and puts the ticket back to 0.
__device__ void flash_merge(float* shared, int head_dim, int group, int kvh, int b, int split,
                            int used, int n_heads, int n_kv_heads, int max_splits,
                            float* scratch, float* out, unsigned int* tickets) {
    __shared__ bool last;
    const int HD = head_dim;
    float* sm_acc = shared;
    float* sm_m = shared + FLASH_WARPS * group * HD;
    float* sm_l = sm_m + FLASH_WARPS * group;
    __syncthreads();
    for (int idx = threadIdx.x; idx < group * HD; idx += blockDim.x) {
        int g = idx / HD;
        int d = idx % HD;
        float mx = -INFINITY;
        for (int w = 0; w < FLASH_WARPS; ++w) mx = fmaxf(mx, sm_m[w * group + g]);
        float sum = 0.0f;
        float o = 0.0f;
        for (int w = 0; w < FLASH_WARPS; ++w) {
            float f = sm_m[w * group + g] == -INFINITY ? 0.0f : expf(sm_m[w * group + g] - mx);
            sum += sm_l[w * group + g] * f;
            o += sm_acc[(w * group + g) * HD + d] * f;
        }
        int h = kvh * group + g;
        if (used == 1) {
            out[(static_cast<size_t>(b) * n_heads + h) * HD + d] = sum > 0.0f ? o / sum : 0.0f;
        } else {
            float* part = scratch + (static_cast<size_t>(b) * n_heads + h) * max_splits * (HD + 2);
            part[split * HD + d] = o;
            if (d == 0) {
                part[max_splits * HD + split] = mx;
                part[max_splits * HD + max_splits + split] = sum;
            }
        }
    }
    if (used == 1) return;
    // Publish this split, then take a ticket; the last one merges.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int ticket = atomicAdd(tickets + static_cast<size_t>(b) * n_kv_heads + kvh, 1u);
        last = ticket == static_cast<unsigned int>(used - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int idx = threadIdx.x; idx < group * HD; idx += blockDim.x) {
        int g = idx / HD;
        int d = idx % HD;
        int h = kvh * group + g;
        const float* part = scratch + (static_cast<size_t>(b) * n_heads + h) * max_splits * (HD + 2);
        float mx = -INFINITY;
        for (int sp = 0; sp < used; ++sp) mx = fmaxf(mx, load_l2(part + max_splits * HD + sp));
        float sum = 0.0f;
        float o = 0.0f;
        for (int sp = 0; sp < used; ++sp) {
            float ms = load_l2(part + max_splits * HD + sp);
            float f = ms == -INFINITY ? 0.0f : expf(ms - mx);
            sum += load_l2(part + max_splits * HD + max_splits + sp) * f;
            o += load_l2(part + sp * HD + d) * f;
        }
        out[(static_cast<size_t>(b) * n_heads + h) * HD + d] = sum > 0.0f ? o / sum : 0.0f;
    }
    if (threadIdx.x == 0) tickets[static_cast<size_t>(b) * n_kv_heads + kvh] = 0;
}

// The softmax-weighted values of positions [start, end) of row b, for every
// query head of KV head kvh. Lane l holds head values [l * DPL, l * DPL + DPL).
// With one split the result goes straight to `out`. With several, each block
// leaves its unnormalised sum, maximum and total in `scratch` (row b, head h
// has max_splits * (head_dim + 2) values there); the last block to finish,
// told by an atomic ticket, merges them and puts the ticket back to 0.
template <typename K, typename V, int DPL, bool BATCH>
__global__ void flash_decode_kernel(const float* q, K k_cache, V v_cache,
                                    const unsigned int* page_table,
                                    const unsigned int* seq_lens, float* scratch, float* out,
                                    unsigned int* tickets, int n_heads, int n_kv_heads,
                                    int page_size, int max_pages, int max_splits, int parts,
                                    ScoreRules r) {
    constexpr int HD = DPL * WARP;
    constexpr int G = flash_most(DPL);  // query heads a block at most
    // FLASH_WARPS * group * (HD + 2) to merge the warps; with BATCH also the
    // group's queries (group * HD) and each warp's tile of weights
    // (FLASH_WARPS * group * WARP).
    extern __shared__ float shared[];
    int kvh = blockIdx.x;
    int b = blockIdx.y;
    int split = blockIdx.z;
    int lane = threadIdx.x % WARP;
    int warp = threadIdx.x / WARP;
    int seq_len = static_cast<int>(seq_lens[b]);
    // The row's positions [first, seq_len), split evenly.
    int first = r.first(seq_lens, b);
    int len = seq_len - first;
    int used = flash_used(len, static_cast<int>(gridDim.z));
    if (split >= used) return;
    int per = (len + used - 1) / used;
    int start = first + split * per;
    int end = start + per < seq_len ? start + per : seq_len;
    int group = n_heads / n_kv_heads;
    int kv_dim = n_kv_heads / parts * HD;
    int kv_offset = kvh / parts * HD;
    const unsigned int* pages = page_table + static_cast<size_t>(b) * max_pages;
    float scale = r.scale;

    float qv[G][DPL];
    float m[G];
    float l[G];
    float acc[G][DPL];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            acc[g][i] = 0.0f;
            qv[g][i] = !BATCH && g < group ? q[(static_cast<size_t>(b) * n_heads + kvh * group + g) * HD +
                                     lane * DPL + i] *
                                       scale
                                 : 0.0f;
        }
    }
    if constexpr (BATCH) {
        float* sq = shared + FLASH_WARPS * group * (HD + 2);  // [g][HD], scaled
        float* my_p = sq + group * HD + warp * group * WARP;   // this warp's [g][WARP]
        for (int i = threadIdx.x; i < group * HD; i += blockDim.x)
            sq[i] = q[(static_cast<size_t>(b) * n_heads + kvh * group) * HD + i] * scale;
        __syncthreads();
        for (int t0 = start + warp * WARP; t0 < end; t0 += FLASH_WARPS * WARP) {
            // Scores: lane l takes key t0 + l, read once for every query head.
            int t = t0 + lane;
            bool valid = t < end;
            float sc[G];
#pragma unroll
            for (int g = 0; g < G; ++g) sc[g] = 0.0f;
            if (valid) {
                K kr = k_cache + slot_of(pages, t, page_size) * kv_dim + kv_offset;
#pragma unroll 4
                for (int d = 0; d < HD; d += 2) {
                    float2 kd = ld2(kr + d);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        if (g >= group) break;
                        sc[g] += sq[g * HD + d] * kd.x + sq[g * HD + d + 1] * kd.y;
                    }
                }
            }
            // One online-softmax update per tile, not per key.
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g >= group) break;
                float s_g = valid ? r.cap(sc[g]) : -INFINITY;
                float m_new = fmaxf(m[g], warp_max_all(s_g));
                float keep = expf(m[g] - m_new);  // 0 for the first tile
                float p = valid ? expf(s_g - m_new) : 0.0f;
                l[g] = l[g] * keep + warp_sum_all(p);
#pragma unroll
                for (int i = 0; i < DPL; ++i) acc[g][i] *= keep;
                m[g] = m_new;
                my_p[g * WARP + lane] = p;
            }
            __syncwarp();
            // Values: lanes across the head, one key at a time, weights from
            // shared memory.
            int n = end - t0 < WARP ? end - t0 : WARP;
            for (int j = 0; j < n; ++j) {
                size_t at = slot_of(pages, t0 + j, page_size) * kv_dim + kv_offset + lane * DPL;
                float vr[DPL];
                ld_run(v_cache + at, vr);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (g >= group) break;
                    float pj = my_p[g * WARP + j];
#pragma unroll
                    for (int i = 0; i < DPL; ++i) acc[g][i] += pj * vr[i];
                }
            }
            __syncwarp();
        }
    } else
    for (int t = start + warp; t < end; t += FLASH_WARPS) {
        size_t at = slot_of(pages, t, page_size) * kv_dim + kv_offset + lane * DPL;
        float kr[DPL];
        float vr[DPL];
        ld_run(k_cache + at, kr);
        ld_run(v_cache + at, vr);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g >= group) break;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < DPL; ++i) dot += qv[g][i] * kr[i];
            float score = r.cap(warp_sum_all(dot));
            float m_new = fmaxf(m[g], score);
            float keep = expf(m[g] - m_new);  // 0 for the first key
            float p = expf(score - m_new);
            l[g] = l[g] * keep + p;
#pragma unroll
            for (int i = 0; i < DPL; ++i) acc[g][i] = acc[g][i] * keep + p * vr[i];
            m[g] = m_new;
        }
    }
    // The warps' partial results, then one per (head, value) across them.
    float* sm_acc = shared;                                    // [warp][g][HD]
    float* sm_m = shared + FLASH_WARPS * group * HD;           // [warp][g]
    float* sm_l = sm_m + FLASH_WARPS * group;                  // [warp][g]
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= group) break;
#pragma unroll
        for (int i = 0; i < DPL; ++i) sm_acc[(warp * group + g) * HD + lane * DPL + i] = acc[g][i];
        if (lane == 0) {
            sm_m[warp * group + g] = m[g];
            sm_l[warp * group + g] = l[g];
        }
    }
    flash_merge(shared, HD, group, kvh, b, split, used, n_heads, n_kv_heads, max_splits, scratch,
                out, tickets);
}

template <typename K, typename V, int DPL, bool BATCH>
static void launch_flash(dim3 grid, size_t shared, const float* q, K k_cache,
                         V v_cache, const unsigned int* page_table,
                         const unsigned int* seq_lens, float* scratch, float* out, int n_heads,
                         int n_kv_heads, int page_size, int max_pages, int max_splits,
                         int parts, ScoreRules r) {
    flash_decode_kernel<K, V, DPL, BATCH><<<grid, FLASH_WARPS * WARP, shared, g_stream>>>(
        q, k_cache, v_cache, page_table, seq_lens, scratch, out, g_flash_tickets, n_heads,
        n_kv_heads, page_size, max_pages, max_splits, parts, r);
}

// Splits so that the grid has about two blocks per SM, at most max_splits.
template <typename K, typename V>
static int flash_decode(const float* q, K k_cache, V v_cache,
                        const unsigned int* page_table, const unsigned int* seq_lens,
                        float* scratch, float* out, int n_heads, int n_kv_heads, int head_dim,
                        int page_size, int max_pages, int batch, int max_splits, bool tiles,
                        ScoreRules r) {
    if (head_dim % WARP != 0 || (head_dim > 8 * WARP && head_dim != 10 * WARP && head_dim != 16 * WARP))
        return static_cast<int>(cudaErrorInvalidValue);
    // A query group larger than a block holds is several blocks' work, each
    // with the KV head to itself: as if there were `parts` times as many.
    int parts = flash_parts(n_heads / n_kv_heads, head_dim / WARP);
    n_kv_heads *= parts;
    if (static_cast<size_t>(batch) * n_kv_heads > FLASH_TICKETS)
        return static_cast<int>(cudaErrorInvalidValue);
    int blocks = n_kv_heads * batch;
    int splits = (2 * g_sms + blocks - 1) / blocks;
    splits = splits < 1 ? 1 : (splits > max_splits ? max_splits : splits);
    dim3 grid(n_kv_heads, batch, splits);
    int group = n_heads / n_kv_heads;
    size_t shared = static_cast<size_t>(FLASH_WARPS) * group * (head_dim + 2) * sizeof(float);
    if (tiles) shared += static_cast<size_t>(group) * (head_dim + FLASH_WARPS * WARP) * sizeof(float);
    switch (head_dim / WARP) {
#define FLASH_CASE(D)                                                                          \
    case D:                                                                                    \
        if (tiles)                                                                             \
            launch_flash<K, V, D, true>(grid, shared, q, k_cache, v_cache, page_table, seq_lens, \
                                      scratch, out, n_heads, n_kv_heads, page_size, max_pages,  \
                                      max_splits, parts, r);                                   \
        else                                                                                   \
            launch_flash<K, V, D, false>(grid, shared, q, k_cache, v_cache, page_table, seq_lens,\
                                       scratch, out, n_heads, n_kv_heads, page_size, max_pages, \
                                       max_splits, parts, r);                                  \
        break;
        FLASH_CASE(1)
        FLASH_CASE(2)
        FLASH_CASE(3)
        FLASH_CASE(4)
        FLASH_CASE(5)
        FLASH_CASE(6)
        FLASH_CASE(7)
        FLASH_CASE(8)
        FLASH_CASE(10)
        FLASH_CASE(16)
#undef FLASH_CASE
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return launch_status();
}

// ---------------------------------------------------------------- tensor-decode

// Each warp takes TD_STEP keys at a time: two n-tiles of 8 keys for mma.m16n8k8.
constexpr int TD_STEP = 16;
// The fewest keys one tensor-decode split takes: a step for every warp.
constexpr int TD_KEYS = FLASH_WARPS * TD_STEP;

// D = A (16x8, f16, row) x B (8x8, f16, col) + C (f32). Rows 8-15 of A are
// always zero here (at most 8 query heads), so their outputs are dropped.
__device__ inline void mma_16x8x8(float& d0, float& d1, unsigned int a, unsigned int b, float c0,
                                  float c1) {
    [[maybe_unused]] float d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%7,%8,%9,%10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a), "r"(0u), "r"(b), "f"(c0), "f"(c1), "f"(0.0f), "f"(0.0f));
}

__device__ inline unsigned int pack_half2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned int*>(&h);
}

// x as two halves, hi + lo, so a product with an f16 value keeps about 22
// bits of x instead of 11.
__device__ inline void split_half2(float x0, float x1, unsigned int& hi, unsigned int& lo) {
    __half2 h = __floats2half2_rn(x0, x1);
    float2 back = __half22float2(h);
    hi = *reinterpret_cast<unsigned int*>(&h);
    lo = pack_half2(x0 - back.x, x1 - back.y);
}

// Eight halves for the tensor cores, from a multiple of 8 values: of an
// int8 cache the codes, which the caller multiplies by unit_of.
// raw16 loads them as they are stored, so that nothing waits for the load
// until to_halves needs it.
__device__ inline uint4 raw16(const __half* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ inline uint4 to_halves(const uint4& raw) { return raw; }
__device__ inline uint2 raw16(const Int8Cache& p) {
    return *reinterpret_cast<const uint2*>(p.codes + p.at);
}
__device__ inline uint4 to_halves(const uint2& c) {
    // A code c plus 128 in a half's low bits, under the exponent of 1024, is
    // 1152 + c.
    const __half2 base = __float2half2_rn(1152.0f);
    auto pair = [&](unsigned int two) {
        const unsigned int bits = 0x64006400u | (two & 0xffu) | ((two & 0xff00u) << 8);
        const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&bits), base);
        return *reinterpret_cast<const unsigned int*>(&h);
    };
    const unsigned int lo = c.x ^ 0x80808080u, hi = c.y ^ 0x80808080u;
    return make_uint4(pair(lo), pair(lo >> 16), pair(hi), pair(hi >> 16));
}

// Eight 4-bit codes and their group's multiplier.
struct RawInt4 {
    unsigned int codes;
    int mult;
};
__device__ inline RawInt4 raw16(const Int4Cache& p) {
    return {*reinterpret_cast<const unsigned int*>(p.codes + (p.at >> 1)), p.mult()};
}
__device__ inline uint4 to_halves(const RawInt4& raw) {
    // The same with codes plus 8, then times their group's multiplier: whole
    // numbers up to 8 * 127, which a half holds exactly.
    const unsigned int c = raw.codes;
    const __half2 base = __float2half2_rn(1032.0f);
    const __half2 mult = __float2half2_rn(static_cast<float>(raw.mult));
    auto pair = [&](unsigned int two) {
        const unsigned int bits = 0x64006400u | (two & 0xfu) | ((two & 0xf0u) << 12);
        const __half2 h = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&bits), base), mult);
        return *reinterpret_cast<const unsigned int*>(&h);
    };
    return make_uint4(pair(c), pair(c >> 8), pair(c >> 16), pair(c >> 24));
}

template <typename P>
__device__ inline uint4 ld16(const P& p) {
    return to_halves(raw16(p));
}

// The tensor cores take a weight times its value's unit as halves, which lose
// bits below 2^-14, and a unit is as small as the largest value / 1016. So
// units are lifted by this much, the largest code, and the outputs lowered.
template <typename V>
constexpr float UNIT_LIFT = std::is_same<V, Int4Cache>::value ? 1024.0f : std::is_same<V, Int8Cache>::value ? 128.0f : 1.0f;

__device__ inline unsigned int word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// How many splits row b uses: enough for TD_KEYS keys each, at most the grid's.
__device__ inline int tensor_used(int seq_len, int grid_splits) {
    int want = (seq_len + TD_KEYS - 1) / TD_KEYS;
    want = want < 1 ? 1 : want;
    return want < grid_splits ? want : grid_splits;
}

// Flash-decode's grid, split and merge, with the arithmetic on tensor cores.
// In mma terms the query heads of the group are the M rows (8 at most, padded
// to 16), 8 keys are the N columns and the head is the K reduction:
//   scores (heads x keys) = Q (heads x head) . K^T,   O += P (heads x keys) . V.
// Lane l (group g = l / 4, thread t = l % 4) loads 16 bytes of key g's row
// at head values 32 * blk + 8 * t, which hold its B fragments for the 4 mma
// chunks of that block; the query is laid out the same way, so the
// reduction runs over the same permutation of the head. A score lands on
// the lane that holds the matching weight's A fragment (the flash-attention 2
// layout), so the softmax needs only shuffles within groups of 4 lanes. Value
// fragments pair keys 2t and 2t + 1: lane l loads 16 bytes of each at head
// values 64 * vblk + 8 * g, so output chunk (vblk, j) column n is head value
// 64 * vblk + 8 * n + j. Query and weights go in as hi + lo halves, so the
// result is as close to f32 as flash-decode's. Score rules (Gemma): positions
// before the row's window are left out of the split, scores are capped
// before the softmax, and queries are scaled by the rules' scale.
// Codes of an int8 cache go in as they are: their scales multiply the scores
// and the weights, once a key.
template <typename K, typename V, int HD, int NT>
__global__ void __launch_bounds__(FLASH_WARPS * WARP)
    tensor_decode_kernel(const float* q, K k_cache, V v_cache,
                         const unsigned int* page_table, const unsigned int* seq_lens,
                         float* scratch, float* out, unsigned int* tickets, int n_heads,
                         int n_kv_heads, int page_size, int max_pages, int max_splits,
                         ScoreRules r) {
    constexpr int KB = HD / 32;  // 16-byte key loads per lane per n-tile
    constexpr int VB = HD / 64;  // 16-byte value loads per lane per key
    constexpr int STEP = NT * 8;  // keys a warp takes at a time (TD_STEP)
    extern __shared__ float shared[];
    int kvh = blockIdx.x;
    int b = blockIdx.y;
    int split = blockIdx.z;
    int lane = threadIdx.x % WARP;
    int warp = threadIdx.x / WARP;
    int gid = lane >> 2;
    int tig = lane & 3;
    int seq_len = static_cast<int>(seq_lens[b]);
    // The row's positions [first, seq_len), split evenly.
    int first = r.first(seq_lens, b);
    int len = seq_len - first;
    int used = tensor_used(len, static_cast<int>(gridDim.z));
    if (split >= used) return;
    int per = (len + used - 1) / used;
    int start = first + split * per;
    int end = start + per < seq_len ? start + per : seq_len;
    int group = n_heads / n_kv_heads;
    int kv_dim = n_kv_heads * HD;
    const unsigned int* pages = page_table + static_cast<size_t>(b) * max_pages;
    float scale = r.scale;

    // A fragments of the (scaled) query: row gid, head values 32 * blk + 8 * tig + 2j, +1.
    // Heads of 256 keep them in shared memory (the same in every warp: each
    // lane reads its own words) to leave registers for the output.
    constexpr bool QS = HD >= 256;
    unsigned int qhi[QS ? 1 : KB * 4];
    unsigned int qlo[QS ? 1 : KB * 4];
    __shared__ unsigned int qsh[QS ? 2 * KB * 4 * WARP : 1];  // [hi, lo][fragment][lane]
#pragma unroll
    for (int blk = 0; blk < KB; ++blk) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x0 = 0.0f;
            float x1 = 0.0f;
            if (gid < group) {
                const float* qr = q + (static_cast<size_t>(b) * n_heads + kvh * group + gid) * HD +
                                  blk * 32 + tig * 8 + 2 * j;
                x0 = qr[0] * scale;
                x1 = qr[1] * scale;
            }
            if constexpr (QS) {
                if (warp == 0) {
                    split_half2(x0, x1, qsh[(blk * 4 + j) * WARP + lane],
                                qsh[(KB * 4 + blk * 4 + j) * WARP + lane]);
                }
            } else {
                split_half2(x0, x1, qhi[blk * 4 + j], qlo[blk * 4 + j]);
            }
        }
    }
    if constexpr (QS) __syncthreads();

    float o[HD / 8][2];
#pragma unroll
    for (int c = 0; c < HD / 8; ++c) o[c][0] = o[c][1] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

    for (int t0 = start + warp * STEP; t0 < end; t0 += FLASH_WARPS * STEP) {
        // Loads first, all of them, so they are in flight together; with heads
        // of 256 the values only once the keys' registers are free.
        uint4 kr[NT][KB];
        uint4 vr[NT][2][VB];
        float v_unit[NT][2];
        auto load_values = [&]() {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int vkey = t0 + nt * 8 + tig * 2 + i;
                    // Past the last key: the last one's row, for nothing.
                    const V vp = v_cache + (slot_of(pages, min(vkey, end - 1), page_size) * kv_dim +
                                             kvh * HD + gid * 8);
#pragma unroll
                    for (int vb = 0; vb < VB; ++vb) vr[nt][i][vb] = vkey < end ? ld16(vp + vb * 64) : zero;
                    v_unit[nt][i] = unit_of(vp) * UNIT_LIFT<V>;
                }
            }
        };
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int key = t0 + nt * 8 + gid;
            const K kp = k_cache + (slot_of(pages, min(key, end - 1), page_size) * kv_dim + kvh * HD + tig * 8);
#pragma unroll
            for (int blk = 0; blk < KB; ++blk) kr[nt][blk] = key < end ? ld16(kp + blk * 32) : zero;
        }
        if constexpr (HD < 256) load_values();
        // Scores: s[nt][i] is query gid against key t0 + 8 nt + 2 tig + i.
        float s[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float c0 = 0.0f;
            float c1 = 0.0f;
#pragma unroll
            for (int blk = 0; blk < KB; ++blk) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int kb = word(kr[nt][blk], j);
                    unsigned int a_hi, a_lo;
                    if constexpr (QS) {
                        a_hi = qsh[(blk * 4 + j) * WARP + lane];
                        a_lo = qsh[(KB * 4 + blk * 4 + j) * WARP + lane];
                    } else {
                        a_hi = qhi[blk * 4 + j];
                        a_lo = qlo[blk * 4 + j];
                    }
                    mma_16x8x8(c0, c1, a_hi, kb, c0, c1);
                    mma_16x8x8(c0, c1, a_lo, kb, c0, c1);
                }
            }
            int key = t0 + nt * 8 + tig * 2;
            if constexpr (std::is_same<K, Int8Cache>::value) {
                auto unit = [&](int t) {
                    return unit_of(k_cache + (slot_of(pages, min(t, end - 1), page_size) * kv_dim + kvh * HD));
                };
                c0 *= unit(key);
                c1 *= unit(key + 1);
            }
            s[nt][0] = key < end ? r.cap(c0) : -INFINITY;
            s[nt][1] = key + 1 < end ? r.cap(c1) : -INFINITY;
        }
        if constexpr (HD >= 256) load_values();
        // Online softmax over these keys: the 4 lanes of a group hold them.
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float m_new = fmaxf(m, mx);  // finite: key t0 is always inside
        float keep = expf(m - m_new);  // 0 on the first step
        float p[NT][2];
        float sum = 0.0f;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            p[nt][0] = expf(s[nt][0] - m_new);
            p[nt][1] = expf(s[nt][1] - m_new);
            sum += p[nt][0] + p[nt][1];
        }
        l = l * keep + sum;
        m = m_new;
#pragma unroll
        for (int c = 0; c < HD / 8; ++c) {
            o[c][0] *= keep;
            o[c][1] *= keep;
        }
        // Values: A is the weights (the score layout), B pairs keys 2 tig, 2 tig + 1.
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            unsigned int phi;
            unsigned int plo;
            split_half2(p[nt][0] * v_unit[nt][0], p[nt][1] * v_unit[nt][1], phi, plo);
#pragma unroll
            for (int vb = 0; vb < VB; ++vb) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    unsigned int w0 = word(vr[nt][0][vb], j >> 1);
                    unsigned int w1 = word(vr[nt][1][vb], j >> 1);
                    unsigned int vbf = __byte_perm(w0, w1, (j & 1) ? 0x7632 : 0x5410);
                    int c = vb * 8 + j;
                    mma_16x8x8(o[c][0], o[c][1], phi, vbf, o[c][0], o[c][1]);
                    mma_16x8x8(o[c][0], o[c][1], plo, vbf, o[c][0], o[c][1]);
                }
            }
        }
    }
    // The group's total over its 4 lanes; then each lane's outputs by head value.
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    float* sm_acc = shared;                                    // [warp][g][HD]
    float* sm_m = shared + FLASH_WARPS * group * HD;           // [warp][g]
    float* sm_l = sm_m + FLASH_WARPS * group;                  // [warp][g]
    if (gid < group) {
        float* row = sm_acc + (warp * group + gid) * HD;
#pragma unroll
        for (int vb = 0; vb < VB; ++vb) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                row[vb * 64 + (tig * 2) * 8 + j] = o[vb * 8 + j][0] * (1.0f / UNIT_LIFT<V>);
                row[vb * 64 + (tig * 2 + 1) * 8 + j] = o[vb * 8 + j][1] * (1.0f / UNIT_LIFT<V>);
            }
        }
        if (tig == 0) {
            sm_m[warp * group + gid] = m;
            sm_l[warp * group + gid] = l;
        }
    }
    flash_merge(shared, HD, group, kvh, b, split, used, n_heads, n_kv_heads, max_splits, scratch,
                out, tickets);
}

// Splits so that the grid has about four blocks per SM, at most max_splits.
template <typename K, typename V>
static int tensor_decode(const float* q, K k_cache, V v_cache,
                         const unsigned int* page_table, const unsigned int* seq_lens,
                         float* scratch, float* out, int n_heads, int n_kv_heads, int head_dim,
                         int page_size, int max_pages, int batch, int max_splits, ScoreRules r) {
    if constexpr (std::is_same<K, const float*>::value) {
        return static_cast<int>(cudaErrorInvalidValue);  // f16 and int8 caches only
    } else {
        if (n_heads / n_kv_heads > FLASH_MAX_GROUP)
            return static_cast<int>(cudaErrorInvalidValue);
        if (static_cast<size_t>(batch) * n_kv_heads > FLASH_TICKETS)
            return static_cast<int>(cudaErrorInvalidValue);
        int blocks = n_kv_heads * batch;
        int splits = (4 * g_sms + blocks - 1) / blocks;
        splits = splits < 1 ? 1 : (splits > max_splits ? max_splits : splits);
        dim3 grid(n_kv_heads, batch, splits);
        int group = n_heads / n_kv_heads;
        size_t shared = static_cast<size_t>(FLASH_WARPS) * group * (head_dim + 2) * sizeof(float);
        switch (head_dim) {
            case 64:
                tensor_decode_kernel<K, V, 64, 2><<<grid, FLASH_WARPS * WARP, shared, g_stream>>>(
                    q, k_cache, v_cache, page_table, seq_lens, scratch, out, g_flash_tickets,
                    n_heads, n_kv_heads, page_size, max_pages, max_splits, r);
                break;
            case 128:
                tensor_decode_kernel<K, V, 128, 2><<<grid, FLASH_WARPS * WARP, shared, g_stream>>>(
                    q, k_cache, v_cache, page_table, seq_lens, scratch, out, g_flash_tickets,
                    n_heads, n_kv_heads, page_size, max_pages, max_splits, r);
                break;
            case 256:
                tensor_decode_kernel<K, V, 256, 2><<<grid, FLASH_WARPS * WARP, shared, g_stream>>>(
                    q, k_cache, v_cache, page_table, seq_lens, scratch, out, g_flash_tickets,
                    n_heads, n_kv_heads, page_size, max_pages, max_splits, r);
                break;
            default:
                return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_status();
    }
}

// ---------------------------------------------------------------- tensor-prefill

// 16 rows each: must match attunellm_core::backend::TENSOR_PREFILL_ROWS.
constexpr int TP_WARPS = 4;   // warps for a tile's rows
constexpr int TP_KEYS = 64;   // keys per shared-memory tile, for the parts of a head
template <int HD>
constexpr int TP_PARTS = HD > 256 ? 4 : HD > 128 ? 2 : 1;  // warps that share 16 rows
template <int HD>
constexpr int TP_ROW_WARPS = HD > 256 ? 2 : TP_WARPS;  // times 16 rows in a block
template <int HD>
constexpr int TP_THREADS = TP_ROW_WARPS<HD> * TP_PARTS<HD> * WARP;

// D (16x8, f32) += A (16x8, f16, row) x B (8x8, f16, col), with all 16 rows
// of A: rows 0-7 in a0, rows 8-15 in a1.
__device__ inline void mma_16x8x8_rows(float (&d)[4], unsigned int a0, unsigned int a1,
                                       unsigned int b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b));
}

// The same with 16 inner values, two of the products above added up: 0-7 in
// a0, a1 and b0, 8-15 in a2, a3 and b1. Turing has the half only.
__device__ inline void mma_16x16x8_rows(float (&d)[4], unsigned int a0, unsigned int a1,
                                        unsigned int a2, unsigned int a3, unsigned int b0,
                                        unsigned int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_16x8x8_rows(d, a0, a1, b0);
    mma_16x8x8_rows(d, a2, a3, b1);
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// Four 8x8 tiles of halves from shared memory: lanes 8i to 8i + 7 give the
// addresses of tile i's rows (16 bytes each), and lane l gets tile i's
// (row l / 4, columns 2 (l % 4), +1) in r[i]; transposed, its (rows
// 2 (l % 4), +1, column l / 4). Either is an mma B fragment.
__device__ inline void ldmatrix_x4(unsigned int (&r)[4], const __half* row) {
    unsigned int at = static_cast<unsigned int>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(at)
                 : "memory");
}

// Two 8x8 tiles, as ldmatrix_x4's first two (lanes 0 to 15 give the rows):
// the last 16 values of a head whose size is not a multiple of 32.
__device__ inline void ldmatrix_x2(unsigned int (&r)[4], const __half* row) {
    unsigned int at = static_cast<unsigned int>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(at)
                 : "memory");
}

__device__ inline void ldmatrix_x2_trans(unsigned int (&r)[4], const __half* row) {
    unsigned int at = static_cast<unsigned int>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(at)
                 : "memory");
}

__device__ inline void ldmatrix_x4_trans(unsigned int (&r)[4], const __half* row) {
    unsigned int at = static_cast<unsigned int>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(at)
                 : "memory");
}

// Flash-attention 2 for a tile of up to 64 consecutive rows of one chunk
// (they share its page table), one query head per block. Warp w owns rows
// 16 w to 16 w + 15. In mma terms they are the M rows; for the scores 8 keys
// are the N columns and the head is the K reduction, for the output 8 head
// values are the N columns and the keys are the K reduction:
//   scores (rows x keys) = Q (rows x head) . K^T,   O += P (rows x keys) . V.
// Keys and values come into shared memory TP_KEYS at a time, each row padded
// to HD + 8 halves so ldmatrix reads 8 rows without bank conflicts: plain for
// the keys (B is K^T, column-major), transposed for the values.
// Four 8-value steps of the head go in one ldmatrix; a head of 80 or 96
// (not a multiple of 32) takes its last 16 values with a two-tile load. Lane l (group
// g = l / 4, thread t = l % 4) holds the scores of rows g and g + 8 for keys
// 2t and 2t + 1 of every 8, which is also the A layout of the weights for the
// output, so the softmax needs only shuffles within groups of 4 lanes. With an
// f16 cache query and weights go in as hi + lo halves, so the result is as
// close to f32 as the tiled kernel's. Rows attend to keys 0..seq_lens[row]: a chunk of a
// prompt (each row one more) or an encoder window (every row all of it).
//
// A head of 256 is more than a warp's registers hold: TP_PARTS warps share 16
// rows, each with its part of the head's values. They add their scores up in
// shared memory, work out the same weights, and give their part of the output.
// With a head of 512 (Gemma 4's full-attention layers) or 320 four warps share 16
// rows, and as 64 rows would need more registers than a GPU has for a block,
// two blocks halve a tile.
template <typename K, typename V, int HD>
__global__ void __launch_bounds__(TP_THREADS<HD>)
    tensor_prefill_kernel(const float* q, K k_cache, V v_cache,
                          const unsigned int* page_table, const unsigned int* seq_lens,
                          const unsigned int* tiles, float* out, int n_heads, int n_kv_heads,
                          int page_size, int max_pages, int rows, int window, float scale) {
    constexpr int PARTS = TP_PARTS<HD>;
    constexpr int WARPS = TP_ROW_WARPS<HD>;
    constexpr int ROWS = WARPS * 16;     // a block's rows of the tile
    constexpr int HP = HD / PARTS;       // values of a warp's part of the head
    constexpr int KS = HP / 8;           // 8-value steps of it
    constexpr int STRIDE = HD + 8;       // halves per shared row
    constexpr int KEYS = TP_KEYS / PARTS;  // keys per shared-memory tile
    constexpr int NT = KEYS / 8;         // 8-key columns of a key tile
    static_assert(HP % 16 == 0, "ldmatrix takes the head 16 values at a time");
    __shared__ __align__(16) __half ks[KEYS * STRIDE];
    __shared__ __align__(16) __half vs[KEYS * STRIDE];
    // An int8 cache's scales: the tile holds its codes.
    constexpr bool UNITS = std::is_same<K, Int8Cache>::value;
    // Query and weights go in as hi + lo halves. Beside values rounded to 8
    // bits the 11 of the weights' hi alone will do, at half the products: an
    // output is off by 2^-11 of itself at most. A query's rounding grows with
    // the scores (2.6e-3 of an output in 0.1.0), so it keeps both.
    constexpr bool FINE = !UNITS;
    // A block of 256 threads has an SM to itself: while it waits for a tile
    // of keys nothing runs. So it loads the next tile while it computes one.
    constexpr bool AHEAD = PARTS > 1;
    constexpr int ALL = KEYS * (HD / 8);  // a tile's chunks of 8 values
    constexpr bool WHOLE = ALL % TP_THREADS<HD> == 0;  // every thread has as many
    constexpr int CHUNKS = (ALL + TP_THREADS<HD> - 1) / TP_THREADS<HD>;  // a thread's, at most
    __shared__ float k_unit[UNITS ? KEYS : 1];
    __shared__ float v_unit[UNITS ? KEYS : 1];
    __shared__ int lens_of[WARPS];
    constexpr int KEPT = PARTS > 2 ? PARTS : 1;  // parts whose scores stand side by side
    __shared__ float4 score_of[PARTS > 1 ? WARPS : 1][KEPT][PARTS > 1 ? NT : 1][PARTS > 1 ? WARP : 1];
    int h = blockIdx.x;
    const int tile = blockIdx.y / (TP_WARPS / WARPS);
    const int skip = blockIdx.y % (TP_WARPS / WARPS) * ROWS;
    int first = static_cast<int>(tiles[2 * tile]) + skip;
    int count = static_cast<int>(tiles[2 * tile + 1]) - skip;
    if (first >= rows) return;
    count = min(min(count, rows - first), ROWS);  // never past the rows or the warps
    if (count <= 0) return;
    int kvh = h / (n_heads / n_kv_heads);
    int kv_dim = n_kv_heads * HD;
    int q_dim = n_heads * HD;
    int lane = threadIdx.x % WARP;
    int warp = threadIdx.x / WARP / PARTS;          // its 16 rows
    int head_part = threadIdx.x / WARP % PARTS;  // its values of the head
    int gid = lane >> 2;
    int tig = lane & 3;
    const unsigned int* pages = page_table + static_cast<size_t>(first) * max_pages;

    // This lane's two rows of the tile, and the keys each attends to.
    int r0 = warp * 16 + gid;
    int r1 = r0 + 8;
    int len0 = r0 < count ? static_cast<int>(seq_lens[first + r0]) : 0;
    int len1 = r1 < count ? static_cast<int>(seq_lens[first + r1]) : 0;
    int low0 = r0 < count ? row_start(seq_lens, first + r0, rows, window) : 0;
    int low1 = r1 < count ? row_start(seq_lens, first + r1, rows, window) : 0;
    // The keys this warp needs, then the keys any warp of the block needs.
    int warp_len = max(len0, len1);
#pragma unroll
    for (int off = 1; off < WARP; off <<= 1)
        warp_len = max(warp_len, __shfl_xor_sync(0xffffffffu, warp_len, off));
    if (lane == 0) lens_of[warp] = warp_len;
    __syncthreads();
    int max_len = 0;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) max_len = max(max_len, lens_of[w]);

    // A fragments of the scaled query: rows r0 (a0) and r1 (a1), head values
    // 8 s + 2 t and + 1.
    unsigned int qhi[KS][2];
    unsigned int qlo[KS][2];
    const float* q0 = q + static_cast<size_t>(first + min(r0, count - 1)) * q_dim + h * HD + head_part * HP + 2 * tig;
    const float* q1 = q + static_cast<size_t>(first + min(r1, count - 1)) * q_dim + h * HD + head_part * HP + 2 * tig;
#pragma unroll
    for (int s = 0; s < KS; ++s) {
        float2 a = r0 < count ? *reinterpret_cast<const float2*>(q0 + 8 * s) : make_float2(0.0f, 0.0f);
        float2 b = r1 < count ? *reinterpret_cast<const float2*>(q1 + 8 * s) : make_float2(0.0f, 0.0f);
        split_half2(a.x * scale, a.y * scale, qhi[s][0], qlo[s][0]);
        split_half2(b.x * scale, b.y * scale, qhi[s][1], qlo[s][1]);
    }

    // Output n-tile s: rows r0 ([0], [1]) and r1 ([2], [3]), head values 8 s + 2 t, +1.
    float o[KS][4];
#pragma unroll
    for (int s = 0; s < KS; ++s) o[s][0] = o[s][1] = o[s][2] = o[s][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;  // this lane's part of each row's total
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

    // Chunk c of the tile at t0: head values 8 (c % (HD / 8)) .. of key c / (HD / 8).
    using RawK = decltype(raw16(k_cache));
    using RawV = decltype(raw16(v_cache));
    struct Loaded {
        RawK k;
        RawV v;
        // Past the last key the units are 0 too: what another kernel left
        // there may be no number, and 0 times that is none either.
        float k_scale, v_scale;
        bool there;
    };
    auto load = [&](int t0, int c) {
        const int t = t0 + c / (HD / 8), part = c % (HD / 8);
        Loaded x{};
        x.there = t < max_len;
        if (x.there) {
            const size_t at = slot_of(pages, t, page_size) * kv_dim + kvh * HD + part * 8;
            x.k = raw16(k_cache + at);
            x.v = raw16(v_cache + at);
            if (UNITS && part == 0) {
                x.k_scale = unit_of(k_cache + at);
                x.v_scale = unit_of(v_cache + at);
            }
        }
        return x;
    };
    auto share = [&](const Loaded& x, int c) {
        const int key = c / (HD / 8), part = c % (HD / 8);
        if (UNITS && part == 0) {
            k_unit[key] = x.k_scale;
            v_unit[key] = x.v_scale * UNIT_LIFT<V>;
        }
        *reinterpret_cast<uint4*>(ks + key * STRIDE + part * 8) = x.there ? to_halves(x.k) : zero;
        *reinterpret_cast<uint4*>(vs + key * STRIDE + part * 8) = x.there ? to_halves(x.v) : zero;
    };
    const int start = tile_start(seq_lens, first, count, rows, window);
    Loaded next[AHEAD ? CHUNKS : 1];
    if constexpr (AHEAD) {
#pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            const int c = threadIdx.x + i * TP_THREADS<HD>;
            if (WHOLE || c < ALL) next[i] = load(start, c);
        }
    }

    for (int t0 = start; t0 < max_len; t0 += KEYS) {
        __syncthreads();  // every warp is done with the previous tile
        if constexpr (AHEAD) {
#pragma unroll
            for (int i = 0; i < CHUNKS; ++i) {
                const int c = threadIdx.x + i * TP_THREADS<HD>;
                if (WHOLE || c < ALL) share(next[i], c);
            }
#pragma unroll
            for (int i = 0; i < CHUNKS; ++i) {
                const int c = threadIdx.x + i * TP_THREADS<HD>;
                if (WHOLE || c < ALL) next[i] = load(t0 + KEYS, c);
            }
        } else {
            for (int c = threadIdx.x; c < ALL; c += TP_THREADS<HD>)
                share(load(t0, c), c);
        }
        __syncthreads();
        if (t0 >= warp_len) {  // past every row of this warp (the same for the warp)
            if (PARTS > 1) __syncthreads();  // the barriers of the warps that go on
            if (PARTS == 2) __syncthreads();
            continue;
        }

        // Scores: sc[n] is rows r0, r1 against keys t0 + 8 n + 2 t, +1.
        float sc[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
#pragma unroll
            for (int s4 = 0; s4 < KS; s4 += 4) {
                unsigned int kb[4];  // head values 8 (s4 + j) of keys t0 + 8 n ..
                const __half* key_row = ks + (8 * n + (lane & 7)) * STRIDE + head_part * HP;
                if (s4 + 4 <= KS)
                    ldmatrix_x4(kb, key_row + 8 * (s4 + (lane >> 3)));
                else  // the head's last 16 values (KS is even)
                    ldmatrix_x2(kb, key_row + 8 * (s4 + ((lane >> 3) & 1)));
#pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    const int s = s4 + j;
                    if (s >= KS) break;
                    mma_16x16x8_rows(sc[n], qhi[s][0], qhi[s][1], qhi[s + 1][0], qhi[s + 1][1], kb[j], kb[j + 1]);
                    mma_16x16x8_rows(sc[n], qlo[s][0], qlo[s][1], qlo[s + 1][0], qlo[s + 1][1], kb[j], kb[j + 1]);
                }
            }
        }
        if constexpr (PARTS > 2) {
            // Every part's scores side by side; each warp adds them in the
            // same order, so all have the same sums.
#pragma unroll
            for (int n = 0; n < NT; ++n)
                score_of[warp][head_part][n][lane] =
                    make_float4(sc[n][0], sc[n][1], sc[n][2], sc[n][3]);
            __syncthreads();
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                float4 sum = score_of[warp][0][n][lane];
#pragma unroll
                for (int part = 1; part < PARTS; ++part) {
                    const float4 more = score_of[warp][part][n][lane];
                    sum.x += more.x;
                    sum.y += more.y;
                    sum.z += more.z;
                    sum.w += more.w;
                }
                sc[n][0] = sum.x;
                sc[n][1] = sum.y;
                sc[n][2] = sum.z;
                sc[n][3] = sum.w;
            }
        } else if constexpr (PARTS > 1) {
            static_assert(PARTS == 2, "one warp adds, the other waits");
            // The second part's scores, then the sums, in one place.
            for (int turn = 1; turn >= 0; --turn) {
                if (head_part == turn) {
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        float4& at = score_of[warp][0][n][lane];
                        if (turn == 0) {
                            const float4 other = at;
                            sc[n][0] += other.x;
                            sc[n][1] += other.y;
                            sc[n][2] += other.z;
                            sc[n][3] += other.w;
                        }
                        at = make_float4(sc[n][0], sc[n][1], sc[n][2], sc[n][3]);
                    }
                }
                __syncthreads();
            }
            if (head_part == 1) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const float4 sum = score_of[warp][0][n][lane];
                    sc[n][0] = sum.x;
                    sc[n][1] = sum.y;
                    sc[n][2] = sum.z;
                    sc[n][3] = sum.w;
                }
            }
        }
        // Each row's keys end at its length (and start at its window's
        // start); then the online softmax.
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            int key = t0 + 8 * n + 2 * tig;
            if constexpr (UNITS) {
                const float u0 = k_unit[8 * n + 2 * tig], u1 = k_unit[8 * n + 2 * tig + 1];
                sc[n][0] *= u0;
                sc[n][1] *= u1;
                sc[n][2] *= u0;
                sc[n][3] *= u1;
            }
            if (key >= len0 || key < low0) sc[n][0] = -INFINITY;
            if (key + 1 >= len0 || key + 1 < low0) sc[n][1] = -INFINITY;
            if (key >= len1 || key < low1) sc[n][2] = -INFINITY;
            if (key + 1 >= len1 || key + 1 < low1) sc[n][3] = -INFINITY;
            mx0 = fmaxf(mx0, fmaxf(sc[n][0], sc[n][1]));
            mx1 = fmaxf(mx1, fmaxf(sc[n][2], sc[n][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        float new0 = fmaxf(m0, mx0);
        float new1 = fmaxf(m1, mx1);
        // A row with no key yet keeps its zeros.
        float keep0 = new0 == -INFINITY ? 1.0f : expf(m0 - new0);
        float keep1 = new1 == -INFINITY ? 1.0f : expf(m1 - new1);
        float base0 = new0 == -INFINITY ? 0.0f : new0;
        float base1 = new1 == -INFINITY ? 0.0f : new1;
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            sc[n][0] = expf(sc[n][0] - base0);
            sc[n][1] = expf(sc[n][1] - base0);
            sc[n][2] = expf(sc[n][2] - base1);
            sc[n][3] = expf(sc[n][3] - base1);
            sum0 += sc[n][0] + sc[n][1];
            sum1 += sc[n][2] + sc[n][3];
        }
        l0 = l0 * keep0 + sum0;
        l1 = l1 * keep1 + sum1;
        m0 = new0;
        m1 = new1;
#pragma unroll
        for (int s = 0; s < KS; ++s) {
            o[s][0] *= keep0;
            o[s][1] *= keep0;
            o[s][2] *= keep1;
            o[s][3] *= keep1;
        }
        // Values: A is the weights (the score layout) of 16 keys, 8 j .. 8 j + 15.
#pragma unroll
        for (int j = 0; j < NT; j += 2) {
            unsigned int phi[2][2], plo[2][2];  // [8 keys][row]
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float(&p)[4] = sc[j + e];
                const float u0 = UNITS ? v_unit[8 * (j + e) + 2 * tig] : 1.0f;
                const float u1 = UNITS ? v_unit[8 * (j + e) + 2 * tig + 1] : 1.0f;
                if constexpr (FINE) {
                    split_half2(p[0] * u0, p[1] * u1, phi[e][0], plo[e][0]);
                    split_half2(p[2] * u0, p[3] * u1, phi[e][1], plo[e][1]);
                } else {
                    phi[e][0] = pack_half2(p[0] * u0, p[1] * u1);
                    phi[e][1] = pack_half2(p[2] * u0, p[3] * u1);
                }
            }
#pragma unroll
            for (int d4 = 0; d4 < KS; d4 += 4) {
                unsigned int vb[2][4];  // head values 8 (d4 + i) of keys t0 + 8 (j + e) ..
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const __half* value_row = vs + (8 * (j + e) + (lane & 7)) * STRIDE + head_part * HP;
                    if (d4 + 4 <= KS)
                        ldmatrix_x4_trans(vb[e], value_row + 8 * (d4 + (lane >> 3)));
                    else
                        ldmatrix_x2_trans(vb[e], value_row + 8 * (d4 + ((lane >> 3) & 1)));
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (d4 + i >= KS) break;
                    mma_16x16x8_rows(o[d4 + i], phi[0][0], phi[0][1], phi[1][0], phi[1][1], vb[0][i], vb[1][i]);
                    if constexpr (FINE)
                        mma_16x16x8_rows(o[d4 + i], plo[0][0], plo[0][1], plo[1][0], plo[1][1], vb[0][i], vb[1][i]);
                }
            }
        }
    }
    // Each row's total over its 4 lanes; then the outputs.
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (r0 < count) {
        float* row = out + static_cast<size_t>(first + r0) * q_dim + h * HD + head_part * HP + 2 * tig;
        float inv = 1.0f / (l0 * UNIT_LIFT<V>);
#pragma unroll
        for (int s = 0; s < KS; ++s)
            *reinterpret_cast<float2*>(row + 8 * s) = make_float2(o[s][0] * inv, o[s][1] * inv);
    }
    if (r1 < count) {
        float* row = out + static_cast<size_t>(first + r1) * q_dim + h * HD + head_part * HP + 2 * tig;
        float inv = 1.0f / (l1 * UNIT_LIFT<V>);
#pragma unroll
        for (int s = 0; s < KS; ++s)
            *reinterpret_cast<float2*>(row + 8 * s) = make_float2(o[s][2] * inv, o[s][3] * inv);
    }
}

// One block per (query head, tile), or two (TP_ROW_WARPS).
template <typename K, typename V>
static int tensor_prefill(const float* q, K k_cache, V v_cache,
                          const unsigned int* page_table, const unsigned int* seq_lens,
                          const unsigned int* tiles, float* out, int n_heads, int n_kv_heads,
                          int head_dim, int page_size, int max_pages, int rows, int n_tiles,
                          int window, float scale) {
    if constexpr (std::is_same<K, const float*>::value) {
        return static_cast<int>(cudaErrorInvalidValue);  // f16 and int8 caches only
    } else {
        if (n_tiles == 0) return 0;
        dim3 grid(n_heads, n_tiles);
        switch (head_dim) {
            case 64:
                tensor_prefill_kernel<K, V, 64><<<grid, TP_WARPS * WARP, 0, g_stream>>>(
                    q, k_cache, v_cache, page_table, seq_lens, tiles, out, n_heads, n_kv_heads,
                    page_size, max_pages, rows, window, scale);
                break;
            case 80:
                if constexpr (std::is_same<K, Int8Cache>::value)
                    return static_cast<int>(cudaErrorInvalidValue);  // not a power of two
                else
                    tensor_prefill_kernel<K, V, 80><<<grid, TP_WARPS * WARP, 0, g_stream>>>(
                    q, k_cache, v_cache, page_table, seq_lens, tiles, out, n_heads, n_kv_heads,
                    page_size, max_pages, rows, window, scale);
                break;
            case 96:
                if constexpr (std::is_same<K, Int8Cache>::value)
                    return static_cast<int>(cudaErrorInvalidValue);  // not a power of two
                else
                    tensor_prefill_kernel<K, V, 96><<<grid, TP_WARPS * WARP, 0, g_stream>>>(
                    q, k_cache, v_cache, page_table, seq_lens, tiles, out, n_heads, n_kv_heads,
                    page_size, max_pages, rows, window, scale);
                break;
            case 128:
                tensor_prefill_kernel<K, V, 128><<<grid, TP_WARPS * WARP, 0, g_stream>>>(
                    q, k_cache, v_cache, page_table, seq_lens, tiles, out, n_heads, n_kv_heads,
                    page_size, max_pages, rows, window, scale);
                break;
            case 256:
                tensor_prefill_kernel<K, V, 256><<<grid, TP_THREADS<256>, 0, g_stream>>>(
                    q, k_cache, v_cache, page_table, seq_lens, tiles, out, n_heads, n_kv_heads,
                    page_size, max_pages, rows, window, scale);
                break;
            case 320:
                if constexpr (std::is_same<K, Int8Cache>::value)
                    return static_cast<int>(cudaErrorInvalidValue);  // not a power of two
                else {
                    grid.y = n_tiles * (TP_WARPS / TP_ROW_WARPS<320>);
                    tensor_prefill_kernel<K, V, 320><<<grid, TP_THREADS<320>, 0, g_stream>>>(
                        q, k_cache, v_cache, page_table, seq_lens, tiles, out, n_heads, n_kv_heads,
                        page_size, max_pages, rows, window, scale);
                }
                break;
            case 512:
                grid.y = n_tiles * (TP_WARPS / TP_ROW_WARPS<512>);
                tensor_prefill_kernel<K, V, 512><<<grid, TP_THREADS<512>, 0, g_stream>>>(
                    q, k_cache, v_cache, page_table, seq_lens, tiles, out, n_heads, n_kv_heads,
                    page_size, max_pages, rows, window, scale);
                break;
            default:
                return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_status();
    }
}

// ---------------------------------------------------------------- launcher

template <typename K, typename V>
static int paged_attention(const float* q, K k_cache, V v_cache,
                           const unsigned int* page_table, const unsigned int* seq_lens,
                           const unsigned int* tiles, float* scores, float* out, int n_heads,
                           int n_kv_heads, int head_dim, int page_size, int max_pages, int batch,
                           int kernel, int splits, int n_tiles, int tile_rows, int window,
                           float softcap, float scale) {
    if (n_heads == 0 || batch == 0) return 0;
    int group = n_heads / n_kv_heads;
    bool own_scores = softcap > 0.0f || scale > 0.0f;
    ScoreRules r{window, softcap, scale > 0.0f ? scale : 1.0f / sqrtf(static_cast<float>(head_dim)), batch};
    // The tiled kernel has windows, but no caps or scales; tensor-prefill no caps.
    if ((own_scores && kernel == 3) || (softcap > 0.0f && kernel == 7))
        return static_cast<int>(cudaErrorInvalidValue);
    switch (kernel) {
        case 0: {
            dim3 grid(n_heads, batch);
            reference_kernel<<<grid, BLOCK, 0, g_stream>>>(q, k_cache, v_cache, page_table, seq_lens, scores,
                                              out, n_heads, n_kv_heads, head_dim, page_size,
                                              max_pages, r);
            break;
        }
        case 1: {
            dim3 grid(n_kv_heads, batch);
            size_t shared = static_cast<size_t>(group) * head_dim * sizeof(float);
            grouped_kernel<<<grid, BLOCK, shared, g_stream>>>(q, k_cache, v_cache, page_table, seq_lens,
                                                    scores, out, n_heads, n_kv_heads, head_dim,
                                                    page_size, max_pages, r);
            break;
        }
        case 2: {
            dim3 grid(n_kv_heads, batch, splits);
            size_t shared = static_cast<size_t>(min(group, SPLIT_GROUP)) * (head_dim + SPLIT_KEYS) * sizeof(float);
            split_kernel<<<grid, BLOCK, shared, g_stream>>>(q, k_cache, v_cache, page_table, seq_lens,
                                                  scores, n_heads, n_kv_heads, head_dim, page_size,
                                                  max_pages, splits, r);
            int status = launch_status();
            if (status != 0) return status;
            dim3 merge_grid(n_heads, batch);
            merge_kernel<<<merge_grid, head_dim < BLOCK ? head_dim : BLOCK, 0, g_stream>>>(scores, out, n_heads, head_dim,
                                                                splits);
            break;
        }
        case 3: {
            if (n_tiles == 0) return 0;
            int key_tile = head_dim <= 64 ? 32 : 16;
            size_t shared = (static_cast<size_t>(tile_rows) * group * head_dim +
                             static_cast<size_t>(key_tile) * (2 * head_dim + 1)) *
                            sizeof(float);
            dim3 grid(n_kv_heads, n_tiles);
            tiled_kernel<<<grid, BLOCK, shared, g_stream>>>(q, k_cache, v_cache, page_table, seq_lens, tiles,
                                                  out, n_heads, n_kv_heads, head_dim, page_size,
                                                  max_pages, batch, tile_rows, key_tile, window);
            break;
        }
        case 4:
        case 5:
            return flash_decode(q, k_cache, v_cache, page_table, seq_lens, scores, out, n_heads,
                                n_kv_heads, head_dim, page_size, max_pages, batch, splits,
                                kernel == 5, r);
        case 6:
            return tensor_decode(q, k_cache, v_cache, page_table, seq_lens, scores, out, n_heads,
                                 n_kv_heads, head_dim, page_size, max_pages, batch, splits, r);
        case 7:
            return tensor_prefill(q, k_cache, v_cache, page_table, seq_lens, tiles, out, n_heads,
                                  n_kv_heads, head_dim, page_size, max_pages, batch, n_tiles,
                                  window, r.scale);
        default:
            return static_cast<int>(cudaErrorInvalidValue);
    }
    return launch_status();
}

int atl_paged_attention(const float* q, const void* k_cache, const void* v_cache,
                        const unsigned int* page_table, const unsigned int* seq_lens,
                        const unsigned int* tiles, float* scores, float* out, int n_heads,
                        int n_kv_heads, int head_dim, int page_size, int max_pages, int batch,
                        int kernel, int splits, int n_tiles, int tile_rows, int kv_type,
                        size_t k_scales_at, size_t v_scales_at, int window, float softcap, float scale) {
    if (kv_type == ATL_KV_INT8) {
        return paged_attention(q, int8_cache(k_cache, k_scales_at, head_dim),
                               int8_cache(v_cache, v_scales_at, head_dim), page_table, seq_lens, tiles,
                               scores, out, n_heads, n_kv_heads, head_dim, page_size, max_pages,
                               batch, kernel, splits, n_tiles, tile_rows, window, softcap, scale);
    }
    if (kv_type == ATL_KV_INT4) {
        return paged_attention(q, int8_cache(k_cache, k_scales_at, head_dim),
                               int4_cache(v_cache, v_scales_at, head_dim), page_table, seq_lens, tiles,
                               scores, out, n_heads, n_kv_heads, head_dim, page_size, max_pages,
                               batch, kernel, splits, n_tiles, tile_rows, window, softcap, scale);
    }
    if (kv_type == ATL_KV_HALF) {
        return paged_attention(q, static_cast<const __half*>(k_cache),
                               static_cast<const __half*>(v_cache), page_table, seq_lens, tiles,
                               scores, out, n_heads, n_kv_heads, head_dim, page_size, max_pages,
                               batch, kernel, splits, n_tiles, tile_rows, window, softcap, scale);
    }
    return paged_attention(q, static_cast<const float*>(k_cache), static_cast<const float*>(v_cache),
                           page_table, seq_lens, tiles, scores, out, n_heads, n_kv_heads, head_dim,
                           page_size, max_pages, batch, kernel, splits, n_tiles, tile_rows, window,
                           softcap, scale);
}
