// The C ABI between AttuneLLM's Rust code and its CUDA kernels.
//
// Rust calls these functions; the kernels never call back into Rust. Every
// function returns 0 on success, a CUDA error code, or ATL_CUBLAS_ERROR plus
// a cuBLAS status; atl_error_string turns a code into text. Pointers are
// device memory unless named `host`. Sizes are counts of values. Kernels run
// on the default stream: launches return at once, and the next copy back to
// the host waits for them.
//
// Every operation works on the first `rows` rows of its buffers, one row per
// sequence in the batch. Index buffers (`unsigned int`) hold token ids,
// positions, cache slots, page tables and sequence lengths; Rust checks every
// index value against its buffer before writing it to the device.

#ifndef ATTUNELLM_H
#define ATTUNELLM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// cuBLAS statuses are returned as ATL_CUBLAS_ERROR + status, clear of every
// CUDA error code.
#define ATL_CUBLAS_ERROR 100000

// Device and errors.
const char* atl_error_string(int status);
int atl_device_name(char* host_buf, size_t len);
int atl_kernels_fit(void);  // 0 if the kernels were built for this GPU
int atl_init(void);  // creates the cuBLAS handle; call once, before any matmul

// Memory.
int atl_alloc_bytes(void** out, size_t bytes);  // zeroed
int atl_upload_bytes(void* dst, const void* host_src, size_t bytes);
int atl_alloc(float** out, size_t n);  // n zeroed floats
int atl_free(float* p);
// For tests: from now on (or no longer) a buffer has GUARD bytes of ones
// before and after it, NaNs to a kernel that reads them, and freeing it gives
// ATL_OVERRUN if a kernel wrote there.
int atl_guard(int on);
enum { ATL_OVERRUN = 9001 };
int atl_upload(float* dst, const float* host_src, size_t n);
int atl_download(float* host_dst, const float* src, size_t n);
int atl_copy(float* dst, const float* src, size_t n);
// Either side may be pinned host memory.
int atl_copy_bytes(void* dst, const void* src, size_t bytes);
int atl_alloc_indices(unsigned int** out, size_t n);  // n zeroed indices
int atl_free_indices(unsigned int* p);
int atl_upload_indices(unsigned int* dst, const unsigned int* host_src, size_t n);
int atl_download_indices(unsigned int* host_dst, const unsigned int* src, size_t n);
int atl_synchronize(void);
// Sets aside the matmul's working memory for steps of up to `inputs` input
// values, and an int8 or int4 KV cache's for `cached` of its values.
int atl_reserve_scratch(size_t inputs, size_t cached);

// CUDA graphs on the engine's stream: record, then replay with one launch.
int atl_graph_begin(void);
int atl_graph_end(void** out);
int atl_graph_launch(void* exec);
int atl_graph_free(void* exec);

// Operations: the same arithmetic as attunellm-cpu's batched kernels.
int atl_gather_rows(const float* table, int row_len, const unsigned int* ids, int rows,
                    float* out);
// The same from an f16 table.
int atl_gather_rows_h(const void* table, int row_len, const unsigned int* ids, int rows,
                      float* out);
// x[i] *= y[i]; x[i] *= factor.
int atl_mul(float* x, const float* y, int n);
int atl_scale(float* x, int n, float factor);
// Gemma 3n: AltUp's row mixing of up to 4 sources, magnitude matching, activation sparsity.
int atl_mix_rows(const float* const* srcs, int count, const float* coefs, int stride, int at,
                 float add, const float* base, int rows, int width, float* out);
int atl_match_magnitude(float* x, const float* target, int rows, int width, float floor);
int atl_gaussian_topk(float* x, int rows, int cols, int stride, float multiplier);
int atl_rms_norm(const float* x, const float* weight, float eps, float* out, int n, int rows);
int atl_matmul(const float* w, const float* x, float* out, int rows, int cols, int outs);
// The same with half-precision weights (`w` holds outs × cols halves). Here
// and below `x_half` and `out_half` say that `x` and `out` are halves, not
// floats: `x` in steps of more than 4 rows, `out` where cuBLAS multiplies
// (here more than 4 rows; atl_matmul_p from 1,024 rows of up to 131,072, or
// from 128 by f16 weights).
int atl_matmul_w16(const void* w, const void* x, int x_half, void* out, int out_half, int rows, int cols, int outs);
// The same with quantized weights (QuantMatrix in attunellm-core): `code` 0 is
// int8, 1 uint4 (two a byte), 2 uint8, 3 fp8 e4m3, 4 fp4 e2m1 (two a byte); value (o, c) is
// (code - zero) * scale with one scale (f16, or f32 for fp8 and fp4) and zero (a byte,
// for uint4 and uint8; `zeros` null otherwise) per block of block_rows rows ×
// `group` columns, numbered along the flat array when block_rows is 1. Codes
// 100 + a ggml type (Q4_0 102 ... Q6_K 114) are GGUF's blocks as the file
// stores them, row after row (scales, zeros, group, block_rows unused). A
// code this build does not read gives cudaErrorNotSupported.
int atl_matmul_q(int code, const void* codes, const void* scales, const void* zeros, int group,
                 int block_rows, const void* x, int x_half, float* out, int rows, int cols, int outs);
// The same with weights packed for the tensor cores (src/packed.rs): `code`
// is a PackedCode, `group` the inputs a scale covers, `bias` null for int8
// and fp8. Activations are rounded to f16. f16 weights have no scales, and
// up to 4 rows by them keep f32 activations. Row r goes to out + r * stride:
// a matrix may be a part of a row's outputs.
int atl_matmul_p(int code, const void* codes, const void* scales, const void* bias, int group,
                 const void* x, int x_half, void* out, int out_half, int rows, int cols, int outs,
                 int stride);
// Row ids[r] of such weights, but f16 ones, as `cols` floats at out + r * cols.
int atl_gather_rows_p(int code, const void* codes, const void* scales, const void* bias, int group, int cols,
                      int outs, const unsigned int* ids, int rows, float* out);
// A quantized matrix (as atl_matmul_q reads it) as outs × cols halves.
int atl_dequantize(int code, const void* codes, const void* scales, const void* zeros, int group, int block_rows,
                   int cols, int outs, void* out);
// Mixture-of-experts layers (attunellm-core's moe.rs). `table` holds the
// address of each expert's matrix; `tiles` n_tiles × (expert, first pair,
// pairs), a pair being a row of `x` and of `out`.
int atl_route_experts(const float* scores, int rows, int experts, int top_k, int normalize,
                      const float* scale, float* weights, unsigned int* pair_of,
                      unsigned int* row_of, unsigned int* tiles, int max_tiles);
// A mixture's experts when only some fit on the device: `host` has all of
// them (pinned, `stride` bytes each), `slots` n_slots on the device. The rest
// is device memory the kernels keep: each expert's address for this step
// (`table`), its slot or -1, its heat (moe.cu), each slot's expert or -1, and
// what to copy.
typedef struct {
    const char* host;
    char* slots;
    size_t stride;
    void** table;
    int* slot_of;
    unsigned int* heat;
    int* expert_in;
    unsigned int* jobs;
    int count;
    int n_slots;
} atl_expert_cache;
// Brings the experts of a step's tiles to the device.
int atl_fetch_experts(const atl_expert_cache* c, const unsigned int* tiles, int n_tiles, int pairs);
// Room for `bytes` of experts beyond the slots, shared by every layer.
int atl_expert_overflow(size_t bytes);
// Host memory the device reads (pinned).
int atl_alloc_host(void** out, size_t bytes);
int atl_free_host(void* p);
// Experts of floats, or halves when `half` is 1.
int atl_matmul_experts(int half, const void* table, int experts, const unsigned int* tiles,
                       int n_tiles, int pairs, const float* x, float* out, int cols, int outs);
// Experts packed as for atl_matmul_p, their parts at the same offsets.
int atl_matmul_p_experts(int code, const void* table, int experts, size_t scales_at, size_t bias_at,
                         int group, const unsigned int* tiles, int n_tiles, int pairs,
                         const float* x, float* out, int cols, int outs);
// `shared` and `gate` null when no expert is shared.
int atl_combine_experts(const float* y, int width, int rows, int top_k, const float* weights,
                        const unsigned int* pair_of, const float* shared, const float* gate,
                        float* out);
// x += y, then out = RMSNorm(x), for `rows` rows of n; `out` halves if
// out_half, else floats.
int atl_add_rms_norm(float* x, const float* y, const float* weight, float eps, void* out, int out_half,
                     int n, int rows);
int atl_rope(float* x, int n_heads, int head_dim, const unsigned int* positions, int rows,
             float theta);
// Value i of each head of row r turned with value i + head_dim / 2 by
// angles[r * head_dim / 2 + i].
int atl_rope_by(float* x, int n_heads, int head_dim, int rows, const float* angles);
// Latent attention. Each of a row's `heads` heads by its own matrix, w being
// [heads][ins][outs]: a head of x is `skip` values and then the `ins` it
// multiplies, a head of out the first `kept` of them and then `outs` sums;
// rows of out are `row` values apart.
int atl_matmul_heads(const float* w, const float* x, float* out, int rows, int heads, int skip,
                     int kept, int ins, int outs, int row);
// Rows of `turned` values and a latent: the latent RMS-normed, both put `times`
// times side by side from value `at` of out's rows of `row` values.
int atl_norm_latents(const float* x, const float* weight, float eps, int rows, int turned,
                     int latent, float* out, int at, int times, int row);
int atl_silu_mul(const float* gate, const float* up, float* out, int n);
int atl_add_in_place(float* x, const float* y, int n);
// What a KV cache holds: floats, halves, int8 codes with a float scale for
// each head of each slot, or that for the keys and for the values 4-bit
// codes, whose heads also have a multiplier of a byte for every 16 (whole
// words of them, after the float). The scales start `k_scales_at` and
// `v_scales_at` bytes in.
enum { ATL_KV_FLOAT = 0, ATL_KV_HALF = 1, ATL_KV_INT8 = 2, ATL_KV_INT4 = 3 };
// kv_type: floats or halves.
int atl_write_kv(const float* k, const float* v, int kv_dim, const unsigned int* slots,
                 int rows, void* k_cache, void* v_cache, int kv_type);
// Attention kernels: 0 reference, 1 grouped, 2 split-KV, 3 tiled. `tiles` holds
// n_tiles (first row, rows) pairs for the tiled kernel; `splits` and `tile_rows`
// come from the core's PagedAttention::splits and ::tile_rows. Row r sees the
// positions before seq_lens[r]: all (window 0), its last `window`, or with a
// window below 0 those from seq_lens[batch + r] on.
int atl_paged_attention(const float* q, const void* k_cache, const void* v_cache,
                        const unsigned int* page_table, const unsigned int* seq_lens,
                        const unsigned int* tiles, float* scores, float* out, int n_heads,
                        int n_kv_heads, int head_dim, int page_size, int max_pages, int batch,
                        int kernel, int splits, int n_tiles, int tile_rows, int kv_type,
                        size_t k_scales_at, size_t v_scales_at, int window, float softcap,
                        float scale);
// Soft-capping in place: x = cap * tanh(x / cap) for the first n values.
int atl_softcap(float* x, int n, float cap);
int atl_argmax_rows(const float* logits, int vocab, int rows, unsigned int* out);
// The most likely tokens of `rows` rows of logits, as attunellm_core::rank
// defines them (RankAsk, RankHead, Candidate and LogitEdit, in this order): a head and
// ATL_LISTED places a row, after `edits` edits of the logits, each at another
// place. The asks, the `masks` masks (of a bit a token, in words of 64), the
// edits and the answers are in the host's memory.
#define ATL_LISTED 512
#define ATL_NO_MASK 0xFFFFFFFFu
typedef struct {
    float sharpness;
    unsigned int mask;
} atl_rank_ask;
typedef struct {
    float max;
    unsigned int best;
    float total;
    unsigned int possible;
    unsigned int listed;
    float reach;
} atl_rank_head;
typedef struct {
    float logit;
    unsigned int token;
} atl_candidate;
typedef struct {
    unsigned int at;
    float bias;
    float repetition;
    float minus;
} atl_logit_edit;
int atl_rank_rows(float* logits, int vocab, int rows, const atl_rank_ask* host_asks, const void* host_masks, int masks,
                  const atl_logit_edit* host_edits, int edits, atl_rank_head* host_heads, atl_candidate* host_lists);
// Rows of fused q|k|v: plus `bias` (may be null), each query and key head
// RMS-normed with q_norm / k_norm (both null, or both head_dim long; then
// head_dim must be 32 to 256 in steps of 32), rotated over its first
// `rotary` values (head_dim for all; less only with the norms, and with
// rotary / 2 a multiple of head_dim / 32); queries to q, keys and values to
// cache slot slots[r]. For an int8 or int4 cache the queries are spread as its keys
// are, and head_dim is 32 to 512, a power of two.
// axes: 0 for one position a row; 1 and 2 for three, which the pairs turn by
// in turns or a section after another: `time`, `down` and `across` pairs.
int atl_rope_write_kv(const float* qkv, const float* bias, const float* q_norm,
                      const float* k_norm, float eps, int n_heads, int n_kv_heads, int head_dim,
                      const unsigned int* positions, float theta, const float* inv_freq,
                      float rope_scale, float q_beta, float q_original, float factor, int rotary,
                      int pairs, int v_norm, int axes, int time, int down, int across,
                      const unsigned int* slots, int rows, float* q, void* k_cache, void* v_cache, int kv_type, size_t k_scales_at,
                      size_t v_scales_at);
// Qwen3.5's Gated DeltaNet (deltanet.cu). `spans` holds n_spans chunks of 4
// values: first row, rows, state slot, 1 if the chunk starts its sequence.
// Rows of `input` are in_width long: q|k|v (conv_dim), z (value_dim), b, a.
// Encoders (encoder.cu). LayerNorm of `rows` rows of n: out = LN(x + add)
// (add may be null; out may be x).
int atl_layer_norm(const float* x, const float* add, const float* weight, const float* bias,
                   float eps, int rows, int n, float* out);
// x[r][c] += bias[c] for rows of cols values.
int atl_bias_add(float* x, const float* bias, int rows, int cols);
// GELU of the first n values in place: erf, or the tanh form when tanh_form.
int atl_gelu(float* x, int n, int tanh_form);
// im2col for a 1-D convolution over batch sequences of rows rows of channels:
// out has batch * out_rows rows of kernel * channels values; row t holds input
// rows t * stride - pad + j for j < kernel (zeros outside the sequence).
int atl_im2col(const float* x, int batch, int rows, int channels, int kernel, int stride, int pad,
               int out_rows, float* out);
// im2col for a 2-D convolution over batch images of rows x cols positions, channels
// last: out has batch * out_rows * out_cols positions of kernel * kernel * channels
// values, taps row-major (zeros outside the image; above and left: how many before the
// first row and column).
int atl_im2col_2d(const float* x, int batch, int rows, int cols, int channels, int kernel,
                  int stride, int above, int left, int out_rows, int out_cols, float* out);
// Each of rows rows of row_len values normed, in place, by the mean and variance of all
// values up to its end, then times w over its last axis of last values. stats: 2 * rows.
int atl_cumulative_norm(float* x, const float* w, int rows, int row_len, int last, float eps,
                        float* stats);
// DiffusionGemma (soften.cu): each of rows rows of logits becomes the
// probabilities at temperature; picks: a row's likeliest token and the one the
// draw (0 to 1) falls on, two a row; entropy: one a row, in nats.
int atl_soften(float* logits, int vocab, int rows, float temperature, const float* draws,
               unsigned int* picks, float* entropy);
// out[r] = sum over the tokens of shares[r][t] * table[t], rows of row_len values of
// f32 or, if half, f16 (matmul.cu).
int atl_mix_table(const float* shares, const void* table, int half, int tokens, int row_len,
                  int rows, float* out);
// Values from to to (not itself) of each row of x, between low and high.
int atl_clamp(float* x, int rows, int row_len, int from, int to, float low, float high);
// x[r][c] *= w[c] for rows rows of row_len values.
int atl_scale_columns(float* x, const float* w, int rows, int row_len);
// Row r of out = the mean of rows r * group to (r + 1) * group of x.
int atl_mean_rows(const float* x, int row_len, int group, int rows, float* out);
// out[rows[i]] = src[i] for count rows of row_len values (the inverse of gather).
int atl_scatter_rows(const float* src, int row_len, const unsigned int* rows, int count,
                     float* out);
// x[i] *= sigmoid(gate[i]) for the first n values.
int atl_sigmoid_mul(float* x, const float* gate, int n);

// FastConformer (conformer.cu). `act`: 0 ReLU, 1 SiLU. `bounds`: each row's
// window as first row and end row.
int atl_activate(float* x, int n, int act);
int atl_depthwise_conv1d(const float* x, const float* w, const float* bias,
                         const unsigned int* bounds, int rows, int channels, int kernel,
                         float* out);
int atl_depthwise_conv2d(const float* x, const float* w, const float* bias, int batch, int rows,
                         int cols, int channels, int kernel, int stride, int above, int left,
                         int out_rows, int out_cols, float* out);
// One LSTM cell step per row: gates [rows][4 hidden] (i, f, g, o); c and h in place.
int atl_lstm_cell(const float* gates, int rows, int hidden, float* c, float* h);
// GroupNorm with a group per channel: each column of x [rows][channels] over its rows.
int atl_channel_norm(const float* x, int rows, int channels, const float* weight, const float* bias,
                     float eps, float* out);
// A grouped convolution over rows with `same` length, within each row's window.
int atl_grouped_conv1d(const float* x, const float* w, const float* bias, const unsigned int* bounds,
                       int rows, int channels, int groups, int kernel, float* out);
int atl_rel_pos_attention(const float* qkv, const float* p, const float* u, const float* v,
                          const unsigned int* bounds, int rows, int heads, int head_dim,
                          int centre, int max_window, float cap, float* out);
// Causal depthwise convolution (kernel taps per channel) and SiLU over the
// first conv_dim values of each row; state: slots x conv_dim x (kernel - 1).
// Chunks are clamped to max_rows rows; a chunk naming a slot beyond `slots`
// is skipped. With `one_token` every chunk is one row.
int atl_conv1d_silu(const float* input, int in_width, int conv_dim, int kernel,
                    const float* weight, const unsigned int* spans, int n_spans, int slots,
                    int max_rows, int one_token, float* state, float* out);
// The gated delta rule per value head, token by token; state: slots of
// n_v_heads k_dim x v_dim matrices and what is pending on them
// (src/deltanet.rs). k_dim 16 to 128 in steps of 16, v_dim <= 1024. With
// `one_token` every chunk is one token, and any other is skipped. Value head v
// goes with key head v % n_k_heads if `tiled`, else v / (n_v / n_k).
int atl_gated_delta_rule(const float* conv, const float* input, int in_width, int n_k_heads,
                         int n_v_heads, int k_dim, int v_dim, int tiled, const float* a_log,
                         const float* dt_bias, const unsigned int* spans, int n_spans, int slots,
                         int max_rows, int one_token, int half, float* state, float* out);
// RecurrentGemma's recurrent unit (griffin.cu) over rows of `width` channels: a
// causal convolution of `taps`, two gates from `blocks` square blocks of weights
// each (gates: 2 x blocks x from x to), and each channel's leaky sum. conv_state:
// slots x (taps - 1) x width; state: slots x width; scratch: rows x 3 width. Chunks
// as in atl_conv1d_silu.
int atl_rg_lru(const float* x, int width, int blocks, int taps, const float* conv,
               const float* conv_bias, const float* gates, const float* gate_bias,
               const float* decay, const unsigned int* spans, int n_spans, int slots, int rows,
               float* conv_state, float* state, float* scratch, float* out);
// RMSNorm of each value head of x (rows x n_v_heads x v_dim) times silu(z),
// or sigmoid(z) with `sigmoid_gate`, z at column z_at of each row of input.
int atl_gated_rms_norm(const float* x, const float* input, int in_width, int z_at,
                       int n_v_heads, int v_dim, const float* weight, float eps, int rows,
                       int sigmoid_gate, float* out);

// Qwen4 (streams.cu): rows of `count` residual streams of `width` values.
// RMSNorm of each stream with its own `width` weights.
int atl_stream_norm(const float* x, int count, int width, const float* weight, float eps, int rows, float* out);
// x[r][s] += 2 sigmoid(gains[r][at + s] / count) y[r], rows of gains `stride`
// long; then, with a `weight`, the norm of that into out.
int atl_add_streams(float* x, const float* y, const float* gains, int at, int stride, int count, int width,
                    const float* weight, float eps, int rows, float* out);
// out[r][i] = silu(low[r][i] / count) for the first `rank` of `stride` values.
int atl_stream_rank(const float* low, int rank, int stride, int count, int rows, float* out);
// out[r] = the mean over the streams of sigmoid(gate) x.
int atl_mix_streams(const float* gate, const float* x, int count, int width, int rows, float* out);
// out[r][s] = sigmoid(signed root of key[r][s] . query[r][s] / sqrt(width)) value[r].
int atl_gate_streams(const float* key, const float* query, const float* value, int count, int width, int rows,
                     float* out);
// out += silu(a causal depthwise convolution of x, `kernel` taps `dilation`
// rows apart); state: slots x (kernel - 1) dilation x channels. Chunks as in
// atl_conv1d_silu.
int atl_add_causal_conv1d(const float* x, const float* weight, int channels, int kernel, int dilation,
                          const unsigned int* spans, int n_spans, int slots, int rows, float* state, float* out);

// Qwen4's indexer (blocks.cu). The keys of the blocks that a step finishes:
// for each of `n` touches (first row, rows, tokens before, slot) the sum of
// the last `dim` of its rows' `width` values, with the slot's if it began
// before; kept in the slot, or normed, turned and written to its entry of
// `cache` (halves or floats).
int atl_index_keys(const float* qk, int width, int dim, int rotary, int block, const float* weight, float eps,
                   float theta, const unsigned int* positions, int rows, const unsigned int* touches,
                   const unsigned int* entries, int n, int slots, float* sums, void* cache, int half);
// For each row the `picks` best complete blocks of its text and its unfinished
// one, as entries of `table` (picks + 1 a row), and in `lens` their tokens.
// scores: PICK_ROWS (256) rows of `stride` floats, one a block of the longest
// text. tiles: (first row, rows) of a chunk's rows that read keys together.
int atl_pick_blocks(const float* qk, int width, int heads, int dim, int rotary, int block, int picks,
                    const float* weight, float eps, float theta, const unsigned int* positions, const void* cache,
                    int half, const unsigned int* page_table, int per_page, int max_pages,
                    const unsigned int* seq_lens, int rows, const unsigned int* tiles, int n_tiles, float* scores,
                    int stride, unsigned int* table, unsigned int* lens);
// Rows of fused gate|up, ff each: out = silu(gate) * up; either side halves
// if in_half or out_half, else floats.
int atl_swiglu(const void* gate_up, int in_half, int ff, int rows, void* out, int out_half);
// The same with GELU (tanh form) for the gate: out = gelu_tanh(gate) * up.
int atl_geglu(const void* gate_up, int in_half, int ff, int rows, void* out, int out_half);

// Profiling: atl_profile(1) starts recording an event at each mark on the
// engine's stream; atl_profile_mark gives its index (-1 when off);
// atl_profile_elapsed waits for `to` and gives the milliseconds from `from`;
// atl_profile_reset forgets the marks.
// Free and total bytes of device memory.
int atl_mem_info(size_t* free_bytes, size_t* total_bytes);

int atl_profile(int on);
int atl_profile_mark(int* index);
int atl_profile_elapsed(int from, int to, float* ms);
int atl_profile_reset(void);

#ifdef __cplusplus
}
#endif

#endif
