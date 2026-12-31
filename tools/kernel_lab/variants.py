"""Versions of the kernels for lab.py to try: a name and the edits that make
it, each a file, the text to find there (once) and what to put in its place."""

MATMUL, PACKED, ATTENTION = "matmul.cu", "packed.cu", "attention.cu"

# ---------------------------------------------------------------- a prompt's products by 4-bit weights
#
# At present the weights are unpacked to f16, 16M at a time, and cuBLAS
# multiplies by them. By its own f16 weights it is a third faster.

UNPACK_LOOP = """    for (int chunk = warp; chunk < chunks; chunk += UNPACK_WARPS) {
        PChunk<C> now;
        now.fetch(m, chunks, tile, chunk, lane);
"""
UNPACK_CALL = """        unpack_kernel<C><<<(some + P_OUTS - 1) / P_OUTS, UNPACK_WARPS * WARP, 0, g_stream>>>(m, plain, cols, outs,
                                                                                            o0 / P_OUTS);
"""
BEFORE_BLAS = "    if (by_blas) return matmul_p_blas<C>(m, xh, to, rows, cols, outs, stride);\n"


def chunk(millions):
    return [(MATMUL, "constexpr size_t Q_CHUNK = 16u << 20;", f"constexpr size_t Q_CHUNK = {millions}u << 20;")]


def unpack_warps(n):
    return [(PACKED, "constexpr int UNPACK_WARPS = 4;", f"constexpr int UNPACK_WARPS = {n};")]


# The next chunk is on its way while a warp writes this one.
AHEAD = [
    (PACKED, UNPACK_LOOP, """    PChunk<C> next;
    if (warp < chunks) next.fetch(m, chunks, tile, warp, lane);
    for (int chunk = warp; chunk < chunks; chunk += UNPACK_WARPS) {
        const PChunk<C> now = next;
        if (chunk + UNPACK_WARPS < chunks) next.fetch(m, chunks, tile, chunk + UNPACK_WARPS, lane);
"""),
]


# Blocks of a part of a tile's inputs each: more of them than multiprocessors.
def unpack_parts(n):
    return [
        (PACKED, UNPACK_LOOP, UNPACK_LOOP.replace(
            "    for (int chunk = warp; chunk < chunks;",
            f"    const int part = blockIdx.y, end = chunks * (part + 1) / {n};\n"
            f"    for (int chunk = chunks * part / {n} + warp; chunk < end;")),
        (PACKED, UNPACK_CALL, UNPACK_CALL.replace("<<<(some + P_OUTS - 1) / P_OUTS,",
                                                  f"<<<dim3((some + P_OUTS - 1) / P_OUTS, {n}),")),
    ]


# The weights as columns, an input's outputs side by side: cuBLAS's own order.
COLUMNS = [
    (MATMUL, "template <int C>\nstatic int matmul_q(", """int gemm_columns(const __half* w, int lda, const __half* x, const Outputs& out, size_t o0, int rows, int cols,
                 int outs, int stride) {
    const float alpha = 1.0f, beta = 0.0f;
    void* to = static_cast<char*>(out.at) + o0 * (out.half ? sizeof(__half) : sizeof(float));
    const cublasStatus_t s =
        cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, outs, rows, cols, &alpha, w, CUDA_R_16F, lda, x, CUDA_R_16F,
                     cols, &beta, to, out.half ? CUDA_R_16F : CUDA_R_32F, stride, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT);
    return s == CUBLAS_STATUS_SUCCESS ? launch_status() : ATL_CUBLAS_ERROR + s;
}

template <int C>
static int matmul_q("""),
    (PACKED, "\nnamespace {\n", """
int gemm_columns(const __half* w, int lda, const __half* x, const Outputs& out, size_t o0, int rows, int cols,
                 int outs, int stride);

namespace {
"""),
    (PACKED, "// Row ids[b] of quantized weights as floats, a row a block: an embedding\n",
     """template <int C>
__global__ void __launch_bounds__(UNPACK_WARPS * WARP)
    unpack_columns_kernel(PMat m, __half* __restrict__ out, int cols, int lda, int tile0) {
    __shared__ __align__(16) __half smem[UNPACK_WARPS][P_CHUNK][P_OUTS];
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int tile = tile0 + blockIdx.x;
    const int chunks = cols / P_CHUNK;
    __half(*s)[P_OUTS] = smem[warp];
    for (int chunk = warp; chunk < chunks; chunk += UNPACK_WARPS) {
        PChunk<C> now;
        now.fetch(m, chunks, tile, chunk, lane);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < P_OUTS / 8; ++j) {
                const __half2 scale = now.scale_of(h, j), bias = now.bias_of(j);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const __half2 w = p_weights<C>(now.raw, now.high, h, j, r, scale, bias);
                    const int c = P_CHUNK / 2 * h + 8 * r + 2 * (lane % 4), o = 8 * j + lane / 4;
                    s[c][o] = __low2half(w);
                    s[c + 1][o] = __high2half(w);
                }
            }
        __syncwarp();
        for (int i = lane; i < P_CHUNK * (P_OUTS / 8); i += WARP) {
            const int c = i / (P_OUTS / 8), at = i % (P_OUTS / 8) * 8;
            *reinterpret_cast<int4*>(out + static_cast<size_t>(chunk * P_CHUNK + c) * lda + blockIdx.x * P_OUTS + at) =
                *reinterpret_cast<const int4*>(&s[c][at]);
        }
        __syncwarp();
    }
}

// Row ids[b] of quantized weights as floats, a row a block: an embedding
"""),
    (PACKED, "    int e = plain_weights(cols, outs, &chunk, &plain);\n",
     "    int e = plain_weights(cols, (outs + P_OUTS - 1) / P_OUTS * P_OUTS, &chunk, &plain);\n"),
    (PACKED, UNPACK_CALL, """        const int lda = (some + P_OUTS - 1) / P_OUTS * P_OUTS;
        unpack_columns_kernel<C><<<lda / P_OUTS, UNPACK_WARPS * WARP, 0, g_stream>>>(m, plain, cols, lda, o0 / P_OUTS);
"""),
    (PACKED, "        if (e == 0) e = gemm_halves(plain, xh, out, o0, rows, cols, some, stride);\n",
     "        if (e == 0) e = gemm_columns(plain, lda, xh, out, o0, rows, cols, some, stride);\n"),
]


# Never cuBLAS: a warp unpacks a tile's weights in registers for 64 rows.
IN_REGISTERS = [(PACKED, "constexpr int P_BLAS_ROWS = 1024;", "constexpr int P_BLAS_ROWS = 1 << 30;")]


# Never cuBLAS: the warps of a block unpack a chunk of each of its `tiles`
# tiles once, for `groups` times 64 rows.
def shared(tiles, groups):
    return [
        (PACKED, "// Rows from which cuBLAS, which reuses the weights it reads for more rows,\n",
         """template <int C, int MT, int NW, int RW>
__global__ void __launch_bounds__(NW * RW * WARP)
    matmul_p_shared_kernel(PMat m, const __half* __restrict__ x, void* __restrict__ out, bool half, int rows, int cols,
                           int outs, int stride) {
    constexpr int BM = 16 * MT;                 // a warp's rows
    constexpr int UNITS = 8 / RW;               // a warp's share of the 8 loads of a tile's unpacked chunk
    constexpr int A_LOADS = 4 * BM / (NW * WARP);  // 16-byte loads of activations a lane
    static_assert(8 % RW == 0 && 4 * BM % (NW * WARP) == 0, "shares are whole");
    __shared__ __align__(16) __half xs[RW][BM * P_LD];
    __shared__ __align__(16) uint4 ws[NW][8][WARP];  // [half chunk, two output tiles]: a lane's registers
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;
    const int nw = warp % NW, rw = warp / NW;
    const int own = blockIdx.y * NW + nw;
    const int tile = own < m.tiles ? own : 0;
    const int r0 = (blockIdx.x * RW + rw) * BM;
    float acc[MT][P_OUTS / 8][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < P_OUTS / 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    const int chunks = cols / P_CHUNK;
    int4 a_next[A_LOADS];
    PChunk<C> next;
    auto fetch = [&](int chunk) {
#pragma unroll
        for (int j = 0; j < A_LOADS; ++j) {
            const int i = nw * WARP + lane + NW * WARP * j;
            const int r = r0 + i / 4;
            a_next[j] = r < rows ? *reinterpret_cast<const int4*>(x + static_cast<size_t>(r) * cols + chunk * P_CHUNK + 8 * (i % 4))
                                 : make_int4(0, 0, 0, 0);
        }
        next.fetch(m, chunks, tile, chunk, lane);
    };
    fetch(0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
#pragma unroll
        for (int j = 0; j < A_LOADS; ++j) {
            const int i = nw * WARP + lane + NW * WARP * j;
            *reinterpret_cast<int4*>(xs[rw] + (i / 4) * P_LD + 8 * (i % 4)) = a_next[j];
        }
        const PChunk<C> now = next;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u / UNITS != rw) continue;
            const int h = u / 4, j = 2 * (u % 4);
            const __half2 s0 = now.scale_of(h, j), b0 = now.bias_of(j);
            const __half2 s1 = now.scale_of(h, j + 1), b1 = now.bias_of(j + 1);
            const __half2 w[4] = {p_weights<C>(now.raw, now.high, h, j, 0, s0, b0), p_weights<C>(now.raw, now.high, h, j, 1, s0, b0),
                                  p_weights<C>(now.raw, now.high, h, j + 1, 0, s1, b1), p_weights<C>(now.raw, now.high, h, j + 1, 1, s1, b1)};
            ws[nw][u][lane] = make_uint4(*reinterpret_cast<const unsigned int*>(&w[0]), *reinterpret_cast<const unsigned int*>(&w[1]),
                                         *reinterpret_cast<const unsigned int*>(&w[2]), *reinterpret_cast<const unsigned int*>(&w[3]));
        }
        __syncthreads();
        if (chunk + 1 < chunks) fetch(chunk + 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 w[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) w[k] = ws[nw][4 * h + k][lane];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                unsigned int a[4];
                p_load_a(a, xs[rw] + (16 * i + lane % 16) * P_LD + 16 * h + 8 * (lane / 16));
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    p_mma(a, as_half2(w[k].x), as_half2(w[k].y), acc[i][2 * k]);
                    p_mma(a, as_half2(w[k].z), as_half2(w[k].w), acc[i][2 * k + 1]);
                }
            }
        }
        __syncthreads();
    }
    if (own >= m.tiles) return;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = r0 + 16 * i + lane / 4 + 8 * (e / 2);
            if (r >= rows) continue;
            const int first = own * P_OUTS + 2 * (lane % 4) + e % 2;
            const size_t to = static_cast<size_t>(r) * stride + first;
#pragma unroll
            for (int j = 0; j < P_OUTS / 8; ++j) {
                if (first + 8 * j >= outs) continue;
                if (half) static_cast<__half*>(out)[to + 8 * j] = __float2half_rn(acc[i][j][e]);
                else static_cast<float*>(out)[to + 8 * j] = acc[i][j][e];
            }
        }
}

// Rows from which cuBLAS, which reuses the weights it reads for more rows,
"""),
        (PACKED, BEFORE_BLAS, f"""    if (by_blas) {{
        const dim3 blocks((rows + 64 * {groups} - 1) / (64 * {groups}), (m.tiles + {tiles} - 1) / {tiles});
        matmul_p_shared_kernel<C, 4, {tiles}, {groups}><<<blocks, {tiles * groups} * WARP, 0, g_stream>>>(m, xh, to.at, to.half, rows, cols, outs, stride);
        return launch_status();
    }}
"""),
    ]


# ---------------------------------------------------------------- a prompt's rows after a long text

SCORES = """#pragma unroll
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
"""


def scores(low, all_keys_at_once):
    """The score products in another order: `low`, those of the queries' low
    halves have sums of their own; `all_keys_at_once`, every 8 keys' sums take
    turns. A product waits for the one before it in its sum."""
    into = "lo" if low else "sc"
    zero = "            sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;\n"
    zero += "            lo[n][0] = lo[n][1] = lo[n][2] = lo[n][3] = 0.0f;\n" if low else ""
    loads = """                const __half* key_row = ks + (8 * n + (lane & 7)) * STRIDE + head_part * HP;
                if (s4 + 4 <= KS)
                    ldmatrix_x4(kb[n], key_row + 8 * (s4 + (lane >> 3)));
                else
                    ldmatrix_x2(kb[n], key_row + 8 * (s4 + ((lane >> 3) & 1)));
"""
    product = "mma_16x16x8_rows({0}[n], q{1}[s][0], q{1}[s][1], q{1}[s + 1][0], q{1}[s + 1][1], kb[n][j], kb[n][j + 1]);"
    both = f"{product.format('sc', 'hi')}\n                    {product.format(into, 'lo')}"
    text = "        float lo[NT][4];\n" if low else ""
    text += f"#pragma unroll\n        for (int n = 0; n < NT; ++n) {{\n{zero}        }}\n"
    keys = "#pragma unroll\n            for (int n = 0; n < NT; ++n) {\n"
    if all_keys_at_once:
        text += f"""#pragma unroll
        for (int s4 = 0; s4 < KS; s4 += 4) {{
            unsigned int kb[NT][4];
{keys}{loads}            }}
#pragma unroll
            for (int j = 0; j < 4; j += 2) {{
                const int s = s4 + j;
                if (s >= KS) break;
{keys}                    {both}
                }}
            }}
        }}
"""
    else:
        text += f"""#pragma unroll
        for (int n = 0; n < NT; ++n) {{
#pragma unroll
            for (int s4 = 0; s4 < KS; s4 += 4) {{
                unsigned int kb[NT][4];
{loads}#pragma unroll
                for (int j = 0; j < 4; j += 2) {{
                    const int s = s4 + j;
                    if (s >= KS) break;
                    {both}
                }}
            }}
        }}
"""
    if low:
        text += """#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) sc[n][e] += lo[n][e];
"""
    return [(ATTENTION, SCORES, text)]


NOT_AHEAD = [(ATTENTION, "    constexpr bool AHEAD = PARTS > 1;\n", "    constexpr bool AHEAD = false;\n")]
# 16 rows a block of a head of 512, and so two blocks on a multiprocessor.
SMALL_512 = [(ATTENTION, "constexpr int TP_ROW_WARPS = HD > 256 ? 2 : TP_WARPS;", "constexpr int TP_ROW_WARPS = HD > 256 ? 1 : TP_WARPS;")]
# 32 rows a block of a head of 256, the same.
SMALL_256 = [
    (ATTENTION, "constexpr int TP_ROW_WARPS = HD > 256 ? 2 : TP_WARPS;", "constexpr int TP_ROW_WARPS = HD > 128 ? 2 : TP_WARPS;"),
    (ATTENTION, "            case 256:\n                tensor_prefill_kernel<K, V, 256>",
     "            case 256:\n                grid.y = n_tiles * (TP_WARPS / TP_ROW_WARPS<256>);\n                tensor_prefill_kernel<K, V, 256>"),
]

VERSIONS = {
    "matmul": [
        ("shared, 2 tiles x 256 rows", shared(2, 4)),
        ("shared, 1 tile x 512 rows", shared(1, 8)),
        ("shared, 4 tiles x 128 rows", shared(4, 2)),
        ("in registers", IN_REGISTERS),
        ("columns", COLUMNS),
        ("columns, 64M at once", COLUMNS + chunk(64)),
        ("8M at once", chunk(8)),
        ("24M at once", chunk(24)),
        ("64M at once", chunk(64)),
        ("unpack ahead", AHEAD),
        ("unpack in 4 parts", unpack_parts(4)),
        ("unpack by 8 warps", unpack_warps(8)),
        ("unpack by 2 warps", unpack_warps(2)),
        ("unpack ahead by 8 warps", AHEAD + unpack_warps(8)),
    ],
    "attention": [
        ("keys take turns", scores(low=False, all_keys_at_once=True)),
        ("low halves apart", scores(low=True, all_keys_at_once=False)),
        ("both orders", scores(low=True, all_keys_at_once=True)),
        ("small blocks for 512", SMALL_512),
        ("small blocks, not ahead", SMALL_512 + NOT_AHEAD),
        ("not ahead", NOT_AHEAD),
        ("small blocks for 256", SMALL_256),
        ("small for 512, both orders", SMALL_512 + scores(low=True, all_keys_at_once=True)),
        ("small for 256, both orders", SMALL_256 + scores(low=True, all_keys_at_once=True)),
    ],
}

# What the checks have to say of these, or they are no checks.
CONTROLS = {
    "matmul": [
        ("the present kernel", [], "right"),
        ("the last output left out", [(PACKED, "    const Inputs in{x, x_half != 0};\n    const Outputs to{out, out_half != 0};\n",
                                   "    const Inputs in{x, x_half != 0};\n    const Outputs to{out, out_half != 0};\n    outs -= 1;\n")], "wrong"),
        ("a write past the end", [(PACKED, "    if (rows == 0 || outs == 0) return 0;\n    if (stride < outs) return cudaErrorInvalidValue;\n",
                                   "    if (rows == 0 || outs == 0) return 0;\n    if (stride < outs) return cudaErrorInvalidValue;\n"
                                   "    cudaMemsetAsync(static_cast<char*>(out) + static_cast<size_t>(rows) * stride * (out_half ? 2 : 4), 1, 4, g_stream);\n")], "wrong"),
    ],
    "attention": [
        ("the present kernel", [], "right"),
        ("a key left out", [(ATTENTION, "        x.there = t < max_len;\n", "        x.there = t < max_len && t % 64 != 5;\n")], "wrong"),
        ("a write past the end", [(ATTENTION, "        if (n_tiles == 0) return 0;\n        dim3 grid(n_heads, n_tiles);\n",
                                   "        if (n_tiles == 0) return 0;\n        dim3 grid(n_heads, n_tiles);\n"
                                   "        cudaMemsetAsync(out + static_cast<size_t>(rows) * n_heads * head_dim, 1, 4, g_stream);\n")], "wrong"),
    ],
}
