// Runs the packed matmul kernels of KERNELS (packed.cu, rewritten for the
// emulator by tests/emulated.rs) on the cases of the file in argv[1], and
// writes every result to argv[2]: the test packs the matrices and checks.
#include KERNELS

#include "runtime.h"

unsigned int* g_expert_counts;

// What packed.cu takes of matmul.cu.
int half_activations(const Inputs& x, int rows, int cols, const __half** out) {
    static std::vector<__half> scratch;
    if (x.half) return *out = static_cast<const __half*>(x.at), 0;
    scratch.resize(size_t(rows) * cols + 8);
    __half* at = reinterpret_cast<__half*>((reinterpret_cast<uintptr_t>(scratch.data()) + 15) & ~uintptr_t{15});
    for (size_t i = 0; i < size_t(rows) * cols; ++i) at[i] = __float2half_rn(x.floats()[i]);
    *out = at;
    return 0;
}
int plain_weights(int cols, int outs, size_t* chunk_outs, __half** out) {
    static std::vector<int4> scratch;
    *chunk_outs = 64;  // a tile at a time: outputs from the middle on too
    scratch.resize(64 * size_t(cols) / 8);
    *out = reinterpret_cast<__half*>(scratch.data());
    return 0;
}
int gemm_halves(const __half* w, const __half* x, const Outputs& out, size_t o0, int rows, int cols, int outs,
                int stride) {
    for (int r = 0; r < rows; ++r)
        for (int o = 0; o < outs; ++o) {
            float sum = 0.0f;
            for (int c = 0; c < cols; ++c) sum += __half2float(w[size_t(o) * cols + c]) * __half2float(x[size_t(r) * cols + c]);
            out.floats()[size_t(r) * stride + o0 + o] = sum;
        }
    return 0;
}

int main(int, char** argv) {
    FILE* in = fopen(argv[1], "rb");
    FILE* to = fopen(argv[2], "wb");
    // What to run (0 matmul, 1 lookup, 2 experts), the layout, how many rows,
    // where the outputs start in a row, its length, and the bytes of an expert.
    int h[12];
    while (fread(h, sizeof h, 1, in) == 1) {
        const auto [what, code, outs, cols, group, scales_at, bias_at, bytes, rows, at, stride, experts] = h;
        const size_t n = max(experts, 1);
        std::vector<int4> w(n * bytes / 16 + 1);
        std::vector<float4> x(size_t(rows) * cols / 4 + 1);
        std::vector<unsigned> ids(what == 0 ? 0 : what == 1 ? rows : 3 * at);
        if (fread(w.data(), 1, n * bytes, in) != n * bytes || (what != 1 && fread(x.data(), 4, size_t(rows) * cols, in) != size_t(rows) * cols) ||
            fread(ids.data(), 4, ids.size(), in) != ids.size())
            return 2;
        const char* base = reinterpret_cast<const char*>(w.data());
        const void* bias = bias_at < 0 ? nullptr : base + bias_at;
        std::vector<float2> got(size_t(rows) * stride / 2 + 1, make_float2(NAN, NAN));
        float* out = reinterpret_cast<float*>(got.data());
        int status = 0;
        if (what == 0) {
            status = atl_matmul_p(code, base, base + scales_at, bias, group, x.data(), 0, out + at, 0, rows, cols, outs, stride);
        } else if (what == 1) {
            status = atl_gather_rows_p(code, base, base + scales_at, bias, group, cols, outs, ids.data(), rows, out);
        } else {
            std::vector<const void*> table;
            for (size_t e = 0; e < n; ++e) table.push_back(base + e * bytes);
            status = atl_matmul_p_experts(code, table.data(), int(n), scales_at, bias_at < 0 ? 0 : bias_at, group,
                                          ids.data(), at, rows, reinterpret_cast<const float*>(x.data()), out, cols, outs);
        }
        fwrite(&status, 4, 1, to);
        fwrite(out, 4, size_t(rows) * stride, to);
    }
    fclose(to);
    return 0;
}
