// nvcc -O3 -std=c++17 -gencode arch=compute_89,code=sm_89 tools/few_rows.cu -o few_rows -lcublas && ./few_rows   (compute_75, sm_75 for a T4)
// Microseconds a call; WRONG after a time means the result was off.
// Kernels for few rows by f16 weights that lie as plain rows: which way of reading them is fast?
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define F __device__ __forceinline__
constexpr int WARP = 32;
F __half2 as_half2(unsigned int w) { return *reinterpret_cast<__half2*>(&w); }
F unsigned int word(const int4& v, int k) { return static_cast<unsigned int>(k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w); }

// A: f32 activations, no tensor cores. A warp has P outputs to itself and reads U loads (512 bytes each) of a row at a time.
template <int R, int P, int U, int NW>
__global__ void __launch_bounds__(NW * WARP) few(const __half* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows, int cols, int outs) {
    const int lane = threadIdx.x % WARP;
    const int o0 = (blockIdx.x * NW + threadIdx.x / WARP) * P;
    if (o0 >= outs) return;
    float acc[R][P];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int p = 0; p < P; ++p) acc[r][p] = 0.0f;
    for (int at = 8 * lane; at < cols; at += 8 * WARP * U) {
        int4 raw[P][U];
#pragma unroll
        for (int p = 0; p < P; ++p)
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int i = at + 8 * WARP * u;
                raw[p][u] = i < cols ? __ldg(reinterpret_cast<const int4*>(w + static_cast<size_t>(o0 + p) * cols + i)) : make_int4(0, 0, 0, 0);
            }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = at + 8 * WARP * u;
            if (i >= cols) break;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(r < rows ? r : 0) * cols + i);
                const float4 a = __ldg(xr), b = __ldg(xr + 1);
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const float2 w0 = __half22float2(as_half2(word(raw[p][u], 0))), w1 = __half22float2(as_half2(word(raw[p][u], 1)));
                    const float2 w2 = __half22float2(as_half2(word(raw[p][u], 2))), w3 = __half22float2(as_half2(word(raw[p][u], 3)));
                    float s = acc[r][p];
                    s = fmaf(w0.x, a.x, s); s = fmaf(w0.y, a.y, s); s = fmaf(w1.x, a.z, s); s = fmaf(w1.y, a.w, s);
                    s = fmaf(w2.x, b.x, s); s = fmaf(w2.y, b.y, s); s = fmaf(w3.x, b.z, s); s = fmaf(w3.y, b.w, s);
                    acc[r][p] = s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int p = 0; p < P; ++p) {
            float s = acc[r][p];
#pragma unroll
            for (int d = 1; d < WARP; d *= 2) s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
            if (lane == (r * P + p) % WARP && r < rows && o0 + p < outs) out[static_cast<size_t>(r) * outs + o0 + p] = s;
        }
}

F void mma(const unsigned int (&a)[4], unsigned int w0, unsigned int w1, float (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(w0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(w1));
}
F void load4(unsigned int (&a)[4], const __half* p) {
    const unsigned int at = static_cast<unsigned int>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(at));
}

// B: tensor cores. A warp has 8 T outputs and takes IW inputs of them a step; NW warps share 16 MT rows of activations.
template <int MT, int NW, int T, int IW>
__global__ void __launch_bounds__(NW * WARP) many(const __half* __restrict__ w, const __half* __restrict__ x, float* __restrict__ out, int rows, int cols, int outs) {
    constexpr int LD = IW + 8, BM = 16 * MT;
    constexpr int WL = T * 8 * (IW / 8) / WARP, XI = BM * (IW / 8), XL = (XI + NW * WARP - 1) / (NW * WARP);
    __shared__ __align__(16) __half xs[BM * LD];
    __shared__ __align__(16) __half ws_all[NW][8 * T * LD];
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP, me = threadIdx.x;
    __half* ws = ws_all[warp];
    const int o0 = (blockIdx.y * NW + warp) * 8 * T, r0 = blockIdx.x * BM;
    const int own = o0 < outs ? o0 : 0;
    float acc[MT][T][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    int4 xn[XL], wn[WL];
    auto fetch = [&](int at) {
#pragma unroll
        for (int j = 0; j < XL; ++j) {
            const int i = me + NW * WARP * j, r = r0 + i / (IW / 8), c = at + 8 * (i % (IW / 8));
            xn[j] = i < XI && r < rows && c < cols ? *reinterpret_cast<const int4*>(x + static_cast<size_t>(r) * cols + c) : make_int4(0, 0, 0, 0);
        }
#pragma unroll
        for (int j = 0; j < WL; ++j) {
            const int i = lane + WARP * j, c = at + 8 * (i % (IW / 8));
            wn[j] = c < cols ? *reinterpret_cast<const int4*>(w + static_cast<size_t>(own + i / (IW / 8)) * cols + c) : make_int4(0, 0, 0, 0);
        }
    };
    fetch(0);
    for (int at = 0; at < cols; at += IW) {
#pragma unroll
        for (int j = 0; j < XL; ++j) {
            const int i = me + NW * WARP * j;
            if (i < XI) *reinterpret_cast<int4*>(xs + i / (IW / 8) * LD + 8 * (i % (IW / 8))) = xn[j];
        }
#pragma unroll
        for (int j = 0; j < WL; ++j) {
            const int i = lane + WARP * j;
            *reinterpret_cast<int4*>(ws + i / (IW / 8) * LD + 8 * (i % (IW / 8))) = wn[j];
        }
        __syncthreads();
        if (at + IW < cols) fetch(at + IW);
#pragma unroll
        for (int h = 0; h < IW / 16; ++h) {
            unsigned int b[T][2];
#pragma unroll
            for (int j = 0; j < T; j += 2) {
                unsigned int t[4];
                load4(t, ws + (8 * (j + lane / 16) + lane % 8) * LD + 16 * h + 8 * (lane / 8 % 2));
#pragma unroll
                for (int k = 0; k < 4; ++k) b[j + k / 2][k % 2] = t[k];
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                unsigned int a[4];
                load4(a, xs + (16 * i + lane % 16) * LD + 16 * h + 8 * (lane / 16));
#pragma unroll
                for (int j = 0; j < T; ++j) mma(a, b[j][0], b[j][1], acc[i][j]);
            }
        }
        __syncthreads();
    }
    if (o0 >= outs) return;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = r0 + 16 * i + lane / 4 + 8 * (e / 2);
            if (r >= rows) continue;
            const int o = o0 + 2 * (lane % 4) + e % 2;
#pragma unroll
            for (int j = 0; j < T; ++j)
                if (o + 8 * j < outs) out[static_cast<size_t>(r) * outs + o + 8 * j] = acc[i][j][e];
        }
}

struct Job { const __half* w; const float* x; const __half* xh; float* out; __half* outh; int rows, cols, outs; cublasHandle_t blas; };
template <int R, int P, int U, int NW> void run_few(const Job& j) { few<R, P, U, NW><<<(j.outs + NW * P - 1) / (NW * P), NW * WARP>>>(j.w, j.x, j.out, j.rows, j.cols, j.outs); }
template <int MT, int NW, int T, int IW> void run_many(const Job& j) {
    const dim3 b((j.rows + 16 * MT - 1) / (16 * MT), (j.outs + NW * 8 * T - 1) / (NW * 8 * T));
    many<MT, NW, T, IW><<<b, NW * WARP>>>(j.w, j.xh, j.out, j.rows, j.cols, j.outs);
}
void run_blas(const Job& j) {
    const __half one = __float2half(1.0f), zero = __float2half(0.0f);
    cublasHgemm(j.blas, CUBLAS_OP_T, CUBLAS_OP_N, j.outs, j.rows, j.cols, &one, j.w, j.cols, j.xh, j.cols, &zero, j.outh, j.outs);
}
struct Way { const char* name; void (*run)(const Job&); int from, to; };
const Way WAYS[] = {
    {"cublas", run_blas, 1, 64},
#define A(R, LO, HI) {"few8x1 k8", run_few<R, 8, 1, 8>, LO, HI}, {"few4x2 k8", run_few<R, 4, 2, 8>, LO, HI}, {"few4x2 k4", run_few<R, 4, 2, 4>, LO, HI}, {"few2x4 k8", run_few<R, 2, 4, 8>, LO, HI}, {"few1x8 k8", run_few<R, 1, 8, 8>, LO, HI}, {"few4x4 k4", run_few<R, 4, 4, 4>, LO, HI}, {"few2x8 k4", run_few<R, 2, 8, 4>, LO, HI}, {"few8x2 k4", run_few<R, 8, 2, 4>, LO, HI}
    A(1, 1, 1), A(2, 2, 2), A(4, 4, 4), A(8, 5, 8),
    {"4w T8 32", run_many<1, 4, 8, 32>, 5, 16},
    {"2w T8 32", run_many<1, 2, 8, 32>, 5, 16},
    {"2w T4 64", run_many<1, 2, 4, 64>, 5, 16},
    {"4w T4 64", run_many<1, 4, 4, 64>, 5, 16},
    {"8w T4 64", run_many<1, 8, 4, 64>, 5, 16},
    {"2w T2 128", run_many<1, 2, 2, 128>, 5, 16},
    {"4w T2 128", run_many<1, 4, 2, 128>, 5, 16},
    {"8w T2 128", run_many<1, 8, 2, 128>, 5, 16},
    {"4w T4 128", run_many<1, 4, 4, 128>, 5, 16},
    {"2w T2 256", run_many<1, 2, 2, 256>, 5, 16},
    {"4w T2 256", run_many<1, 4, 2, 256>, 5, 16},
    {"4w T8 32", run_many<2, 4, 8, 32>, 17, 32},
    {"2w T8 32", run_many<2, 2, 8, 32>, 17, 32},
    {"2w T4 64", run_many<2, 2, 4, 64>, 17, 32},
    {"4w T4 64", run_many<2, 4, 4, 64>, 17, 32},
    {"8w T4 64", run_many<2, 8, 4, 64>, 17, 32},
    {"2w T2 128", run_many<2, 2, 2, 128>, 17, 32},
    {"4w T2 128", run_many<2, 4, 2, 128>, 17, 32},
    {"8w T2 128", run_many<2, 8, 2, 128>, 17, 32},
    {"4w T4 128", run_many<2, 4, 4, 128>, 17, 32},
    {"2w T2 256", run_many<2, 2, 2, 256>, 17, 32},
    {"4w T8 32", run_many<4, 4, 8, 32>, 33, 64},
    {"2w T8 32", run_many<4, 2, 8, 32>, 33, 64},
    {"2w T4 64", run_many<4, 2, 4, 64>, 33, 64},
    {"4w T4 64", run_many<4, 4, 4, 64>, 33, 64},
    {"8w T4 64", run_many<4, 8, 4, 64>, 33, 64},
    {"2w T2 128", run_many<4, 2, 2, 128>, 33, 64},
    {"4w T2 128", run_many<4, 4, 2, 128>, 33, 64},
    {"32r 4w T4 128", run_many<2, 4, 4, 128>, 17, 64},
    {"32r 8w T2 128", run_many<2, 8, 2, 128>, 17, 64},
    {"32r 2w T4 128", run_many<2, 2, 4, 128>, 17, 64},
    {"16r 4w T2 256", run_many<1, 4, 2, 256>, 17, 64},
    {"16r 2w T2 256", run_many<1, 2, 2, 256>, 17, 64},
    {"16r 4w T4 128", run_many<1, 4, 4, 128>, 17, 64},
    {"32r 2w T2 256", run_many<2, 2, 2, 256>, 17, 64},
    {"16r 2w T4 128", run_many<1, 2, 4, 128>, 17, 64},
    {"64r 2w T4 128", run_many<4, 2, 4, 128>, 33, 64},
    {"64r 4w T2 128", run_many<4, 4, 2, 128>, 33, 64},
    {"64r 4w T4 64", run_many<4, 4, 4, 64>, 33, 64},
    {"64r 8w T4 64", run_many<4, 8, 4, 64>, 33, 64},
    {"64r 2w T8 64", run_many<4, 2, 8, 64>, 33, 64},
    {"48r 4w T2 128", run_many<3, 4, 2, 128>, 33, 64},
    {"48r 2w T4 128", run_many<3, 2, 4, 128>, 33, 64}};
#define OK(e) do { int s_ = (int)(e); if (s_) { printf("error %d at line %d\n", s_, __LINE__); exit(1); } } while (0)
int main() {
    const int sizes[][2] = {{9728, 896}, {2048, 2048}, {22016, 2048}, {24576, 4096}, {4096, 12288}, {19456, 2560}, {6144, 2560}, {151936, 2560}, {7168, 1024}, {8224, 1024}, {248320, 1024}};
    cublasHandle_t blas; OK(cublasCreate(&blas));
    OK(cublasSetAtomicsMode(blas, CUBLAS_ATOMICS_ALLOWED));
    for (auto& s : sizes) {
        const int outs = s[0], cols = s[1], R = 64; const size_t n = (size_t)outs * cols;
        std::vector<unsigned short> w(n), xh(R * cols); std::vector<float> xf(R * cols), got(R * outs);
        unsigned int q = 12345; auto rnd = [&] { q = q * 1664525u + 1013904223u; return ((q >> 8) & 0xFFFF) / 65536.0f - 0.5f; };
        auto half = [&] { __half h = __float2half(rnd()); return *reinterpret_cast<unsigned short*>(&h); };
        for (auto& v : w) v = half();
        for (size_t i = 0; i < xh.size(); ++i) { xh[i] = half(); xf[i] = __half2float(*reinterpret_cast<__half*>(&xh[i])); }
        __half *dw, *dxh, *doh; float *dx, *dout;
        OK(cudaMalloc(&dw, n * 2)); OK(cudaMalloc(&dxh, R * cols * 2)); OK(cudaMalloc(&dx, R * cols * 4)); OK(cudaMalloc(&dout, (size_t)R * outs * 4)); OK(cudaMalloc(&doh, (size_t)R * outs * 2));
        OK(cudaMemcpy(dw, w.data(), n * 2, cudaMemcpyHostToDevice)); OK(cudaMemcpy(dxh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice)); OK(cudaMemcpy(dx, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
        for (int rows : {1, 2, 4, 5, 8, 16, 24, 32, 48, 64}) {
            printf("%dx%d %d rows:", outs, cols, rows);
            for (auto& way : WAYS) {
                if (rows < way.from || rows > way.to) continue;
                Job j{dw, dx, dxh, dout, doh, rows, cols, outs, blas};
                OK(cudaMemset(dout, 0, (size_t)R * outs * 4));
                std::vector<double> ts;
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
                for (int k = 0; k < 9; ++k) {
                    cudaEventRecord(a); for (int l = 0; l < 4; ++l) way.run(j); cudaEventRecord(b); OK(cudaEventSynchronize(b)); OK(cudaGetLastError());
                    float ms; cudaEventElapsedTime(&ms, a, b); if (k) ts.push_back(ms * 250);
                }
                std::sort(ts.begin(), ts.end());
                double worst = 0;
                if (way.run != run_blas) {
                    OK(cudaMemcpy(got.data(), dout, (size_t)rows * outs * 4, cudaMemcpyDeviceToHost));
                    for (int t = 0; t < 300; ++t) {  // some outputs, the last ones among them
                        const int r = t % rows, o = t < 100 ? outs - 1 - t : (int)((t * 7919ull) % outs); double e = 0;
                        for (int c = 0; c < cols; ++c) e += (double)__half2float(*reinterpret_cast<__half*>(&w[(size_t)o * cols + c])) * xf[(size_t)r * cols + c];
                        worst = std::max(worst, std::fabs(e - got[(size_t)r * outs + o]));
                    }
                }
                printf(" | %s %.0f%s", way.name, ts[ts.size() / 2], worst > 2e-1 ? " WRONG" : "");
            }
            printf("\n"); fflush(stdout);
        }
        cudaFree(dw); cudaFree(dxh); cudaFree(dx); cudaFree(dout); cudaFree(doh);
    }
}
