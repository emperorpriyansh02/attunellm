// Runs the attention kernels of KERNELS (attention.cu, rewritten for the
// emulator by tests/emulated.rs) against sums in f64, with an int8 cache.
#include KERNELS

#include <random>
#include <vector>

dim3 blockIdx, threadIdx, blockDim, gridDim;
int emu_error = 0;
uint32_t emu_box[32][32][8];
// `extern __shared__` arrays, by the names the kernels give them.
alignas(16) float shared[12288], qs[12288];
cudaStream_t g_stream;
int g_sms = 60;
unsigned int* g_flash_tickets;

void emu_fail(const char* why) {
    printf("%s, in block %u,%u,%u\n", why, blockIdx.x, blockIdx.y, blockIdx.z);
    exit(1);
}

// Saves the callee's registers and stack, and goes on with another's.
extern "C" void emu_switch(void** from, void* to);
__asm__(
    ".globl emu_switch\nemu_switch:\n"
    "push %rbp\npush %rbx\npush %r12\npush %r13\npush %r14\npush %r15\n"
    "mov %rsp,(%rdi)\nmov %rsi,%rsp\n"
    "pop %r15\npop %r14\npop %r13\npop %r12\npop %rbx\npop %rbp\nret\n");
enum { READY = 0, AT_WARP = 1, AT_BLOCK = 2, DONE = 3 };
static void* home;
static std::vector<void*> stacks_at;
static std::vector<int> state;
static const std::function<void()>* kernel_body;
static int now;

void emu_wait(int what) {
    const int me = now;
    state[me] = what;
    emu_switch(&stacks_at[me], home);
}
static void thread_main() {
    (*kernel_body)();
    emu_wait(DONE);
    abort();
}

void emu_run(dim3 grid, int threads, size_t shared_bytes, const std::function<void()>& body) {
    if (shared_bytes > sizeof shared) {
        emu_error = cudaErrorInvalidValue;
        return;
    }
    constexpr size_t STACK = 1 << 16;
    static std::vector<char> stacks;
    stacks.resize(max(stacks.size(), STACK * (threads + 1)));
    stacks_at.resize(threads);
    state.resize(threads);
    kernel_body = &body;
    blockDim = dim3(threads);
    gridDim = grid;
    for (unsigned b = 0; b < grid.x * grid.y * grid.z; ++b) {
        blockIdx = dim3(b % grid.x, b / grid.x % grid.y, b / grid.x / grid.y);
        memset(shared, 0xff, shared_bytes);
        memset(qs, 0xff, shared_bytes);
        for (int t = 0; t < threads; ++t) {
            const uintptr_t top = reinterpret_cast<uintptr_t>(stacks.data() + STACK * (t + 1)) & ~uintptr_t{15};
            void** s = reinterpret_cast<void**>(top) - 8;
            memset(s, 0, 8 * sizeof *s);
            s[6] = reinterpret_cast<void*>(thread_main);
            stacks_at[t] = s;
            state[t] = READY;
        }
        for (int left = threads; left > 0;) {
            for (int t = 0; t < threads; ++t) {
                if (state[t] != READY) continue;
                now = t;
                threadIdx = dim3(t, 0, 0);
                emu_switch(&home, stacks_at[t]);
            }
            bool goes_on = false;
            left = 0;
            for (int w = 0; w < threads; w += 32) {
                int at[4] = {};
                for (int t = w; t < min(threads, w + 32); ++t) ++at[state[t]];
                left += at[AT_WARP] + at[AT_BLOCK];
                if (at[AT_WARP] == 0) continue;
                if (at[AT_WARP] != 32) emu_fail("a warp whose lanes do not all come to a warp's operation");
                std::fill(&state[w], &state[w] + 32, static_cast<int>(READY));
                goes_on = true;
            }
            if (!goes_on)
                for (int& s : state)
                    if (s == AT_BLOCK) s = READY;
        }
    }
}

struct Shape {
    int heads, kv_heads, dim, window;
    float scale;
};

int main() {
    g_flash_tickets = static_cast<unsigned*>(calloc(1 << 20, sizeof(unsigned)));
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uniform(-1.7f, 1.7f);
    constexpr int PAGE = 16, MAX_PAGES = 32;
    const unsigned own[] = {3, 7, 1, 9, 5, 2, 8, 6};
    // Gemma 4 12B's two kinds of layers, and Qwen3-4B's.
    const Shape shapes[] = {{16, 8, 256, 40, 1.0f}, {16, 1, 512, 0, 1.0f}, {32, 8, 128, 0, 0.0f}};
    int cases = 0, wrong = 0;
    for (const Shape& s : shapes)
        for (int rows : {1, 16, 25, 45, 69}) {
            const int kv_dim = s.kv_heads * s.dim, q_dim = s.heads * s.dim, slots = 10 * PAGE;
            const float scale = s.scale > 0.0f ? s.scale : 1.0f / sqrtf(s.dim);
            std::vector<float> q(rows * q_dim), k_unit(slots * s.kv_heads), v_unit(slots * s.kv_heads);
            std::vector<signed char> k(slots * kv_dim), v(slots * kv_dim);
            for (float& x : q) x = uniform(rng);
            for (float& x : k_unit) x = 0.12f / 127;
            for (float& x : v_unit) x = 1.7f / 127;
            for (auto* codes : {&k, &v})
                for (signed char& c : *codes) c = static_cast<signed char>(rng() % 255 - 127);
            std::vector<unsigned> table(rows * MAX_PAGES), lens(rows), tiles;
            for (int r = 0; r < rows; ++r) {
                lens[r] = r + 1;
                std::copy(own, own + 8, &table[r * MAX_PAGES]);
            }
            for (int r = 0; r < rows; r += 64) tiles.insert(tiles.end(), {unsigned(r), unsigned(min(64, rows - r))});
            std::vector<double> want(rows * q_dim);
            for (int r = 0; r < rows; ++r)
                for (int h = 0; h < s.heads; ++h) {
                    const int first = window_start(r + 1, s.window);
                    std::vector<double> score(r + 1);
                    double most = -INFINITY, sum = 0;
                    auto slot = [&](int t) {
                        return size_t(own[t / PAGE] * PAGE + t % PAGE) * s.kv_heads + h / (s.heads / s.kv_heads);
                    };
                    for (int t = first; t <= r; ++t) {
                        for (int d = 0; d < s.dim; ++d)
                            score[t] += double(q[(r * s.heads + h) * s.dim + d]) * k[slot(t) * s.dim + d];
                        score[t] *= k_unit[slot(t)] * scale;
                        most = max(most, score[t]);
                    }
                    for (int t = first; t <= r; ++t) sum += score[t] = exp(score[t] - most);
                    for (int t = first; t <= r; ++t)
                        for (int d = 0; d < s.dim; ++d)
                            want[(r * s.heads + h) * s.dim + d] +=
                                score[t] / sum * v[slot(t) * s.dim + d] * v_unit[slot(t)];
                }
            const Int8Cache keys{k.data(), k_unit.data(), log2_of(s.dim), 0};
            const Int8Cache values{v.data(), v_unit.data(), log2_of(s.dim), 0};
            // split-KV, batch-decode, tensor-decode and tensor-prefill.
            for (int kernel : {2, 5, 6, 7}) {
                if (s.dim == 512 && (kernel == 5 || kernel == 6)) continue;
                if (kernel != 7 && rows > 25) continue;  // a row a block, all alike
                const int splits = MAX_PAGES * PAGE / (kernel == 2 ? SPLIT_KEYS : FLASH_KEYS);
                std::vector<float> scratch(size_t(rows) * s.heads * splits * (s.dim + 2), NAN);
                std::vector<float> got(rows * q_dim, NAN);
                const int status = paged_attention(
                    q.data(), keys, values, table.data(), lens.data(), tiles.data(), scratch.data(), got.data(), s.heads,
                    s.kv_heads, s.dim, PAGE, MAX_PAGES, rows, kernel, splits, int(tiles.size() / 2), 64, s.window, 0.0f,
                    s.scale);
                double worst = 0;
                for (int r = 0; r < rows; ++r) {
                    double off = 0, all = 0;
                    for (int d = r * q_dim; d < (r + 1) * q_dim; ++d) {
                        off += (got[d] - want[d]) * (got[d] - want[d]);
                        all += want[d] * want[d];
                    }
                    const double share = sqrt(off / all);
                    if (!(share <= worst)) worst = share;
                }
                ++cases;
                if (status == 0 && worst < 1e-5) continue;
                ++wrong;
                printf("kernel %d, %d/%d heads of %d, %d rows: status %d, off by %g\n", kernel, s.heads, s.kv_heads,
                       s.dim, rows, status, worst);
            }
        }
    printf("%d cases, %d wrong\n", cases, wrong);
    return wrong != 0;
}
