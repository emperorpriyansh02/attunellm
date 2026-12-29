// The emulator itself: a block's threads as coroutines (see cuda_runtime.h).
// After the kernels, which declare what is defined here.
#pragma once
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
