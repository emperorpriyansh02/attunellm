// Device memory and device information.

#include <stdio.h>

#include <cublas_v2.h>

#include <unordered_map>
#include <vector>

#include "common.cuh"

cudaStream_t g_stream = 0;
int g_sms = 1;
unsigned int* g_flash_tickets = nullptr;

const char* atl_error_string(int status) {
    if (status == ATL_OVERRUN) return "a kernel wrote past the start or the end of a buffer";
    if (status >= ATL_CUBLAS_ERROR) {
        return cublasGetStatusString(static_cast<cublasStatus_t>(status - ATL_CUBLAS_ERROR));
    }
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}

int atl_device_name(char* host_buf, size_t len) {
    int device = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) return e;
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, device);
    if (e != cudaSuccess) return e;
    snprintf(host_buf, len, "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    return 0;
}

// An empty kernel: asking for its attributes tells whether the library holds
// code this GPU runs (machine code for it, or PTX it can compile).
__global__ void probe_kernel() {}

int atl_kernels_fit(void) {
    cudaFuncAttributes attributes;
    return cudaFuncGetAttributes(&attributes, probe_kernel);
}

// Copies run on g_stream, in order with the kernels. A copy to the host waits
// for the stream, so the values are there when it returns.
static int to_device(void* dst, const void* src, size_t bytes) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream);
}

static int to_host(void* dst, const void* src, size_t bytes) {
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream);
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(g_stream);
}

// Guarded buffers by their address, with their bytes.
constexpr size_t GUARD = 4096;
static bool guarding = false;
static std::unordered_map<void*, size_t> guarded;

int atl_guard(int on) {
    guarding = on != 0;
    return 0;
}

static int alloc_guarded(void** out, size_t bytes) {
    char* base = nullptr;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&base), GUARD + bytes + GUARD);
    if (e != cudaSuccess) return e;
    e = cudaMemsetAsync(base, 0xff, GUARD, g_stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(base + GUARD, 0, bytes, g_stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(base + GUARD + bytes, 0xff, GUARD, g_stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(g_stream);
    if (e != cudaSuccess) return e;
    *out = base + GUARD;
    guarded[*out] = bytes;
    return 0;
}

// Frees `p`; ATL_OVERRUN if its guards are not as they were.
static int free_buffer(void* p) {
    const auto found = guarded.find(p);
    if (found == guarded.end()) return cudaFree(p);
    const size_t bytes = found->second;
    guarded.erase(found);
    char* at = static_cast<char*>(p);
    std::vector<unsigned char> sides(2 * GUARD);
    cudaError_t e = cudaStreamSynchronize(g_stream);
    if (e == cudaSuccess) e = cudaMemcpy(sides.data(), at - GUARD, GUARD, cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(sides.data() + GUARD, at + bytes, GUARD, cudaMemcpyDeviceToHost);
    const cudaError_t freed = cudaFree(at - GUARD);
    if (e != cudaSuccess || freed != cudaSuccess) return e != cudaSuccess ? e : freed;
    for (unsigned char b : sides)
        if (b != 0xff) return ATL_OVERRUN;
    return 0;
}

int atl_alloc_bytes(void** out, size_t bytes) {
    // Never ask for 0 bytes, so every buffer has a real address.
    if (bytes == 0) bytes = 4;
    if (guarding) return alloc_guarded(out, bytes);
    cudaError_t e = cudaMalloc(out, bytes);
    if (e != cudaSuccess) return e;
    e = cudaMemsetAsync(*out, 0, bytes, g_stream);
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(g_stream);
}

int atl_alloc(float** out, size_t n) {
    return atl_alloc_bytes(reinterpret_cast<void**>(out), n * sizeof(float));
}

int atl_free(float* p) { return free_buffer(p); }

int atl_alloc_host(void** out, size_t bytes) {
    // Mapped into the device's address space, as all pinned memory is.
    return cudaHostAlloc(out, bytes == 0 ? 4 : bytes, cudaHostAllocDefault);
}

int atl_free_host(void* p) { return cudaFreeHost(p); }

int atl_upload_bytes(void* dst, const void* host_src, size_t bytes) {
    return to_device(dst, host_src, bytes);
}

int atl_upload(float* dst, const float* host_src, size_t n) {
    return to_device(dst, host_src, n * sizeof(float));
}

int atl_download(float* host_dst, const float* src, size_t n) {
    return to_host(host_dst, src, n * sizeof(float));
}

int atl_copy(float* dst, const float* src, size_t n) {
    return cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, g_stream);
}

int atl_copy_bytes(void* dst, const void* src, size_t bytes) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, g_stream);
}

int atl_alloc_indices(unsigned int** out, size_t n) {
    return atl_alloc_bytes(reinterpret_cast<void**>(out), n * sizeof(unsigned int));
}

int atl_free_indices(unsigned int* p) { return free_buffer(p); }

int atl_upload_indices(unsigned int* dst, const unsigned int* host_src, size_t n) {
    return to_device(dst, host_src, n * sizeof(unsigned int));
}

int atl_download_indices(unsigned int* host_dst, const unsigned int* src, size_t n) {
    return to_host(host_dst, src, n * sizeof(unsigned int));
}

int atl_synchronize(void) { return cudaStreamSynchronize(g_stream); }

// CUDA graphs: everything launched on g_stream between begin and end is
// recorded, not run; launching the graph runs it all at once.
int atl_graph_begin(void) {
    return cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal);
}

int atl_graph_end(void** out) {
    cudaGraph_t graph = nullptr;
    cudaError_t e = cudaStreamEndCapture(g_stream, &graph);
    if (e != cudaSuccess) return e;
    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (e != cudaSuccess) return e;
    *out = exec;
    return 0;
}

int atl_graph_launch(void* exec) {
    return cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), g_stream);
}

int atl_graph_free(void* exec) { return cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)); }

// Profiling: CUDA events recorded on the engine's stream around each op,
// from a pool that only grows. Off, nothing is recorded.
static bool profile_on = false;
static std::vector<cudaEvent_t> profile_events;
static size_t profile_used = 0;

int atl_profile(int on) {
    profile_on = on != 0;
    profile_used = 0;
    return 0;
}

int atl_profile_mark(int* index) {
    *index = -1;
    if (!profile_on) return 0;
    if (profile_used == profile_events.size()) {
        cudaEvent_t e = nullptr;
        cudaError_t err = cudaEventCreate(&e);
        if (err != cudaSuccess) return err;
        profile_events.push_back(e);
    }
    cudaError_t err = cudaEventRecord(profile_events[profile_used], g_stream);
    if (err != cudaSuccess) return err;
    *index = static_cast<int>(profile_used++);
    return 0;
}

int atl_profile_elapsed(int from, int to, float* ms) {
    if (from < 0 || to < 0 || static_cast<size_t>(to) >= profile_used ||
        static_cast<size_t>(from) >= profile_used)
        return cudaErrorInvalidValue;
    cudaError_t err = cudaEventSynchronize(profile_events[to]);
    if (err != cudaSuccess) return err;
    return cudaEventElapsedTime(ms, profile_events[from], profile_events[to]);
}

int atl_profile_reset(void) {
    profile_used = 0;
    return 0;
}

int atl_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return cudaMemGetInfo(free_bytes, total_bytes);
}
