// Device memory and device information.

#include <stdio.h>

#include <cublas_v2.h>

#include "common.cuh"

cudaStream_t g_stream = 0;

const char* atl_error_string(int status) {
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

int atl_alloc_bytes(void** out, size_t bytes) {
    // Never ask for 0 bytes, so every buffer has a real address.
    if (bytes == 0) bytes = 4;
    cudaError_t e = cudaMalloc(out, bytes);
    if (e != cudaSuccess) return e;
    e = cudaMemsetAsync(*out, 0, bytes, g_stream);
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(g_stream);
}

int atl_alloc(float** out, size_t n) {
    return atl_alloc_bytes(reinterpret_cast<void**>(out), n * sizeof(float));
}

int atl_free(float* p) { return cudaFree(p); }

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

int atl_alloc_indices(unsigned int** out, size_t n) {
    return atl_alloc_bytes(reinterpret_cast<void**>(out), n * sizeof(unsigned int));
}

int atl_free_indices(unsigned int* p) { return cudaFree(p); }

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
