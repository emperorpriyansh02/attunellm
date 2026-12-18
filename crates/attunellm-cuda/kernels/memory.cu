// Device memory and device information.

#include <stdio.h>

#include <cublas_v2.h>

#include "common.cuh"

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

int atl_alloc(float** out, size_t n) {
    // Never ask for 0 bytes, so every buffer has a real address.
    size_t bytes = (n > 0 ? n : 1) * sizeof(float);
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(out), bytes);
    if (e != cudaSuccess) return e;
    return cudaMemset(*out, 0, bytes);
}

int atl_free(float* p) { return cudaFree(p); }

int atl_upload(float* dst, const float* host_src, size_t n) {
    return cudaMemcpy(dst, host_src, n * sizeof(float), cudaMemcpyHostToDevice);
}

int atl_download(float* host_dst, const float* src, size_t n) {
    return cudaMemcpy(host_dst, src, n * sizeof(float), cudaMemcpyDeviceToHost);
}

int atl_copy(float* dst, const float* src, size_t n) {
    return cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice);
}

int atl_alloc_indices(unsigned int** out, size_t n) {
    size_t bytes = (n > 0 ? n : 1) * sizeof(unsigned int);
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(out), bytes);
    if (e != cudaSuccess) return e;
    return cudaMemset(*out, 0, bytes);
}

int atl_free_indices(unsigned int* p) { return cudaFree(p); }

int atl_upload_indices(unsigned int* dst, const unsigned int* host_src, size_t n) {
    return cudaMemcpy(dst, host_src, n * sizeof(unsigned int), cudaMemcpyHostToDevice);
}

int atl_download_indices(unsigned int* host_dst, const unsigned int* src, size_t n) {
    return cudaMemcpy(host_dst, src, n * sizeof(unsigned int), cudaMemcpyDeviceToHost);
}

int atl_synchronize(void) { return cudaDeviceSynchronize(); }
