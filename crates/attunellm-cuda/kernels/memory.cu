// Device memory and device information.

#include <stdio.h>

#include "common.cuh"

const char* atl_error_string(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}

int atl_device_name(char* host_buf, size_t len) {
    // TODO step 7: the device's name and compute capability.
    return ATL_TODO;
}

int atl_alloc(float** out, size_t n) {
    // TODO step 7: cudaMalloc, then cudaMemset to zero.
    return ATL_TODO;
}

int atl_free(float* p) {
    // TODO step 7: cudaFree.
    return ATL_TODO;
}

int atl_upload(float* dst, const float* host_src, size_t n) {
    // TODO step 7: cudaMemcpy host to device.
    return ATL_TODO;
}

int atl_download(float* host_dst, const float* src, size_t n) {
    // TODO step 7: cudaMemcpy device to host.
    return ATL_TODO;
}

int atl_copy(float* dst, const float* src, size_t n) {
    // TODO step 7: cudaMemcpy device to device.
    return ATL_TODO;
}

int atl_synchronize(void) {
    // TODO step 7: cudaDeviceSynchronize.
    return ATL_TODO;
}
