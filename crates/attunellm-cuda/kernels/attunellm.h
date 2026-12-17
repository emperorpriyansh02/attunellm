// The C ABI between AttuneLLM's Rust code and its CUDA kernels.
//
// Rust calls these functions; the kernels never call back into Rust. Every
// function returns 0 on success or a CUDA error code; atl_error_string turns
// a code into text. Pointers are device memory unless named `host`. Sizes are
// counts of float values. Kernels run on the default stream: launches return
// at once, and the next copy back to the host waits for them.

#ifndef ATTUNELLM_H
#define ATTUNELLM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Device and errors.
const char* atl_error_string(int status);
int atl_device_name(char* host_buf, size_t len);

// Memory.
int atl_alloc(float** out, size_t n);  // n zeroed floats
int atl_free(float* p);
int atl_upload(float* dst, const float* host_src, size_t n);
int atl_download(float* host_dst, const float* src, size_t n);
int atl_copy(float* dst, const float* src, size_t n);
int atl_synchronize(void);

// Operations: the same arithmetic as attunellm-cpu.
int atl_rms_norm(const float* x, const float* weight, float eps, float* out, int n);
int atl_matvec(const float* w, const float* x, float* out, int rows, int cols);
int atl_rope(float* x, int n_heads, int head_dim, int pos, float theta);
int atl_silu_mul(const float* gate, const float* up, float* out, int n);
int atl_add_in_place(float* x, const float* y, int n);
int atl_attention(const float* q, const float* k_cache, const float* v_cache, float* scores,
                  float* out, int n_heads, int n_kv_heads, int head_dim, int seq_len);

#ifdef __cplusplus
}
#endif

#endif
