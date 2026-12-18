//! The C ABI of `kernels/attunellm.h`, declared for Rust.
//!
//! Every function returns 0 or a CUDA error code; `check` turns that into a
//! `Result`. Sizes are counts of `f32` values.

use std::ffi::{CStr, c_char};

use attunellm_core::BackendError;

unsafe extern "C" {
    pub fn atl_error_string(status: i32) -> *const c_char;
    pub fn atl_device_name(host_buf: *mut c_char, len: usize) -> i32;

    pub fn atl_alloc(out: *mut *mut f32, n: usize) -> i32;
    pub fn atl_free(p: *mut f32) -> i32;
    pub fn atl_upload(dst: *mut f32, host_src: *const f32, n: usize) -> i32;
    pub fn atl_download(host_dst: *mut f32, src: *const f32, n: usize) -> i32;
    pub fn atl_copy(dst: *mut f32, src: *const f32, n: usize) -> i32;
    pub fn atl_synchronize() -> i32;

    pub fn atl_rms_norm(x: *const f32, weight: *const f32, eps: f32, out: *mut f32, n: i32) -> i32;
    pub fn atl_matvec(w: *const f32, x: *const f32, out: *mut f32, rows: i32, cols: i32) -> i32;
    pub fn atl_rope(x: *mut f32, n_heads: i32, head_dim: i32, pos: i32, theta: f32) -> i32;
    pub fn atl_silu_mul(gate: *const f32, up: *const f32, out: *mut f32, n: i32) -> i32;
    pub fn atl_add_in_place(x: *mut f32, y: *const f32, n: i32) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_attention(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        scores: *mut f32,
        out: *mut f32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        seq_len: i32,
    ) -> i32;
}

/// `Ok` for status 0, otherwise the CUDA error with its message.
pub fn check(status: i32) -> Result<(), BackendError> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: atl_error_string returns a pointer to a static, NUL-terminated
    // string for every status, known or not.
    let message = unsafe { CStr::from_ptr(atl_error_string(status)) };
    Err(BackendError::Device(format!(
        "CUDA error {status}: {}",
        message.to_string_lossy()
    )))
}

/// A size as the C `int` the kernels take.
pub fn int(op: &'static str, n: usize) -> Result<i32, BackendError> {
    i32::try_from(n).map_err(|_| BackendError::Shape {
        op,
        detail: format!("{n} is too large for one launch"),
    })
}
