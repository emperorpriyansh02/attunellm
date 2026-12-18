//! The `Backend` port: everything the model needs from a compute device.
//!
//! A backend owns its own memory (`Buffer`) and runs the operations of a
//! Llama layer on it. The CPU backend's buffer is a `Vec<f32>`; the CUDA
//! backend's buffer is GPU memory. The model is written once against this
//! trait and runs on either.
//!
//! Every operation checks its buffer sizes with the `check_*` functions below
//! before touching memory. For a GPU this is what keeps a wrong size from
//! becoming an out-of-bounds write on the device, so the checks live here,
//! once, and every backend uses them.

/// What can go wrong on a device.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BackendError {
    /// The device or its driver reported an error.
    #[error("device error: {0}")]
    Device(String),

    /// Buffer sizes do not fit the operation.
    #[error("{op}: {detail}")]
    Shape { op: &'static str, detail: String },
}

/// Memory that lives on a backend: a run of `f32` values.
pub trait DeviceBuffer {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Host memory is a buffer too: the CPU backend uses it directly.
impl DeviceBuffer for Vec<f32> {
    fn len(&self) -> usize {
        Vec::len(self)
    }
}

/// The shape of one attention call. A struct rather than loose arguments, so
/// later attention variants (sliding window, paged, prefill) add fields here
/// instead of changing every backend's signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionParams {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Positions `0..seq_len` of the caches are attended to.
    pub seq_len: usize,
}

/// The port. One implementation per device.
pub trait Backend {
    type Buffer: DeviceBuffer;

    /// A short description of the device, for logs.
    fn name(&self) -> String;

    /// A buffer of `len` zeros.
    fn alloc(&self, len: usize) -> Result<Self::Buffer, BackendError>;

    /// Copies host values into a new buffer.
    fn upload(&self, data: &[f32]) -> Result<Self::Buffer, BackendError>;

    /// Copies a whole buffer back to the host; `out` must be the same length.
    fn download(&self, buf: &Self::Buffer, out: &mut [f32]) -> Result<(), BackendError>;

    /// Copies `len` values from `src[src_at..]` to `dst[dst_at..]`.
    fn copy(
        &self,
        src: &Self::Buffer,
        src_at: usize,
        dst: &mut Self::Buffer,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError>;

    fn rms_norm(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        eps: f32,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError>;

    /// `w` holds `out.len()` rows of `x.len()` values (PyTorch's layout).
    fn matvec(
        &self,
        w: &Self::Buffer,
        x: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError>;

    fn rope(
        &self,
        x: &mut Self::Buffer,
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Result<(), BackendError>;

    fn silu_mul(
        &self,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError>;

    fn add_in_place(&self, x: &mut Self::Buffer, y: &Self::Buffer) -> Result<(), BackendError>;

    /// `scores` needs room for `n_heads * seq_len` values: a backend may
    /// compute every head at once.
    fn attention(
        &self,
        q: &Self::Buffer,
        k_cache: &Self::Buffer,
        v_cache: &Self::Buffer,
        p: &AttentionParams,
        scores: &mut Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError>;
}

fn shape(op: &'static str, detail: String) -> BackendError {
    BackendError::Shape { op, detail }
}

/// `src[src_at..src_at + len]` and `dst[dst_at..dst_at + len]` must both exist.
pub fn check_copy(
    src: usize,
    src_at: usize,
    dst: usize,
    dst_at: usize,
    len: usize,
) -> Result<(), BackendError> {
    let fits = |total: usize, at: usize| at.checked_add(len).is_some_and(|end| end <= total);
    if !fits(src, src_at) || !fits(dst, dst_at) {
        return Err(shape(
            "copy",
            format!("{len} values from {src_at} of {src} into {dst_at} of {dst}"),
        ));
    }
    Ok(())
}

/// Two or three element-wise operands of one length.
pub fn check_same(op: &'static str, lens: &[usize]) -> Result<(), BackendError> {
    if lens.windows(2).any(|w| w[0] != w[1]) {
        return Err(shape(op, format!("lengths differ: {lens:?}")));
    }
    Ok(())
}

pub fn check_matvec(w: usize, x: usize, out: usize) -> Result<(), BackendError> {
    if x == 0 || out.checked_mul(x) != Some(w) {
        return Err(shape(
            "matvec",
            format!("w has {w} values, not {out} rows of {x}"),
        ));
    }
    Ok(())
}

pub fn check_rope(x: usize, n_heads: usize, head_dim: usize) -> Result<(), BackendError> {
    if !head_dim.is_multiple_of(2) || n_heads.checked_mul(head_dim) != Some(x) {
        return Err(shape(
            "rope",
            format!("{x} values are not {n_heads} heads of an even {head_dim}"),
        ));
    }
    Ok(())
}

pub fn check_attention(
    q: usize,
    k_cache: usize,
    v_cache: usize,
    p: &AttentionParams,
    scores: usize,
    out: usize,
) -> Result<(), BackendError> {
    let AttentionParams {
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
    } = *p;
    let fail = |detail: String| Err(shape("attention", detail));
    if seq_len == 0 || head_dim == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return fail(format!("{p:?} is not a valid shape"));
    }
    if q != n_heads * head_dim || out != q {
        return fail(format!(
            "q has {q} and out {out} values, expected {}",
            n_heads * head_dim
        ));
    }
    let cached = seq_len * n_kv_heads * head_dim;
    if k_cache < cached || v_cache < cached {
        return fail(format!(
            "caches hold {k_cache} and {v_cache} values, need {cached}"
        ));
    }
    if scores < n_heads * seq_len {
        return fail(format!(
            "scores has {scores} values, need {}",
            n_heads * seq_len
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(seq_len: usize) -> AttentionParams {
        AttentionParams {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            seq_len,
        }
    }

    #[test]
    fn copy_must_fit_both_buffers() {
        assert!(check_copy(10, 2, 8, 0, 8).is_ok());
        assert!(check_copy(10, 3, 8, 0, 8).is_err());
        assert!(check_copy(10, 0, 8, 1, 8).is_err());
        assert!(check_copy(10, usize::MAX, 8, 0, 2).is_err()); // no overflow
    }

    #[test]
    fn element_wise_lengths_must_match() {
        assert!(check_same("add", &[4, 4, 4]).is_ok());
        assert_eq!(
            check_same("add", &[4, 5]),
            Err(BackendError::Shape {
                op: "add",
                detail: "lengths differ: [4, 5]".to_string()
            })
        );
    }

    #[test]
    fn matvec_needs_whole_rows() {
        assert!(check_matvec(6, 3, 2).is_ok());
        assert!(check_matvec(5, 3, 2).is_err());
        assert!(check_matvec(0, 0, 2).is_err()); // no inputs at all
    }

    #[test]
    fn rope_needs_even_heads() {
        assert!(check_rope(16, 2, 8).is_ok());
        assert!(check_rope(15, 3, 5).is_err());
        assert!(check_rope(16, 4, 8).is_err());
    }

    #[test]
    fn attention_checks_every_buffer() {
        let ok = |q, k, v, s, o| check_attention(q, k, v, &params(3), s, o).is_ok();
        assert!(ok(32, 48, 48, 12, 32));
        assert!(!ok(31, 48, 48, 12, 32)); // q
        assert!(!ok(32, 47, 48, 12, 32)); // k cache too short
        assert!(!ok(32, 48, 48, 11, 32)); // scores: one row per head
        assert!(!ok(32, 48, 48, 12, 16)); // out
        assert!(check_attention(32, 48, 48, &params(0), 12, 32).is_err());
    }

    #[test]
    fn a_vec_is_a_buffer() {
        let v = vec![1.0f32, 2.0];
        assert_eq!(DeviceBuffer::len(&v), 2);
        assert!(!DeviceBuffer::is_empty(&v));
    }
}
