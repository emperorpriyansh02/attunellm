//! The C ABI of `kernels/attunellm.h`, declared for Rust.
//!
//! Every function returns 0 or an error code; `check` turns that into a
//! `Result`. Sizes are counts of values.

use std::ffi::{CStr, c_char, c_void};

use attunellm_core::{BackendError, Candidate, LogitEdit, RankAsk, RankHead};

/// `atl_expert_cache` of attunellm.h: a mixture's experts when only some of
/// them fit on the device.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExpertCache {
    pub host: *const c_void,
    pub slots: *mut c_void,
    pub stride: usize,
    pub table: *mut c_void,
    pub slot_of: *mut c_void,
    pub heat: *mut c_void,
    pub expert_in: *mut c_void,
    pub jobs: *mut c_void,
    pub count: i32,
    pub n_slots: i32,
}

unsafe extern "C" {
    pub fn atl_error_string(status: i32) -> *const c_char;
    pub fn atl_device_name(host_buf: *mut c_char, len: usize) -> i32;
    pub fn atl_kernels_fit() -> i32;
    pub fn atl_init() -> i32;

    pub fn atl_alloc_bytes(out: *mut *mut c_void, bytes: usize) -> i32;
    pub fn atl_upload_bytes(dst: *mut c_void, host_src: *const c_void, bytes: usize) -> i32;
    pub fn atl_free(p: *mut f32) -> i32;
    pub fn atl_guard(on: i32) -> i32;
    pub fn atl_upload(dst: *mut f32, host_src: *const f32, n: usize) -> i32;
    pub fn atl_download(host_dst: *mut f32, src: *const f32, n: usize) -> i32;
    pub fn atl_copy(dst: *mut f32, src: *const f32, n: usize) -> i32;
    pub fn atl_copy_bytes(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn atl_reserve_scratch(inputs: usize, cached: usize) -> i32;
    pub fn atl_alloc_host(out: *mut *mut c_void, bytes: usize) -> i32;
    pub fn atl_free_host(p: *mut c_void) -> i32;
    pub fn atl_expert_overflow(bytes: usize) -> i32;
    pub fn atl_fetch_experts(
        cache: *const ExpertCache,
        tiles: *const u32,
        n_tiles: i32,
        pairs: i32,
    ) -> i32;
    pub fn atl_alloc_indices(out: *mut *mut u32, n: usize) -> i32;
    pub fn atl_free_indices(p: *mut u32) -> i32;
    pub fn atl_upload_indices(dst: *mut u32, host_src: *const u32, n: usize) -> i32;
    pub fn atl_download_indices(host_dst: *mut u32, src: *const u32, n: usize) -> i32;
    pub fn atl_synchronize() -> i32;
    pub fn atl_graph_begin() -> i32;
    pub fn atl_graph_end(out: *mut *mut c_void) -> i32;
    pub fn atl_graph_launch(exec: *mut c_void) -> i32;
    pub fn atl_graph_free(exec: *mut c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_matmul_w16(
        w: *const c_void,
        x: *const c_void,
        x_half: i32,
        out: *mut c_void,
        out_half: i32,
        rows: i32,
        cols: i32,
        outs: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_matmul_q(
        code: i32,
        codes: *const c_void,
        scales: *const c_void,
        zeros: *const c_void,
        group: i32,
        block_rows: i32,
        x: *const c_void,
        x_half: i32,
        out: *mut f32,
        rows: i32,
        cols: i32,
        outs: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_matmul_p(
        code: i32,
        codes: *const c_void,
        scales: *const c_void,
        bias: *const c_void,
        group: i32,
        x: *const c_void,
        x_half: i32,
        out: *mut c_void,
        out_half: i32,
        rows: i32,
        cols: i32,
        outs: i32,
        stride: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_gather_rows_p(
        code: i32,
        codes: *const c_void,
        scales: *const c_void,
        bias: *const c_void,
        group: i32,
        cols: i32,
        outs: i32,
        ids: *const u32,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_dequantize(
        code: i32,
        codes: *const c_void,
        scales: *const c_void,
        zeros: *const c_void,
        group: i32,
        block_rows: i32,
        cols: i32,
        outs: i32,
        out: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_route_experts(
        scores: *const f32,
        rows: i32,
        experts: i32,
        top_k: i32,
        normalize: i32,
        scale: *const f32,
        weights: *mut f32,
        pair_of: *mut u32,
        row_of: *mut u32,
        tiles: *mut u32,
        max_tiles: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_matmul_experts(
        half: i32,
        table: *const c_void,
        experts: i32,
        tiles: *const u32,
        n_tiles: i32,
        pairs: i32,
        x: *const f32,
        out: *mut f32,
        cols: i32,
        outs: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_matmul_p_experts(
        code: i32,
        table: *const c_void,
        experts: i32,
        scales_at: usize,
        bias_at: usize,
        group: i32,
        tiles: *const u32,
        n_tiles: i32,
        pairs: i32,
        x: *const f32,
        out: *mut f32,
        cols: i32,
        outs: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_combine_experts(
        y: *const f32,
        width: i32,
        rows: i32,
        top_k: i32,
        weights: *const f32,
        pair_of: *const u32,
        shared: *const f32,
        gate: *const f32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_add_rms_norm(
        x: *mut f32,
        y: *const f32,
        weight: *const f32,
        eps: f32,
        out: *mut c_void,
        out_half: i32,
        n: i32,
        rows: i32,
    ) -> i32;

    pub fn atl_gather_rows(
        table: *const f32,
        row_len: i32,
        ids: *const u32,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_gather_rows_h(
        table: *const c_void,
        row_len: i32,
        ids: *const u32,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_mul(x: *mut f32, y: *const f32, n: i32) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_mix_rows(
        srcs: *const *const f32,
        count: i32,
        coefs: *const f32,
        stride: i32,
        at: i32,
        add: f32,
        base: *const f32,
        rows: i32,
        width: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_match_magnitude(
        x: *mut f32,
        target: *const f32,
        rows: i32,
        width: i32,
        floor: f32,
    ) -> i32;
    pub fn atl_gaussian_topk(
        x: *mut f32,
        rows: i32,
        cols: i32,
        stride: i32,
        multiplier: f32,
    ) -> i32;
    pub fn atl_scale(x: *mut f32, n: i32, factor: f32) -> i32;
    pub fn atl_rms_norm(
        x: *const f32,
        weight: *const f32,
        eps: f32,
        out: *mut f32,
        n: i32,
        rows: i32,
    ) -> i32;
    pub fn atl_matmul(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        rows: i32,
        cols: i32,
        outs: i32,
    ) -> i32;
    pub fn atl_rope(
        x: *mut f32,
        n_heads: i32,
        head_dim: i32,
        positions: *const u32,
        rows: i32,
        theta: f32,
    ) -> i32;
    pub fn atl_matmul_heads(
        w: *const f32,
        x: *const f32,
        out: *mut f32,
        rows: i32,
        heads: i32,
        skip: i32,
        kept: i32,
        ins: i32,
        outs: i32,
        row: i32,
    ) -> i32;
    pub fn atl_norm_latents(
        x: *const f32,
        weight: *const f32,
        eps: f32,
        rows: i32,
        turned: i32,
        latent: i32,
        out: *mut f32,
        at: i32,
        times: i32,
        row: i32,
    ) -> i32;
    pub fn atl_rope_by(
        x: *mut f32,
        n_heads: i32,
        head_dim: i32,
        rows: i32,
        angles: *const f32,
    ) -> i32;
    pub fn atl_silu_mul(gate: *const f32, up: *const f32, out: *mut f32, n: i32) -> i32;
    pub fn atl_add_in_place(x: *mut f32, y: *const f32, n: i32) -> i32;
    pub fn atl_write_kv(
        k: *const f32,
        v: *const f32,
        kv_dim: i32,
        slots: *const u32,
        rows: i32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_type: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_paged_attention(
        q: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        page_table: *const u32,
        seq_lens: *const u32,
        tiles: *const u32,
        scores: *mut f32,
        out: *mut f32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        page_size: i32,
        max_pages: i32,
        batch: i32,
        kernel: i32,
        splits: i32,
        n_tiles: i32,
        tile_rows: i32,
        kv_type: i32,
        k_scales_at: usize,
        v_scales_at: usize,
        window: i32,
        softcap: f32,
        scale: f32,
    ) -> i32;
    pub fn atl_argmax_rows(logits: *const f32, vocab: i32, rows: i32, out: *mut u32) -> i32;
    pub fn atl_rank_rows(
        logits: *mut f32,
        vocab: i32,
        rows: i32,
        host_asks: *const RankAsk,
        host_masks: *const u64,
        masks: i32,
        host_edits: *const LogitEdit,
        edits: i32,
        host_heads: *mut RankHead,
        host_lists: *mut Candidate,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_rope_write_kv(
        qkv: *const f32,
        bias: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        eps: f32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        positions: *const u32,
        theta: f32,
        inv_freq: *const f32,
        rope_scale: f32,
        q_beta: f32,
        q_original: f32,
        factor: f32,
        rotary: i32,
        pairs: i32,
        v_norm: i32,
        axes: i32,
        time: i32,
        down: i32,
        across: i32,
        slots: *const u32,
        rows: i32,
        q: *mut f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_type: i32,
        k_scales_at: usize,
        v_scales_at: usize,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_layer_norm(
        x: *const f32,
        add: *const f32,
        weight: *const f32,
        bias: *const f32,
        eps: f32,
        rows: i32,
        n: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_bias_add(x: *mut f32, bias: *const f32, rows: i32, cols: i32) -> i32;
    pub fn atl_gelu(x: *mut f32, n: i32, tanh_form: i32) -> i32;
    pub fn atl_softcap(x: *mut f32, n: i32, cap: f32) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_im2col_2d(
        x: *const f32,
        batch: i32,
        rows: i32,
        cols: i32,
        channels: i32,
        kernel: i32,
        stride: i32,
        above: i32,
        left: i32,
        out_rows: i32,
        out_cols: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_soften(
        logits: *mut f32,
        vocab: i32,
        rows: i32,
        temperature: f32,
        draws: *const f32,
        picks: *mut u32,
        entropy: *mut f32,
    ) -> i32;
    pub fn atl_mix_table(
        shares: *const f32,
        table: *const c_void,
        half: i32,
        tokens: i32,
        row_len: i32,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_cumulative_norm(
        x: *mut f32,
        w: *const f32,
        rows: i32,
        row_len: i32,
        last: i32,
        eps: f32,
        stats: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_rg_lru(
        x: *const f32,
        width: i32,
        blocks: i32,
        taps: i32,
        conv: *const f32,
        conv_bias: *const f32,
        gates: *const f32,
        gate_bias: *const f32,
        decay: *const f32,
        spans: *const u32,
        n_spans: i32,
        slots: i32,
        rows: i32,
        conv_state: *mut f32,
        state: *mut f32,
        scratch: *mut f32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_clamp(
        x: *mut f32,
        rows: i32,
        row_len: i32,
        from: i32,
        to: i32,
        low: f32,
        high: f32,
    ) -> i32;
    pub fn atl_scale_columns(x: *mut f32, w: *const f32, rows: i32, row_len: i32) -> i32;
    pub fn atl_mean_rows(x: *const f32, row_len: i32, group: i32, rows: i32, out: *mut f32) -> i32;
    pub fn atl_scatter_rows(
        src: *const f32,
        row_len: i32,
        rows: *const u32,
        count: i32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_im2col(
        x: *const f32,
        batch: i32,
        rows: i32,
        channels: i32,
        kernel: i32,
        stride: i32,
        pad: i32,
        out_rows: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_sigmoid_mul(x: *mut f32, gate: *const f32, n: i32) -> i32;
    pub fn atl_activate(x: *mut f32, n: i32, act: i32) -> i32;
    pub fn atl_depthwise_conv1d(
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        bounds: *const u32,
        rows: i32,
        channels: i32,
        kernel: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_depthwise_conv2d(
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        batch: i32,
        rows: i32,
        cols: i32,
        channels: i32,
        kernel: i32,
        stride: i32,
        above: i32,
        left: i32,
        out_rows: i32,
        out_cols: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_channel_norm(
        x: *const f32,
        rows: i32,
        channels: i32,
        weight: *const f32,
        bias: *const f32,
        eps: f32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_grouped_conv1d(
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        bounds: *const u32,
        rows: i32,
        channels: i32,
        groups: i32,
        kernel: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_lstm_cell(
        gates: *const f32,
        rows: i32,
        hidden: i32,
        c: *mut f32,
        h: *mut f32,
    ) -> i32;
    pub fn atl_rel_pos_attention(
        qkv: *const f32,
        p: *const f32,
        u: *const f32,
        v: *const f32,
        bounds: *const u32,
        rows: i32,
        heads: i32,
        head_dim: i32,
        centre: i32,
        max_window: i32,
        cap: f32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_conv1d_silu(
        input: *const f32,
        in_width: i32,
        conv_dim: i32,
        kernel: i32,
        weight: *const f32,
        spans: *const u32,
        n_spans: i32,
        slots: i32,
        max_rows: i32,
        one_token: i32,
        state: *mut f32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_gated_delta_rule(
        conv: *const f32,
        input: *const f32,
        in_width: i32,
        n_k_heads: i32,
        n_v_heads: i32,
        k_dim: i32,
        v_dim: i32,
        tiled: i32,
        a_log: *const f32,
        dt_bias: *const f32,
        spans: *const u32,
        n_spans: i32,
        slots: i32,
        max_rows: i32,
        one_token: i32,
        half: i32,
        state: *mut f32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_gated_rms_norm(
        x: *const f32,
        input: *const f32,
        in_width: i32,
        z_at: i32,
        n_v_heads: i32,
        v_dim: i32,
        weight: *const f32,
        eps: f32,
        rows: i32,
        sigmoid_gate: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_stream_norm(
        x: *const f32,
        count: i32,
        width: i32,
        weight: *const f32,
        eps: f32,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_add_streams(
        x: *mut f32,
        y: *const f32,
        gains: *const f32,
        at: i32,
        stride: i32,
        count: i32,
        width: i32,
        weight: *const f32,
        eps: f32,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_stream_rank(
        low: *const f32,
        rank: i32,
        stride: i32,
        count: i32,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_mix_streams(
        gate: *const f32,
        x: *const f32,
        count: i32,
        width: i32,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    pub fn atl_gate_streams(
        key: *const f32,
        query: *const f32,
        value: *const f32,
        count: i32,
        width: i32,
        rows: i32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_add_causal_conv1d(
        x: *const f32,
        weight: *const f32,
        channels: i32,
        kernel: i32,
        dilation: i32,
        spans: *const u32,
        n_spans: i32,
        slots: i32,
        rows: i32,
        state: *mut f32,
        out: *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_index_keys(
        qk: *const f32,
        width: i32,
        dim: i32,
        rotary: i32,
        block: i32,
        weight: *const f32,
        eps: f32,
        theta: f32,
        positions: *const u32,
        rows: i32,
        touches: *const u32,
        entries: *const u32,
        n: i32,
        slots: i32,
        sums: *mut f32,
        cache: *mut c_void,
        half: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn atl_pick_blocks(
        qk: *const f32,
        width: i32,
        heads: i32,
        dim: i32,
        rotary: i32,
        block: i32,
        picks: i32,
        weight: *const f32,
        eps: f32,
        theta: f32,
        positions: *const u32,
        cache: *const c_void,
        half: i32,
        page_table: *const u32,
        per_page: i32,
        max_pages: i32,
        seq_lens: *const u32,
        rows: i32,
        tiles: *const u32,
        n_tiles: i32,
        scores: *mut f32,
        stride: i32,
        table: *mut u32,
        lens: *mut u32,
    ) -> i32;
    pub fn atl_swiglu(
        gate_up: *const c_void,
        in_half: i32,
        ff: i32,
        rows: i32,
        out: *mut c_void,
        out_half: i32,
    ) -> i32;
    pub fn atl_geglu(
        gate_up: *const c_void,
        in_half: i32,
        ff: i32,
        rows: i32,
        out: *mut c_void,
        out_half: i32,
    ) -> i32;
    pub fn atl_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
    pub fn atl_profile(on: i32) -> i32;
    pub fn atl_profile_mark(index: *mut i32) -> i32;
    pub fn atl_profile_elapsed(from: i32, to: i32, ms: *mut f32) -> i32;
    pub fn atl_profile_reset() -> i32;
}

/// `Ok` for status 0, otherwise the CUDA or cuBLAS error with its message.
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
