//! `CpuBackend`: this crate's kernels behind the core's `Backend` port.
//!
//! Buffers are plain `Vec<f32>`, indices `HostIndices`. Sizes and index
//! limits are checked with the core's `check_*` functions first, so a wrong
//! size is an error here, never a panic.

use attunellm_core::backend::{
    check_argmax, check_bias_add, check_bounds, check_channel_norm, check_conv1d, check_copy,
    check_copy_within, check_cumulative_norm, check_delta_rule, check_depthwise_conv1d,
    check_depthwise_conv2d, check_gated_rms_norm, check_gather, check_grouped_conv1d, check_im2col,
    check_im2col_2d, check_indices, check_int8_cache, check_layer_norm, check_lstm_cell,
    check_matmul, check_matmul_part, check_mix_table, check_paged_attention, check_rank,
    check_rel_pos_attention, check_rg_lru, check_rope, check_rope_by, check_rope_write_kv,
    check_rows, check_scatter, check_sigmoid_mul, check_soften, check_spans, check_swiglu,
    check_write_kv, int4_is_a_cache,
};
use attunellm_core::blocks::{check_index_keys, check_pick_blocks};
use attunellm_core::latent::{check_matmul_heads, check_norm_latents};
use attunellm_core::moe::{
    check_combine, check_matmul_experts, check_route, check_upload_experts, group_experts,
};
use attunellm_core::streams::{
    check_add_streams, check_causal_conv1d, check_gate_streams, check_mix_streams,
    check_stream_norm, check_stream_rank,
};
use attunellm_core::{
    Activation, AttentionKernel, Backend, BackendError, BlockIndex, CausalConv, Conv1d, Conv2d,
    DeltaNet, DeviceIndices, Dtype, ExpertPicks, HeadMatmul, HostIndices, LISTED, LatentPlace,
    MoeRoute, PagedAttention, QkvLayout, QkvPrep, QuantCode, QuantMatrix, RankPlan, Ranked,
    RelPosAttention, RgLru, RgLruWeights, RowMix, Streams, TILE_FIELDS, check_mix_rows, rank_row,
    round_head_to_int4, round_head_to_int8, round_to_f16, round_to_i8, spread_head,
};

use crate::activation::gelu;
use crate::batch;
use crate::blocks;
use crate::conformer;
use crate::conv;
use crate::deltanet;
use crate::griffin;
use crate::latent;
use crate::moe;
use crate::norm::{layer_norm, rms_norm};
use crate::rope::{frequencies, query_scale, rope_table};
use crate::soften;
use crate::streams;
use crate::{add_in_place, silu_mul};

/// The CPU, running the reference kernels on host memory.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    type Buffer = Vec<f32>;
    type Indices = HostIndices;
    type Graph = ();

    fn name(&self) -> String {
        "cpu".to_string()
    }

    fn alloc(&self, len: usize) -> Result<Vec<f32>, BackendError> {
        Ok(vec![0.0; len])
    }

    /// The CPU computes in f32 whatever the storage type; a value "stored as
    /// f16" (or quantized) is kept as the f32 that f16 (or the codes with
    /// their scales and zeros) read back as, so the CPU gives what a GPU
    /// storing it and computing in f32 gives.
    fn dtypes(&self) -> Vec<Dtype> {
        Dtype::ALL.to_vec()
    }

    fn alloc_as(&self, len: usize, _dtype: Dtype) -> Result<Vec<f32>, BackendError> {
        Ok(vec![0.0; len])
    }

    fn upload_as(&self, data: &[f32], dtype: Dtype) -> Result<Vec<f32>, BackendError> {
        Ok(match dtype {
            Dtype::F32 => data.to_vec(),
            Dtype::F16 => data.iter().map(|&x| round_to_f16(x)).collect(),
            Dtype::I8 => round_to_i8(data),
            Dtype::I4 => return Err(int4_is_a_cache("upload_as")),
        })
    }

    /// Every code, as the reference: the values the matrix stands for.
    fn quant_codes(&self) -> Vec<QuantCode> {
        QuantCode::all()
    }

    fn upload_quant(&self, m: &QuantMatrix, _fallback: Dtype) -> Result<Vec<f32>, BackendError> {
        m.validate().map_err(|detail| BackendError::Shape {
            op: "upload_quant",
            detail,
        })?;
        Ok(m.dequantize())
    }

    fn alloc_indices(&self, capacity: usize) -> Result<HostIndices, BackendError> {
        Ok(HostIndices::new(capacity))
    }

    fn upload(&self, data: &[f32]) -> Result<Vec<f32>, BackendError> {
        Ok(data.to_vec())
    }

    fn download(&self, buf: &Vec<f32>, out: &mut [f32]) -> Result<(), BackendError> {
        check_rows("download", 1, out.len(), &[buf.len()])?;
        out.copy_from_slice(&buf[..out.len()]);
        Ok(())
    }

    fn write_indices(
        &self,
        src: &[u32],
        limit: u32,
        dst: &mut HostIndices,
    ) -> Result<(), BackendError> {
        check_indices(src, limit, dst.capacity())?;
        dst.set(src, limit);
        Ok(())
    }

    fn read_indices(&self, src: &HostIndices, out: &mut [u32]) -> Result<(), BackendError> {
        check_rows("read_indices", 1, out.len(), &[src.count()])?;
        out.copy_from_slice(&src.values()[..out.len()]);
        Ok(())
    }

    fn copy(
        &self,
        src: &Vec<f32>,
        src_at: usize,
        dst: &mut Vec<f32>,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        check_copy(src.len(), src_at, dst.len(), dst_at, len)?;
        dst[dst_at..dst_at + len].copy_from_slice(&src[src_at..src_at + len]);
        Ok(())
    }

    fn copy_within(
        &self,
        buf: &mut Vec<f32>,
        src_at: usize,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        check_copy_within(buf.len(), src_at, dst_at, len)?;
        buf.copy_within(src_at..src_at + len, dst_at);
        Ok(())
    }

    fn write(&self, data: &[f32], dst: &mut Vec<f32>) -> Result<(), BackendError> {
        check_rows("write", 1, data.len(), &[dst.len()])?;
        dst[..data.len()].copy_from_slice(data);
        Ok(())
    }

    fn gather_rows(
        &self,
        table: &Vec<f32>,
        row_len: usize,
        ids: &HostIndices,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_gather(table.len(), row_len, ids.count(), ids.limit(), out.len())?;
        batch::gather_rows(table, row_len, ids.values(), out);
        Ok(())
    }

    fn rms_norm(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        eps: f32,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_rows("rms_norm", rows, weight.len(), &[x.len(), out.len()])?;
        batch::rms_norm_rows(x, weight, eps, rows, out);
        Ok(())
    }

    fn matmul(
        &self,
        w: &Vec<f32>,
        x: &Vec<f32>,
        rows: usize,
        cols: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_matmul(w.len(), x.len(), out.len(), rows, cols)?;
        batch::matmul(w, x, rows, cols, out);
        Ok(())
    }

    fn matmul_part(
        &self,
        w: &Vec<f32>,
        x: &Vec<f32>,
        rows: usize,
        cols: usize,
        out: &mut Vec<f32>,
        at: usize,
        stride: usize,
    ) -> Result<(), BackendError> {
        let lens = (w.len(), x.len(), out.len());
        let outs = check_matmul_part(lens, (rows, cols), (at, stride))?;
        for r in 0..rows {
            let to = r * stride + at;
            batch::matmul(w, &x[r * cols..], 1, cols, &mut out[to..to + outs]);
        }
        Ok(())
    }

    fn matmul_parts(&self, _w: &Vec<f32>) -> bool {
        true
    }

    fn upload_experts(
        &self,
        experts: Vec<Vec<f32>>,
        _slots: usize, // the host's memory is the device's
    ) -> Result<Vec<f32>, BackendError> {
        check_upload_experts(&experts)?;
        Ok(experts.concat())
    }

    fn route_experts(
        &self,
        scores: &Vec<f32>,
        rows: usize,
        route: MoeRoute,
        scale: Option<&Vec<f32>>,
        picks: &mut ExpertPicks<Vec<f32>, HostIndices>,
    ) -> Result<(), BackendError> {
        let (scale_len, weights) = (scale.map(Vec::len), picks.weights.len());
        check_route(scores.len(), rows, route, scale_len, weights, picks)?;
        let pairs = route.pairs(rows);
        let mut chosen = vec![0; pairs];
        moe::choose_experts(
            &scores[..rows * route.experts],
            route,
            scale.map(Vec::as_slice),
            &mut chosen,
            &mut picks.weights[..pairs],
        );
        let limit = route.experts.max(pairs + 1) as u32;
        group_experts(
            &chosen,
            route,
            picks.pair_of.write(pairs, pairs as u32),
            picks.row_of.write(pairs, rows as u32),
            picks
                .tiles
                .write(TILE_FIELDS * route.max_tiles(rows), limit),
        );
        Ok(())
    }

    fn matmul_experts(
        &self,
        w: &Vec<f32>,
        experts: usize,
        x: &Vec<f32>,
        picks: &ExpertPicks<Vec<f32>, HostIndices>,
        cols: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        let pairs = picks.row_of.count();
        check_matmul_experts(w.len(), experts, x.len(), pairs, cols, out.len())?;
        moe::matmul_experts(w, experts, x, picks.tiles.values(), cols, out);
        Ok(())
    }

    fn combine_experts(
        &self,
        y: &Vec<f32>,
        width: usize,
        rows: usize,
        top_k: usize,
        picks: &ExpertPicks<Vec<f32>, HostIndices>,
        shared: Option<(&Vec<f32>, &Vec<f32>)>,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_combine(
            y.len(),
            width,
            rows,
            top_k,
            picks.weights.len(),
            picks.pair_of.count(),
            shared.map(|(x, gate)| (x.len(), gate.len())),
            out.len(),
        )?;
        moe::combine_experts(
            y,
            width,
            top_k,
            &picks.weights,
            picks.pair_of.values(),
            shared.map(|(x, gate)| (x.as_slice(), gate.as_slice())),
            &mut out[..rows * width],
        );
        Ok(())
    }

    fn rope(
        &self,
        x: &mut Vec<f32>,
        n_heads: usize,
        head_dim: usize,
        positions: &HostIndices,
        theta: f32,
    ) -> Result<(), BackendError> {
        check_rope(x.len(), n_heads, head_dim, positions.count())?;
        batch::rope_rows(x, n_heads, head_dim, positions.values(), theta);
        Ok(())
    }

    fn rope_by(
        &self,
        x: &mut Vec<f32>,
        n_heads: usize,
        head_dim: usize,
        rows: usize,
        angles: &Vec<f32>,
    ) -> Result<(), BackendError> {
        check_rope_by(x.len(), n_heads, head_dim, rows, angles.len())?;
        let rows_of = x.chunks_exact_mut((n_heads * head_dim).max(1)).take(rows);
        for (row, angles) in rows_of.zip(angles.chunks_exact((head_dim / 2).max(1))) {
            crate::rope::rope_by(row, head_dim, angles);
        }
        Ok(())
    }

    fn matmul_heads(
        &self,
        w: &Vec<f32>,
        x: &Vec<f32>,
        rows: usize,
        shape: &HeadMatmul,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_matmul_heads(w.len(), x.len(), rows, shape, out.len())?;
        latent::matmul_heads(w, x, rows, shape, out);
        Ok(())
    }

    fn norm_latents(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        eps: f32,
        rows: usize,
        place: &LatentPlace,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_norm_latents(x.len(), weight.len(), rows, place, out.len())?;
        latent::norm_latents(x, weight, eps, rows, place, out);
        Ok(())
    }

    fn silu_mul(
        &self,
        gate: &Vec<f32>,
        up: &Vec<f32>,
        n: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_rows("silu_mul", 1, n, &[gate.len(), up.len(), out.len()])?;
        silu_mul(&gate[..n], &up[..n], &mut out[..n]);
        Ok(())
    }

    fn rope_write_kv(
        &self,
        qkv: &Vec<f32>,
        layout: QkvLayout,
        prep: QkvPrep<'_, Vec<f32>>,
        positions: &HostIndices,
        theta: f32,
        slots: &HostIndices,
        q: &mut Vec<f32>,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        cache_dtype: Dtype,
    ) -> Result<(), BackendError> {
        let lens = (
            prep.bias.map(Vec::len),
            prep.q_norm.map(Vec::len),
            prep.k_norm.map(Vec::len),
            prep.inv_freq.map(Vec::len),
        );
        let len_prep = QkvPrep {
            bias: lens.0.as_ref(),
            q_norm: lens.1.as_ref(),
            k_norm: lens.2.as_ref(),
            norm_eps: prep.norm_eps,
            rotary_dim: prep.rotary_dim,
            inv_freq: lens.3.as_ref(),
            rope_scale: prep.rope_scale,
            query_scale: prep.query_scale,
            rope_pairs: prep.rope_pairs,
            v_norm: prep.v_norm,
            rope_factor: prep.rope_factor,
            axes: prep.axes,
        };
        check_rope_write_kv(
            qkv.len(),
            layout,
            len_prep,
            positions.count(),
            slots.count(),
            slots.limit(),
            q.len(),
            k_cache.len(),
            v_cache.len(),
        )?;
        let (qd, kvd, hd) = (layout.q_dim(), layout.kv_dim(), layout.head_dim);
        if cache_dtype.has_codes() {
            check_int8_cache("rope_write_kv", hd)?;
        }
        let (rotary, pairs) = (prep.rotary(hd), prep.pairs(hd));
        // RoPE's frequencies: YaRN's table, or theta's.
        let freqs: Vec<f32> = match prep.inv_freq {
            Some(f) => f.clone(),
            None => frequencies(rotary, pairs, theta, prep.factor()),
        };
        let ones = vec![1.0; if prep.v_norm { hd } else { 0 }];
        let mut biased = vec![0.0; layout.width()];
        let mut normed = vec![0.0; hd];
        // RMSNorm of every head of `x` with weights `w`, in place.
        let mut norm_heads = |x: &mut [f32], w: Option<&Vec<f32>>| {
            if let Some(w) = w {
                for head in x.chunks_exact_mut(hd) {
                    rms_norm(head, w, prep.norm_eps, &mut normed);
                    head.copy_from_slice(&normed);
                }
            }
        };
        let rows = qkv.chunks_exact(layout.width());
        let each = if prep.axes.is_some() { 3 } else { 1 };
        let positions = positions.values().chunks_exact(each);
        let mut angles = Vec::with_capacity(freqs.len());
        for (r, (row, (at, &slot))) in rows.zip(positions.zip(slots.values())).enumerate() {
            let pos = at[0];
            // Every pair's angle, by the position it turns with.
            angles.clear();
            angles.extend(freqs.iter().enumerate().map(|(i, f)| {
                let axis = prep.axes.map_or(0, |a| a.of(i));
                at[axis] as f32 * f
            }));
            let row = match prep.bias {
                Some(bias) => {
                    for ((o, x), b) in biased.iter_mut().zip(row).zip(bias) {
                        *o = x + b;
                    }
                    &biased[..]
                }
                None => row,
            };
            let qr = &mut q[r * qd..(r + 1) * qd];
            qr.copy_from_slice(&row[..qd]);
            norm_heads(qr, prep.q_norm);
            rope_table(qr, layout.n_heads, hd, rotary, 1, &angles, prep.rope_scale);
            if let Some((beta, original)) = prep.query_scale {
                let s = query_scale(pos as usize, beta, original);
                qr.iter_mut().for_each(|x| *x *= s);
            }
            let at = slot as usize * kvd..(slot as usize + 1) * kvd;
            let k = &mut k_cache[at.clone()];
            k.copy_from_slice(&row[qd..qd + kvd]);
            norm_heads(k, prep.k_norm);
            rope_table(
                k,
                layout.n_kv_heads,
                hd,
                rotary,
                1,
                &angles,
                prep.rope_scale,
            );
            let v = &mut v_cache[at];
            v.copy_from_slice(&row[qd + kvd..qd + 2 * kvd]);
            if prep.v_norm {
                norm_heads(v, Some(&ones));
            }
            match cache_dtype {
                Dtype::F32 => {}
                Dtype::F16 => {
                    for x in k.iter_mut().chain(v.iter_mut()) {
                        *x = round_to_f16(*x);
                    }
                }
                Dtype::I8 | Dtype::I4 => {
                    qr.chunks_exact_mut(hd).for_each(spread_head);
                    k.chunks_exact_mut(hd).for_each(spread_head);
                    k.chunks_exact_mut(hd).for_each(round_head_to_int8);
                    let round = match cache_dtype {
                        Dtype::I4 => round_head_to_int4,
                        _ => round_head_to_int8,
                    };
                    v.chunks_exact_mut(hd).for_each(round);
                }
            }
        }
        Ok(())
    }

    fn geglu(
        &self,
        gate_up: &Vec<f32>,
        ff: usize,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_swiglu(gate_up.len(), ff, rows, out.len())?;
        for (gu, o) in gate_up
            .chunks_exact(2 * ff)
            .zip(out.chunks_exact_mut(ff))
            .take(rows)
        {
            o.copy_from_slice(&gu[..ff]);
            gelu(o, true);
            for (v, u) in o.iter_mut().zip(&gu[ff..]) {
                *v *= u;
            }
        }
        Ok(())
    }

    fn swiglu(
        &self,
        gate_up: &Vec<f32>,
        ff: usize,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_swiglu(gate_up.len(), ff, rows, out.len())?;
        for (gu, o) in gate_up
            .chunks_exact(2 * ff)
            .zip(out.chunks_exact_mut(ff))
            .take(rows)
        {
            silu_mul(&gu[..ff], &gu[ff..], o);
        }
        Ok(())
    }

    fn layer_norm(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        bias: &Vec<f32>,
        eps: f32,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_layer_norm(
            "layer_norm",
            x.len(),
            weight.len(),
            bias.len(),
            rows,
            out.len(),
        )?;
        let d = weight.len();
        for (xr, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)).take(rows) {
            layer_norm(xr, weight, bias, eps, o);
        }
        Ok(())
    }

    fn add_layer_norm(
        &self,
        x: &mut Vec<f32>,
        y: &Vec<f32>,
        weight: &Vec<f32>,
        bias: &Vec<f32>,
        eps: f32,
        rows: usize,
    ) -> Result<(), BackendError> {
        check_layer_norm(
            "add_layer_norm",
            x.len(),
            weight.len(),
            bias.len(),
            rows,
            y.len(),
        )?;
        let d = weight.len();
        let mut sum = vec![0.0; d];
        for (xr, yr) in x.chunks_exact_mut(d).zip(y.chunks_exact(d)).take(rows) {
            for ((s, a), b) in sum.iter_mut().zip(xr.iter()).zip(yr) {
                *s = a + b;
            }
            layer_norm(&sum, weight, bias, eps, xr);
        }
        Ok(())
    }

    fn bias_add(&self, x: &mut Vec<f32>, bias: &Vec<f32>, rows: usize) -> Result<(), BackendError> {
        check_bias_add(x.len(), bias.len(), rows)?;
        for row in x.chunks_exact_mut(bias.len()).take(rows) {
            add_in_place(row, bias);
        }
        Ok(())
    }

    fn gelu(&self, x: &mut Vec<f32>, n: usize, tanh: bool) -> Result<(), BackendError> {
        check_rows("gelu", 1, n, &[x.len()])?;
        gelu(&mut x[..n], tanh);
        Ok(())
    }

    fn im2col(
        &self,
        x: &Vec<f32>,
        conv: Conv1d,
        batch: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_im2col(x.len(), conv, batch, out.len())?;
        conv::im2col(x, conv, batch, out);
        Ok(())
    }

    fn im2col_2d(
        &self,
        x: &Vec<f32>,
        conv: Conv2d,
        batch: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_im2col_2d(x.len(), conv, batch, out.len())?;
        conv::im2col_2d(x, conv, batch, out);
        Ok(())
    }

    fn clamp(
        &self,
        x: &mut Vec<f32>,
        rows: usize,
        row_len: usize,
        cols: std::ops::Range<usize>,
        [low, high]: [f32; 2],
    ) -> Result<(), BackendError> {
        check_rows("clamp", rows, row_len.max(cols.end), &[x.len()])?;
        for row in x.chunks_exact_mut(row_len.max(1)).take(rows) {
            let values = row[cols.clone()].iter_mut();
            values.for_each(|v| *v = v.max(low).min(high));
        }
        Ok(())
    }

    fn scale_columns(
        &self,
        x: &mut Vec<f32>,
        w: &Vec<f32>,
        rows: usize,
    ) -> Result<(), BackendError> {
        check_rows("scale_columns", rows, w.len(), &[x.len()])?;
        for row in x.chunks_exact_mut(w.len().max(1)).take(rows) {
            row.iter_mut().zip(w).for_each(|(v, w)| *v *= w);
        }
        Ok(())
    }

    fn mean_rows(
        &self,
        x: &Vec<f32>,
        row_len: usize,
        group: usize,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_rows("mean_rows", rows * group, row_len, &[x.len()])?;
        check_rows("mean_rows", rows, row_len, &[out.len()])?;
        let squares = x.chunks_exact((group * row_len).max(1));
        for (square, mean) in squares.zip(out.chunks_exact_mut(row_len.max(1))).take(rows) {
            mean.fill(0.0);
            for row in square.chunks_exact(row_len) {
                mean.iter_mut().zip(row).for_each(|(m, v)| *m += v);
            }
            mean.iter_mut().for_each(|m| *m /= group as f32);
        }
        Ok(())
    }

    fn scatter_rows(
        &self,
        src: &Vec<f32>,
        row_len: usize,
        rows: &HostIndices,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_scatter(src.len(), row_len, rows.count(), rows.limit(), out.len())?;
        for (i, &r) in rows.values().iter().enumerate() {
            let r = r as usize;
            out[r * row_len..(r + 1) * row_len]
                .copy_from_slice(&src[i * row_len..(i + 1) * row_len]);
        }
        Ok(())
    }

    fn softcap(&self, x: &mut Vec<f32>, n: usize, cap: f32) -> Result<(), BackendError> {
        check_rows("softcap", 1, n, &[x.len()])?;
        if cap > 0.0 {
            x[..n].iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
        }
        Ok(())
    }

    fn mix_rows(
        &self,
        srcs: &[&Vec<f32>],
        coefs: &Vec<f32>,
        mix: RowMix,
        base: Option<&Vec<f32>>,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        let mut lens = [0; attunellm_core::MAX_MIX];
        for (l, s) in lens.iter_mut().zip(srcs) {
            *l = s.len();
        }
        let lens = &lens[..srcs.len().min(attunellm_core::MAX_MIX)];
        if srcs.len() > attunellm_core::MAX_MIX {
            return check_mix_rows(&[0; attunellm_core::MAX_MIX + 1], 0, mix, None, 0);
        }
        check_mix_rows(lens, coefs.len(), mix, base.map(Vec::len), out.len())?;
        let w = mix.width;
        for r in 0..mix.rows {
            let c = &coefs[r * mix.stride + mix.at..][..srcs.len()];
            for i in 0..w {
                let mut v = base.map_or(0.0, |b| b[r * w + i]);
                for (s, &cj) in srcs.iter().zip(c) {
                    v += (cj + mix.add) * s[r * w + i];
                }
                out[r * w + i] = v;
            }
        }
        Ok(())
    }

    fn match_magnitude(
        &self,
        x: &mut Vec<f32>,
        target: &Vec<f32>,
        rows: usize,
        width: usize,
        floor: f32,
    ) -> Result<(), BackendError> {
        check_rows("match_magnitude", rows, width, &[x.len(), target.len()])?;
        let mean_square = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>() / width as f32;
        for (xr, tr) in x
            .chunks_exact_mut(width)
            .zip(target.chunks_exact(width))
            .take(rows)
        {
            let scale = mean_square(tr).sqrt() / mean_square(xr).max(floor).sqrt();
            xr.iter_mut().for_each(|a| *a *= scale);
        }
        Ok(())
    }

    fn gaussian_topk(
        &self,
        x: &mut Vec<f32>,
        rows: usize,
        cols: usize,
        stride: usize,
        multiplier: f32,
    ) -> Result<(), BackendError> {
        if cols > stride || cols == 0 {
            return Err(BackendError::Shape {
                op: "gaussian_topk",
                detail: format!("{cols} values in rows of {stride}"),
            });
        }
        check_rows("gaussian_topk", rows, stride, &[x.len()])?;
        for row in x.chunks_exact_mut(stride).take(rows) {
            let v = &mut row[..cols];
            let mean = v.iter().sum::<f32>() / cols as f32;
            let var = v.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / cols as f32;
            let cutoff = mean + var.sqrt() * multiplier;
            v.iter_mut().for_each(|a| *a = (*a - cutoff).max(0.0));
        }
        Ok(())
    }

    fn mul(&self, x: &mut Vec<f32>, y: &Vec<f32>, n: usize) -> Result<(), BackendError> {
        check_rows("mul", 1, n, &[x.len(), y.len()])?;
        x[..n].iter_mut().zip(&y[..n]).for_each(|(a, b)| *a *= b);
        Ok(())
    }

    fn scale(&self, x: &mut Vec<f32>, n: usize, factor: f32) -> Result<(), BackendError> {
        check_rows("scale", 1, n, &[x.len()])?;
        x[..n].iter_mut().for_each(|a| *a *= factor);
        Ok(())
    }

    fn activate(&self, x: &mut Vec<f32>, n: usize, act: Activation) -> Result<(), BackendError> {
        check_rows("activate", 1, n, &[x.len()])?;
        conformer::activate(&mut x[..n], act);
        Ok(())
    }

    fn depthwise_conv1d(
        &self,
        x: &Vec<f32>,
        w: &Vec<f32>,
        bias: &Vec<f32>,
        rows: usize,
        channels: usize,
        kernel: usize,
        bounds: &HostIndices,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_depthwise_conv1d(
            x.len(),
            w.len(),
            bias.len(),
            rows,
            channels,
            kernel,
            out.len(),
        )?;
        check_bounds("depthwise_conv1d", bounds.count(), bounds.limit(), rows)?;
        conformer::depthwise_conv1d(
            x,
            w,
            bias,
            channels,
            kernel,
            bounds.values(),
            &mut out[..rows * channels],
        );
        Ok(())
    }

    fn soften(
        &self,
        x: &mut Vec<f32>,
        vocab: usize,
        rows: usize,
        temperature: f32,
        draws: &Vec<f32>,
        picks: &mut HostIndices,
        entropy: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        let each = [draws.len(), entropy.len(), picks.capacity()];
        check_soften(x.len(), vocab, rows, temperature, each)?;
        let mut all = Vec::with_capacity(2 * rows);
        for (r, row) in x.chunks_exact_mut(vocab).take(rows).enumerate() {
            let (best, drawn, e) = soften::soften(row, temperature, draws[r]);
            all.extend([best, drawn]);
            entropy[r] = e;
        }
        self.write_indices(&all, vocab as u32, picks)
    }

    fn mix_table(
        &self,
        x: &Vec<f32>,
        table: &Vec<f32>,
        row_len: usize,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        let tokens = check_mix_table(x.len(), table.len(), row_len, rows, out.len())?;
        let each = x.chunks_exact(tokens).zip(out.chunks_exact_mut(row_len));
        for (x, out) in each.take(rows) {
            soften::mix_table(x, table, out);
        }
        Ok(())
    }

    fn cumulative_norm(
        &self,
        x: &mut Vec<f32>,
        w: &Vec<f32>,
        rows: usize,
        row_len: usize,
        eps: f32,
        stats: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_cumulative_norm(x.len(), w.len(), rows, row_len, stats.len())?;
        conformer::cumulative_norm(&mut x[..rows * row_len], w, row_len, eps);
        Ok(())
    }

    fn depthwise_conv2d(
        &self,
        x: &Vec<f32>,
        w: &Vec<f32>,
        bias: &Vec<f32>,
        conv: Conv2d,
        batch: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_depthwise_conv2d(x.len(), w.len(), bias.len(), conv, batch, out.len())?;
        conformer::depthwise_conv2d(x, w, bias, conv, batch, out);
        Ok(())
    }

    fn channel_norm(
        &self,
        x: &Vec<f32>,
        rows: usize,
        channels: usize,
        weight: &Vec<f32>,
        bias: &Vec<f32>,
        eps: f32,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_channel_norm(x.len(), rows, channels, weight.len(), bias.len(), out.len())?;
        let n = rows * channels;
        conformer::channel_norm(&x[..n], channels, weight, bias, eps, &mut out[..n]);
        Ok(())
    }

    fn grouped_conv1d(
        &self,
        x: &Vec<f32>,
        w: &Vec<f32>,
        bias: &Vec<f32>,
        rows: usize,
        channels: usize,
        groups: usize,
        kernel: usize,
        bounds: &HostIndices,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_grouped_conv1d(
            x.len(),
            w.len(),
            bias.len(),
            rows,
            channels,
            groups,
            kernel,
            out.len(),
        )?;
        check_bounds("grouped_conv1d", bounds.count(), bounds.limit(), rows)?;
        let n = rows * channels;
        conformer::grouped_conv1d(
            &x[..n],
            w,
            bias,
            channels,
            groups,
            kernel,
            bounds.values(),
            &mut out[..n],
        );
        Ok(())
    }

    fn lstm_cell(
        &self,
        gates: &Vec<f32>,
        rows: usize,
        hidden: usize,
        c: &mut Vec<f32>,
        h: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_lstm_cell(gates.len(), c.len(), h.len(), rows, hidden)?;
        conformer::lstm_cell(
            &gates[..rows * 4 * hidden],
            hidden,
            &mut c[..rows * hidden],
            &mut h[..rows * hidden],
        );
        Ok(())
    }

    fn rel_pos_attention(
        &self,
        qkv: &Vec<f32>,
        p: &Vec<f32>,
        u: &Vec<f32>,
        v: &Vec<f32>,
        shape: RelPosAttention,
        bounds: &HostIndices,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_rel_pos_attention(qkv.len(), p.len(), u.len(), v.len(), shape, out.len())?;
        check_bounds(
            "rel_pos_attention",
            bounds.count(),
            bounds.limit(),
            shape.rows,
        )?;
        let b = bounds.values();
        // Every window must fit the position table: |i − j| ≤ centre.
        if b.chunks_exact(2)
            .any(|w| (w[1] - w[0]) as usize > shape.centre() + 1)
        {
            return Err(BackendError::Shape {
                op: "rel_pos_attention",
                detail: format!(
                    "a window longer than the table's {} distances",
                    shape.centre() + 1
                ),
            });
        }
        conformer::rel_pos_attention(qkv, p, u, v, shape, b, out);
        Ok(())
    }

    fn sigmoid_mul(&self, x: &mut Vec<f32>, gate: &Vec<f32>, n: usize) -> Result<(), BackendError> {
        check_sigmoid_mul(x.len(), gate.len(), n)?;
        deltanet::sigmoid_mul(&mut x[..n], &gate[..n]);
        Ok(())
    }

    fn conv1d_silu(
        &self,
        input: &Vec<f32>,
        net: DeltaNet,
        weight: &Vec<f32>,
        spans: &HostIndices,
        rows: usize,
        state: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        let spans = spans.values();
        let slots = check_conv1d(net, input.len(), weight.len(), state.len(), rows, out.len())?;
        check_spans("conv1d_silu", spans, slots, rows)?;
        deltanet::conv1d_silu(input, net, weight, spans, state, out);
        Ok(())
    }

    fn rg_lru(
        &self,
        x: &Vec<f32>,
        lru: RgLru,
        w: RgLruWeights<'_, Vec<f32>>,
        spans: &HostIndices,
        rows: usize,
        conv_state: &mut Vec<f32>,
        state: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        let weights = [w.conv, w.conv_bias, w.gates, w.gate_bias, w.decay].map(Vec::len);
        let (own, states) = ([x.len(), out.len()], [conv_state.len(), state.len()]);
        let slots = check_rg_lru(lru, rows, own, weights, states, scratch.len())?;
        check_spans("rg_lru", spans.values(), slots, rows)?;
        griffin::rg_lru(x, lru, w, spans.values(), [conv_state, state], out);
        Ok(())
    }

    fn gated_delta_rule(
        &self,
        conv: &Vec<f32>,
        input: &Vec<f32>,
        net: DeltaNet,
        a_log: &Vec<f32>,
        dt_bias: &Vec<f32>,
        spans: &HostIndices,
        rows: usize,
        state: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        let spans = spans.values();
        check_delta_rule(
            net,
            conv.len(),
            input.len(),
            a_log.len(),
            dt_bias.len(),
            rows,
            out.len(),
        )?;
        let slots = state.len() / net.recurrent_state();
        check_spans("gated_delta_rule", spans, slots, rows)?;
        deltanet::gated_delta_rule(conv, input, net, a_log, dt_bias, spans, state, out);
        Ok(())
    }

    fn gated_rms_norm(
        &self,
        x: &Vec<f32>,
        input: &Vec<f32>,
        net: DeltaNet,
        weight: &Vec<f32>,
        eps: f32,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_gated_rms_norm(net, x.len(), input.len(), weight.len(), rows, out.len())?;
        deltanet::gated_rms_norm(x, input, net, weight, eps, rows, out);
        Ok(())
    }

    fn stream_norm(
        &self,
        x: &Vec<f32>,
        s: Streams,
        weight: &Vec<f32>,
        eps: f32,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_stream_norm(s, rows, weight.len(), &[x.len(), out.len()])?;
        streams::stream_norm(x, s, weight, eps, rows, out);
        Ok(())
    }

    fn add_streams(
        &self,
        x: &mut Vec<f32>,
        y: &Vec<f32>,
        gains: &Vec<f32>,
        at: usize,
        stride: usize,
        s: Streams,
        rows: usize,
    ) -> Result<(), BackendError> {
        check_add_streams(s, rows, [x.len(), y.len(), gains.len()], [at, stride])?;
        streams::add_streams(x, y, gains, [at, stride], s, rows);
        Ok(())
    }

    fn stream_rank(
        &self,
        low: &Vec<f32>,
        rank: usize,
        stride: usize,
        count: usize,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_stream_rank([rank, stride], rows, low.len(), out.len())?;
        streams::stream_rank(low, [rank, stride], count, rows, out);
        Ok(())
    }

    fn mix_streams(
        &self,
        gate: &Vec<f32>,
        x: &Vec<f32>,
        s: Streams,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_mix_streams(s, rows, [gate.len(), x.len(), out.len()])?;
        streams::mix_streams(gate, x, s, rows, out);
        Ok(())
    }

    fn gate_streams(
        &self,
        key: &Vec<f32>,
        query: &Vec<f32>,
        value: &Vec<f32>,
        s: Streams,
        rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_gate_streams(s, rows, [key.len(), query.len(), value.len(), out.len()])?;
        streams::gate_streams(key, query, value, s, rows, out);
        Ok(())
    }

    fn add_causal_conv1d(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        conv: CausalConv,
        spans: &HostIndices,
        rows: usize,
        state: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        let lens = [x.len(), weight.len(), state.len(), out.len()];
        let slots = check_causal_conv1d(conv, rows, lens)?;
        check_spans("add_causal_conv1d", spans.values(), slots, rows)?;
        streams::add_causal_conv1d(x, weight, conv, spans.values(), state, out);
        Ok(())
    }

    fn index_keys(
        &self,
        qk: &Vec<f32>,
        index: &BlockIndex,
        weight: &Vec<f32>,
        eps: f32,
        theta: f32,
        positions: &HostIndices,
        touches: &HostIndices,
        entries: &HostIndices,
        sums: &mut Vec<f32>,
        cache: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_index_keys(
            index,
            qk.len(),
            weight.len(),
            positions.count(),
            touches.values(),
            (entries.count(), entries.limit()),
            sums.len(),
            cache.len(),
        )?;
        blocks::index_keys(
            qk,
            index,
            &weight[..index.dim],
            eps,
            theta,
            positions.values(),
            touches.values(),
            entries.values(),
            sums,
            cache,
        );
        Ok(())
    }

    fn pick_blocks(
        &self,
        qk: &Vec<f32>,
        index: &BlockIndex,
        weight: &Vec<f32>,
        eps: f32,
        theta: f32,
        positions: &HostIndices,
        cache: &Vec<f32>,
        p: &PagedAttention,
        page_table: &HostIndices,
        seq_lens: &HostIndices,
        tiles: &HostIndices,
        scores: &mut Vec<f32>,
        table: &mut HostIndices,
        lens: &mut HostIndices,
    ) -> Result<(), BackendError> {
        let limits = check_pick_blocks(
            index,
            p,
            [qk.len(), weight.len(), cache.len(), scores.len()],
            positions,
            page_table,
            seq_lens,
            tiles,
            [table.capacity(), lens.capacity()],
        )?;
        let (mut own, mut own_lens) = (Vec::new(), Vec::new());
        blocks::pick_blocks(
            qk,
            index,
            &weight[..index.dim],
            eps,
            theta,
            positions.values(),
            cache,
            p,
            page_table.values(),
            seq_lens.values(),
            &mut own,
            &mut own_lens,
        );
        table.set(&own, limits[0]);
        lens.set(&own_lens, limits[1]);
        Ok(())
    }

    fn add_in_place(&self, x: &mut Vec<f32>, y: &Vec<f32>, n: usize) -> Result<(), BackendError> {
        check_rows("add_in_place", 1, n, &[x.len(), y.len()])?;
        add_in_place(&mut x[..n], &y[..n]);
        Ok(())
    }

    fn write_kv(
        &self,
        k: &Vec<f32>,
        v: &Vec<f32>,
        kv_dim: usize,
        slots: &HostIndices,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        cache_dtype: Dtype,
    ) -> Result<(), BackendError> {
        if cache_dtype.has_codes() {
            return Err(BackendError::Shape {
                op: "write_kv",
                detail: "an int8 cache is written by heads: rope_write_kv".to_string(),
            });
        }
        check_write_kv(
            k.len(),
            v.len(),
            kv_dim,
            slots.count(),
            slots.limit(),
            k_cache.len(),
            v_cache.len(),
        )?;
        batch::write_kv(k, v, kv_dim, slots.values(), k_cache, v_cache);
        if cache_dtype == Dtype::F16 {
            for &slot in slots.values() {
                let at = slot as usize * kv_dim..(slot as usize + 1) * kv_dim;
                for x in k_cache[at.clone()].iter_mut().chain(&mut v_cache[at]) {
                    *x = round_to_f16(*x);
                }
            }
        }
        Ok(())
    }

    fn paged_attention(
        &self,
        q: &Vec<f32>,
        k_cache: &Vec<f32>,
        v_cache: &Vec<f32>,
        p: &PagedAttention,
        page_table: &HostIndices,
        seq_lens: &HostIndices,
        tiles: &HostIndices,
        scores: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        let rows = p.rows(seq_lens.count())?;
        check_paged_attention(
            q.len(),
            k_cache.len(),
            v_cache.len(),
            p,
            page_table.count(),
            page_table.limit(),
            rows,
            seq_lens.limit(),
            tiles.count(),
            tiles.limit(),
            scores.len(),
            out.len(),
        )?;
        // The CPU has one implementation, the reference, for every kernel. It
        // keeps a score per position, which another kernel's scratch may not
        // have room for; then it works in a buffer of its own.
        let need = PagedAttention {
            kernel: AttentionKernel::Reference,
            ..*p
        }
        .scratch(rows)
        .unwrap_or(usize::MAX);
        let mut own = Vec::new();
        let scratch = if scores.len() >= need {
            scores
        } else {
            own.resize(need, 0.0);
            &mut own
        };
        // A kernel of tiles gives the rows in them and leaves the others.
        let q_dim = p.n_heads * p.head_dim;
        let tiled = p.kernel.takes_tiles().then(|| tiles.values());
        let (lens, starts) = seq_lens.values().split_at(rows);
        let all = [0, rows as u32];
        for tile in tiled.unwrap_or(&all).chunks_exact(2) {
            let first = (tile[0] as usize).min(rows);
            let end = (first + tile[1] as usize).min(rows);
            batch::paged_attention(
                &q[first * q_dim..],
                k_cache,
                v_cache,
                p,
                &page_table.values()[first * p.max_pages..],
                &lens[first..end],
                p.rules.ranged.then(|| &starts[first..end]),
                scratch,
                &mut out[first * q_dim..],
            );
        }
        Ok(())
    }

    fn argmax_rows(
        &self,
        logits: &Vec<f32>,
        vocab: usize,
        rows: usize,
        out: &mut HostIndices,
    ) -> Result<(), BackendError> {
        let limit = check_argmax(logits.len(), vocab, rows, out.capacity())?;
        batch::argmax_rows(logits, vocab, rows, out.write(rows, limit));
        Ok(())
    }

    fn rank_rows(
        &self,
        logits: &mut Vec<f32>,
        vocab: usize,
        plan: &RankPlan,
        out: &mut Ranked,
    ) -> Result<(), BackendError> {
        check_rank(logits.len(), vocab, plan)?;
        for e in &plan.edits {
            let x = &mut logits[e.at as usize];
            *x = e.apply(*x);
        }
        out.resize(plan.asks.len());
        for (r, ask) in plan.asks.iter().enumerate() {
            out.heads[r] = rank_row(
                &logits[r * vocab..][..vocab],
                ask.sharpness,
                plan.mask(r, vocab),
                &mut out.lists[r * LISTED..][..LISTED],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rope::rope;

    #[test]
    fn upload_download_and_indices_round_trip() {
        let b = CpuBackend;
        let buf = b.upload(&[1.0, 2.0, 3.0]).unwrap();
        let mut out = [0.0; 2];
        b.download(&buf, &mut out).unwrap();
        assert_eq!(out, [1.0, 2.0]);
        let mut ids = b.alloc_indices(4).unwrap();
        b.write_indices(&[3, 1], 5, &mut ids).unwrap();
        let mut back = [0; 2];
        b.read_indices(&ids, &mut back).unwrap();
        assert_eq!(back, [3, 1]);
        assert!(b.write_indices(&[5], 5, &mut ids).is_err());
    }

    #[test]
    fn operations_use_only_the_rows_in_use() {
        let b = CpuBackend;
        let w = b.upload(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let x = b.upload(&[1.0, 0.0, -1.0, 7.0, 7.0, 7.0]).unwrap();
        let mut out = b.alloc(4).unwrap();
        b.matmul(&w, &x, 1, 3, &mut out).unwrap();
        assert_eq!(out, [-2.0, -2.0, 0.0, 0.0]);
        let mut y = b.upload(&[1.0, 2.0, 3.0]).unwrap();
        b.add_in_place(&mut y, &out, 2).unwrap();
        assert_eq!(y, [-1.0, 0.0, 3.0]);
    }

    #[test]
    fn a_wrong_size_or_stray_index_is_an_error_not_a_panic() {
        let b = CpuBackend;
        let (w, x) = (b.alloc(5).unwrap(), b.alloc(3).unwrap());
        let mut out = b.alloc(2).unwrap();
        assert!(matches!(
            b.matmul(&w, &x, 1, 3, &mut out),
            Err(BackendError::Shape { op: "matmul", .. })
        ));
        let table = b.alloc(6).unwrap();
        let mut ids = b.alloc_indices(2).unwrap();
        b.write_indices(&[3], 4, &mut ids).unwrap(); // valid for limit 4, but the table has 3 rows
        assert!(b.gather_rows(&table, 2, &ids, &mut out).is_err());
    }

    #[test]
    fn f16_storage_rounds_uploads_and_kv_writes() {
        let b = CpuBackend;
        let third = 1.0f32 / 3.0;
        assert_eq!(b.upload_as(&[third], Dtype::F32).unwrap(), vec![third]);
        assert_eq!(
            b.upload_as(&[third], Dtype::F16).unwrap(),
            vec![round_to_f16(third)]
        );
        let (k, v) = (vec![third; 2], vec![-third; 2]);
        let mut slots = b.alloc_indices(1).unwrap();
        b.write_indices(&[1], 2, &mut slots).unwrap();
        let (mut kc, mut vc) = (vec![0.0; 4], vec![0.0; 4]);
        b.write_kv(&k, &v, 2, &slots, &mut kc, &mut vc, Dtype::F16)
            .unwrap();
        let r = round_to_f16(third);
        assert_eq!((kc, vc), (vec![0.0, 0.0, r, r], vec![0.0, 0.0, -r, -r]));
    }

    /// Gemma 3n's ops by hand: two rows of two values.
    #[test]
    fn mix_rows_match_magnitude_and_gaussian_topk() {
        use attunellm_core::RowMix;
        let b = CpuBackend;
        let (s0, s1) = (vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]);
        // Row 0's coefficients at 1 and 2 of [9, 0.5, 2, 9], row 1's [9, 1, -1, 9]; plus 1.
        let coefs = vec![9.0, 0.5, 2.0, 9.0, 9.0, 1.0, -1.0, 9.0];
        let mix = RowMix {
            rows: 2,
            width: 2,
            stride: 4,
            at: 1,
            add: 1.0,
        };
        let mut out = vec![0.0; 4];
        b.mix_rows(&[&s0, &s1], &coefs, mix, Some(&s1), &mut out)
            .unwrap();
        // 10 + 1.5·1 + 3·10, 20 + 1.5·2 + 3·20; 30 + 2·3 + 0·30, 40 + 2·4 + 0·40.
        assert_eq!(out, [41.5, 83.0, 36.0, 48.0]);
        assert!(
            b.mix_rows(&[&s0, &s1], &coefs, RowMix { at: 3, ..mix }, None, &mut out)
                .is_err()
        );

        let mut x = vec![3.0, 4.0, 0.0, 0.0];
        let target = vec![1.0, 1.0, 2.0, 2.0];
        b.match_magnitude(&mut x, &target, 2, 2, 1e-5).unwrap();
        // Row 0: rms 3.54 to 1; row 1: zero stays zero.
        let r = (12.5f32).sqrt();
        assert!((x[0] - 3.0 / r).abs() < 1e-6 && (x[1] - 4.0 / r).abs() < 1e-6);
        assert_eq!(&x[2..], [0.0, 0.0]);

        // Rows of 4, the first 3 values: mean 2, std sqrt(2/3).
        let mut g = vec![1.0, 2.0, 3.0, 7.0, 1.0, 2.0, 3.0, 7.0];
        b.gaussian_topk(&mut g, 2, 3, 4, 1.0).unwrap();
        let cut = 2.0 + (2.0f32 / 3.0).sqrt();
        assert_eq!(&g[..2], [0.0, 0.0]);
        assert!((g[2] - (3.0 - cut)).abs() < 1e-6 && g[3] == 7.0);
    }

    #[test]
    fn rope_write_kv_is_the_three_ops_it_replaces() {
        let l = QkvLayout {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
        };
        let rows = 3;
        let qkv: Vec<f32> = (0..rows * l.width())
            .map(|i| ((i * 37) % 23) as f32 * 0.1 - 1.0)
            .collect();
        let positions = [5u32, 0, 17];
        let slots = [7u32, 2, 4];
        let b = CpuBackend;
        let mut pos = b.alloc_indices(rows).unwrap();
        b.write_indices(&positions, 64, &mut pos).unwrap();
        let mut sl = b.alloc_indices(rows).unwrap();
        b.write_indices(&slots, 8, &mut sl).unwrap();
        for dtype in [Dtype::F32, Dtype::F16] {
            // The old way: split, rope each, write.
            let (qd, kvd) = (l.q_dim(), l.kv_dim());
            let pick = |from: usize, n: usize| -> Vec<f32> {
                qkv.chunks_exact(l.width())
                    .flat_map(|r| r[from..from + n].to_vec())
                    .collect()
            };
            let (mut q, mut k, v) = (pick(0, qd), pick(qd, kvd), pick(qd + kvd, kvd));
            b.rope(&mut q, l.n_heads, 8, &pos, 1e4).unwrap();
            b.rope(&mut k, l.n_kv_heads, 8, &pos, 1e4).unwrap();
            let (mut kc, mut vc) = (vec![0.0; 8 * kvd], vec![0.0; 8 * kvd]);
            b.write_kv(&k, &v, kvd, &sl, &mut kc, &mut vc, dtype)
                .unwrap();
            // The fused way.
            let mut q2 = vec![0.0; rows * qd];
            let (mut kc2, mut vc2) = (vec![0.0; 8 * kvd], vec![0.0; 8 * kvd]);
            b.rope_write_kv(
                &qkv,
                l,
                QkvPrep::none(),
                &pos,
                1e4,
                &sl,
                &mut q2,
                &mut kc2,
                &mut vc2,
                dtype,
            )
            .unwrap();
            assert_eq!((q2, kc2, vc2), (q, kc, vc), "{dtype:?}");
        }
        let mut short = vec![0.0; 1];
        let (mut kc, mut vc) = (vec![0.0; 8 * 16], vec![0.0; 8 * 16]);
        assert!(
            b.rope_write_kv(
                &qkv,
                l,
                QkvPrep::none(),
                &pos,
                1e4,
                &sl,
                &mut short,
                &mut kc,
                &mut vc,
                Dtype::F32
            )
            .is_err()
        );
    }

    #[test]
    fn rope_write_kv_adds_the_bias_and_norms_each_head_first() {
        let l = QkvLayout {
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
        };
        let qkv: Vec<f32> = (0..l.width()).map(|i| i as f32 * 0.5 - 2.0).collect();
        let bias: Vec<f32> = (0..l.width()).map(|i| (i % 3) as f32 - 1.0).collect();
        let (qn, kn) = (vec![1.0, 2.0, 0.5, 1.5], vec![0.25, 1.0, 1.0, 3.0]);
        let b = CpuBackend;
        let mut pos = b.alloc_indices(1).unwrap();
        b.write_indices(&[3], 8, &mut pos).unwrap();
        let mut sl = b.alloc_indices(1).unwrap();
        b.write_indices(&[1], 2, &mut sl).unwrap();
        let mut q = vec![0.0; l.q_dim()];
        let (mut kc, mut vc) = (vec![0.0; 2 * l.kv_dim()], vec![0.0; 2 * l.kv_dim()]);
        let prep = QkvPrep {
            bias: Some(&bias),
            q_norm: Some(&qn),
            k_norm: Some(&kn),
            norm_eps: 1e-6,
            rotary_dim: 0,
            ..QkvPrep::none()
        };
        b.rope_write_kv(
            &qkv,
            l,
            prep,
            &pos,
            1e4,
            &sl,
            &mut q,
            &mut kc,
            &mut vc,
            Dtype::F32,
        )
        .unwrap();
        // By hand: bias, then a norm per head, then rope.
        let x: Vec<f32> = qkv.iter().zip(&bias).map(|(a, b)| a + b).collect();
        let normed = |h: &[f32], w: &[f32]| -> Vec<f32> {
            let mut o = vec![0.0; 4];
            rms_norm(h, w, 1e-6, &mut o);
            o
        };
        let mut want_q: Vec<f32> = [normed(&x[0..4], &qn), normed(&x[4..8], &qn)].concat();
        rope(&mut want_q, 2, 4, 3, 1e4);
        let mut want_k = normed(&x[8..12], &kn);
        rope(&mut want_k, 1, 4, 3, 1e4);
        assert_eq!(q, want_q);
        assert_eq!(kc[4..8], want_k[..]);
        assert_eq!(vc[4..8], x[12..16]); // values: the bias only
        // A norm for queries without one for keys is refused.
        let half = QkvPrep {
            bias: None,
            q_norm: Some(&qn),
            k_norm: None,
            norm_eps: 1e-6,
            rotary_dim: 0,
            ..QkvPrep::none()
        };
        assert!(
            b.rope_write_kv(
                &qkv,
                l,
                half,
                &pos,
                1e4,
                &sl,
                &mut q,
                &mut kc,
                &mut vc,
                Dtype::F32
            )
            .is_err()
        );
    }

    #[test]
    fn geglu_is_gelu_tanh_of_the_gate_times_the_up() {
        let (ff, rows) = (3, 2);
        let gate_up = vec![
            0.5, -1.0, 2.0, 3.0, 1.0, -2.0, 0.0, 1.5, -0.3, 4.0, 2.0, 1.0,
        ];
        let mut out = vec![0.0; rows * ff];
        CpuBackend.geglu(&gate_up, ff, rows, &mut out).unwrap();
        for r in 0..rows {
            for i in 0..ff {
                let mut g = [gate_up[r * 2 * ff + i]];
                gelu(&mut g, true);
                assert_eq!(out[r * ff + i], g[0] * gate_up[r * 2 * ff + ff + i]);
            }
        }
        // gelu_tanh(0.5) = 0.345714...
        assert!((out[0] / 3.0 - 0.345_714).abs() < 1e-5);
    }

    #[test]
    fn swiglu_is_silu_of_the_gate_times_the_up() {
        let (ff, rows) = (5, 3);
        let gu: Vec<f32> = (0..rows * 2 * ff).map(|i| i as f32 * 0.3 - 4.0).collect();
        let mut out = vec![0.0; rows * ff];
        CpuBackend.swiglu(&gu, ff, rows, &mut out).unwrap();
        for r in 0..rows {
            for i in 0..ff {
                let (g, u) = (gu[r * 2 * ff + i], gu[r * 2 * ff + ff + i]);
                assert_eq!(out[r * ff + i], g / (1.0 + (-g).exp()) * u);
            }
        }
        assert!(CpuBackend.swiglu(&gu, ff, rows + 1, &mut out).is_err());
    }

    #[test]
    fn add_rms_norm_is_the_add_then_the_norm() {
        let b = CpuBackend;
        let (mut x, y, w) = (
            vec![1.0, 2.0, 3.0, 4.0],
            vec![2.0, 2.0, 0.0, 0.0],
            vec![1.0, 1.0],
        );
        let mut out = vec![0.0; 4];
        b.add_rms_norm(&mut x, &y, &w, 0.0, 2, &mut out).unwrap();
        assert_eq!(x, vec![3.0, 4.0, 3.0, 4.0]);
        let expected = 3.0 / (12.5f32).sqrt();
        assert!((out[0] - expected).abs() < 1e-6 && (out[2] - expected).abs() < 1e-6);
    }

    #[test]
    fn argmax_rows_writes_indices_below_the_vocab() {
        let b = CpuBackend;
        let logits = b.upload(&[0.0, 5.0, 1.0, 9.0, 0.0, 0.0]).unwrap();
        let mut ids = b.alloc_indices(2).unwrap();
        b.argmax_rows(&logits, 3, 2, &mut ids).unwrap();
        assert_eq!((ids.values(), ids.limit()), (&[1u32, 0][..], 3));
    }
}
