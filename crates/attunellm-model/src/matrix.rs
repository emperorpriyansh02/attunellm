//! Weight matrices for every model, whatever form the checkpoint stores
//! them in: values, or a quantized checkpoint's matrices (AWQ, GPTQ, FP8,
//! GGUF's blocks) kept as they are for the backend's matmul to read. A model
//! names its matrices; `load_matrix` reads each, `upload_matrix` puts it on
//! the device, so no model has code of its own for any format.

use attunellm_core::{
    Backend, BackendError, Dtype, QuantCode, QuantMatrix, RawTensor, WeightSource,
};
use attunellm_quant::DequantRegistry;

use crate::error::ModelError;
use crate::stored::stored;
use crate::weights::tensor;

/// A weight matrix as loaded: values, or a quantized checkpoint's codes
/// with their scales and zeros, uploaded as they are.
#[derive(Clone, Debug, PartialEq)]
pub enum Matrix {
    Dense(Vec<f32>),
    Quantized(QuantMatrix),
}

impl Matrix {
    /// The values (a quantized matrix's dequantized).
    pub fn into_dense(self) -> Vec<f32> {
        match self {
            Matrix::Dense(v) => v,
            Matrix::Quantized(q) => q.dequantize(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Matrix::Dense(v) => v.len(),
            Matrix::Quantized(q) => q.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether `next`'s rows can follow this one's in one matrix as they are.
    pub(crate) fn joins(&self, next: &Matrix) -> bool {
        match (self, next) {
            (Matrix::Dense(_), Matrix::Dense(_)) => true,
            (Matrix::Quantized(a), Matrix::Quantized(b)) => a.joins(b),
            _ => false,
        }
    }
}

/// How a checkpoint stores its weight matrices, from its `config.json`'s
/// `quantization_config`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CheckpointQuant {
    /// Values (f32, f16, bf16), or a GGUF file's own tensor types.
    #[default]
    None,
    /// AWQ, GEMM packing: `bits` per weight, a scale and zero per `group`
    /// inputs of each output.
    Awq { bits: usize, group: usize },
    /// GPTQ: `bits` per weight, a scale and zero per `group` inputs (or per
    /// `g_idx` with act-order); `v2` when zeros are stored as they are, not
    /// less one.
    Gptq {
        bits: usize,
        group: usize,
        sym: bool,
        desc_act: bool,
        v2: bool,
    },
    /// FP8 E4M3 weights with a scale per `block` (rows × columns), or one
    /// per tensor.
    Fp8 { block: Option<[usize; 2]> },
    /// A checkpoint whose matrices say themselves how each is stored, by the
    /// tensors that follow their names (`stored.rs`): compressed-tensors
    /// (llm-compressor), NVIDIA ModelOpt, MLX. The name is for reports.
    Named(String),
    /// A GGUF file (llama.cpp): each matrix in its own block format, read
    /// from the file's tensor types (`file_type`: llama.cpp's mostly-type).
    Gguf { file_type: u64 },
}

impl CheckpointQuant {
    /// Reads `quantization_config` from a `config.json`'s top level (absent:
    /// `None`). A method AttuneLLM does not read is refused here, before
    /// any weight is loaded.
    pub fn from_config(json: &serde_json::Value) -> Result<Self, ModelError> {
        // MLX names it `quantization`, and has a copy under the other name.
        let nested = |key: &str| json.get("text_config").and_then(|t| t.get(key));
        let found = ["quantization_config", "quantization"]
            .into_iter()
            .find_map(|key| json.get(key).or_else(|| nested(key)))
            .filter(|q| q.is_object());
        let Some(q) = found else {
            return Ok(Self::None);
        };
        let usize_of = |key: &str, default: usize| {
            q.get(key)
                .and_then(serde_json::Value::as_u64)
                .map_or(default, |v| v as usize)
        };
        let bool_of = |key: &str, default: bool| {
            q.get(key)
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(default)
        };
        let method = q
            .get("quant_method")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let text = |v: Option<&serde_json::Value>| -> String {
            v.and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        let scheme = match method {
            "compressed-tensors" => Self::Named(compressed_tensors(q)?),
            "modelopt" => Self::Named(format!("ModelOpt {}", text(q.get("quant_algo")))),
            "" if q.get("bits").is_some() && q.get("group_size").is_some() => {
                let mode = q.get("mode").and_then(serde_json::Value::as_str);
                if mode.is_some_and(|m| m != "affine") {
                    return Err(ModelError::Unsupported(format!(
                        "MLX's {} quantization (affine only)",
                        text(q.get("mode"))
                    )));
                }
                Self::Named(format!("MLX {}-bit", usize_of("bits", 4)))
            }
            "awq" => Self::Awq {
                bits: usize_of("bits", usize_of("w_bit", 4)),
                group: usize_of("group_size", usize_of("q_group_size", 128)),
            },
            "gptq" => Self::Gptq {
                bits: usize_of("bits", 4),
                group: usize_of("group_size", 128),
                sym: bool_of("sym", true),
                desc_act: bool_of("desc_act", false),
                v2: q
                    .get("checkpoint_format")
                    .and_then(serde_json::Value::as_str)
                    == Some("gptq_v2"),
            },
            "gguf" => Self::Gguf {
                file_type: q
                    .get("file_type")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0),
            },
            "fp8" => Self::Fp8 {
                block: q
                    .get("weight_block_size")
                    .and_then(serde_json::Value::as_array)
                    .and_then(|b| match b.as_slice() {
                        [r, c] => Some([r.as_u64()? as usize, c.as_u64()? as usize]),
                        _ => None,
                    }),
            },
            other => {
                return Err(ModelError::Unsupported(format!(
                    "quantization method `{other}` (AttuneLLM reads AWQ, GPTQ, FP8, \
                     compressed-tensors, ModelOpt and MLX checkpoints, and GGUF files)"
                )));
            }
        };
        scheme.check()?;
        Ok(scheme)
    }

    /// Refuses what the loaders cannot read.
    fn check(&self) -> Result<(), ModelError> {
        let refuse = |what: String| Err(ModelError::Unsupported(what));
        match *self {
            Self::Named(_) => Ok(()),
            Self::Awq { bits, group } if bits != 4 || group == 0 => refuse(format!(
                "AWQ with {bits} bits and groups of {group} (4-bit only)"
            )),
            Self::Gptq { bits, group, .. } if !matches!(bits, 4 | 8) || group == 0 => refuse(
                format!("GPTQ with {bits} bits and groups of {group} (4 or 8 bits)"),
            ),
            Self::Fp8 {
                block: Some([r, c]),
            } if r == 0 || c == 0 => refuse(format!("FP8 with {r}x{c} blocks")),
            _ => Ok(()),
        }
    }

    pub fn name(&self) -> String {
        match self {
            Self::None => "none".to_string(),
            Self::Awq { bits, group } => format!("AWQ {bits}-bit, groups of {group}"),
            Self::Gptq { bits, group, .. } => format!("GPTQ {bits}-bit, groups of {group}"),
            Self::Fp8 {
                block: Some([r, c]),
            } => format!("FP8, {r}x{c} blocks"),
            Self::Fp8 { block: None } => "FP8, per tensor".to_string(),
            Self::Named(name) => name.clone(),
            Self::Gguf { file_type } => format!("GGUF ({})", gguf_file_type(*file_type)),
        }
    }

    pub fn is_quantized(&self) -> bool {
        *self != Self::None
    }
}

/// The formats of a compressed-tensors checkpoint, or why it is not read.
fn compressed_tensors(q: &serde_json::Value) -> Result<String, ModelError> {
    const FORMATS: [&str; 7] = [
        "pack-quantized",
        "int-quantized",
        "naive-quantized",
        "float-quantized",
        "nvfp4-pack-quantized",
        "mixed-precision",
        "dense",
    ];
    let refuse = |what: String| {
        Err(ModelError::Unsupported(format!(
            "compressed-tensors: {what}"
        )))
    };
    let str_of = |v: &serde_json::Value| v.as_str().map(str::to_string);
    let groups = q.get("config_groups").and_then(|g| g.as_object());
    let of_groups = groups
        .into_iter()
        .flat_map(|g| g.values().filter_map(|g| g.get("format").and_then(str_of)));
    let mut formats: Vec<String> = of_groups.collect();
    formats.extend(
        q.get("format")
            .and_then(str_of)
            .filter(|_| formats.is_empty()),
    );
    formats.sort();
    formats.dedup();
    if let Some(f) = formats.iter().find(|f| !FORMATS.contains(&f.as_str())) {
        return refuse(format!("the format `{f}`"));
    }
    let transforms = (q.get("transform_config"))
        .and_then(|t| t.get("config_groups"))
        .and_then(|g| g.as_object());
    if transforms.is_some_and(|g| !g.is_empty()) {
        return refuse("weights under a transform (SpinQuant, QuIP)".to_string());
    }
    let sparse = (q.get("sparsity_config"))
        .and_then(|s| s.get("format"))
        .and_then(str_of);
    if let Some(f) = sparse.filter(|f| f != "dense") {
        return refuse(format!("sparse weights (`{f}`)"));
    }
    Ok(format!("compressed-tensors {}", formats.join(" and ")))
}

/// llama.cpp's name for a GGUF file's `general.file_type`.
fn gguf_file_type(t: u64) -> String {
    let name = match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        32 => "BF16",
        _ => return format!("file type {t}"),
    };
    name.to_string()
}

/// The weight matrix `{name}.weight` (`[out, in]`), as `quant` says the
/// checkpoint stores it (a block format's tensor whatever it says).
pub fn load_matrix(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    quant: &CheckpointQuant,
    name: &str,
    shape: [usize; 2],
) -> Result<Matrix, ModelError> {
    let dense = || -> Result<Matrix, ModelError> {
        Ok(Matrix::Dense(tensor(
            source,
            registry,
            &format!("{name}.weight"),
            &shape,
        )?))
    };
    // A tensor stored in a block format (GGUF's) stays in its blocks.
    let weight = format!("{name}.weight");
    if let Ok(info) = source.tensor_info(&weight)
        && info.format.info().block_values > 1
    {
        if info.shape != shape {
            return Err(shape_error(&weight, shape.to_vec(), &info.shape));
        }
        let m = QuantMatrix::block_format(
            info.format,
            shape[0],
            shape[1],
            source.tensor_bytes(&weight)?.to_vec(),
        );
        m.validate()
            .map_err(|e| ModelError::Config(format!("`{name}`: {e}")))?;
        return Ok(Matrix::Quantized(m));
    }
    // A quantized checkpoint keeps some matrices as values (its output
    // layer, often): those read as values.
    let named = match quant {
        CheckpointQuant::None
        | CheckpointQuant::Named(_)
        | CheckpointQuant::Fp8 { block: None } => stored(source, registry, name, shape)?,
        _ => None,
    };
    if let Some(Matrix::Quantized(m)) = &named {
        m.validate()
            .map_err(|e| ModelError::Config(format!("`{name}`: {e}")))?;
    }
    let m = match *quant {
        CheckpointQuant::Gguf { .. } => return dense(),
        CheckpointQuant::None | CheckpointQuant::Named(_) => {
            return named.map_or_else(dense, Ok);
        }
        CheckpointQuant::Awq { bits, group } => match raw(source, &format!("{name}.qweight")) {
            Some(_) => awq(source, registry, name, shape, bits, group)?,
            None => return dense(),
        },
        CheckpointQuant::Gptq {
            bits, group, v2, ..
        } => match raw(source, &format!("{name}.qweight")) {
            Some(_) => gptq(source, registry, name, shape, bits, group, v2)?,
            None => return dense(),
        },
        CheckpointQuant::Fp8 { block: None } => return named.map_or_else(dense, Ok),
        CheckpointQuant::Fp8 { block: Some(b) } => match raw(source, &format!("{name}.weight")) {
            Some(w) => fp8(source, registry, name, shape, w, b)?,
            None => return dense(),
        },
    };
    m.validate()
        .map_err(|e| ModelError::Config(format!("`{name}`: {e}")))?;
    Ok(Matrix::Quantized(m))
}

/// The tensor `name` (`[count, rows, cols]`: the experts of a mixture stored
/// as one) as its `count` matrices, in blocks if it is stored so.
pub fn load_stack(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    name: &str,
    [count, rows, cols]: [usize; 3],
) -> Result<Vec<Matrix>, ModelError> {
    // Mistral's FP8: a scale for each matrix of the file's.
    if let Some(w) = raw(source, name).filter(|w| w.kind == "F8_E4M3") {
        let one = rows * cols;
        let fits = matches!(*w.shape, [n, each, ins]
            if ins == cols && n * each == count * rows && n > 0 && count.is_multiple_of(n));
        if !fits || w.bytes.len() != one * count {
            return Err(shape_error(name, vec![count, rows, cols], w.shape));
        }
        let scales = tensor(
            source,
            registry,
            &format!("{name}_scale_inv"),
            &[w.shape[0], 1, 1],
        )?;
        let parts = w.bytes.chunks_exact(one).enumerate();
        return Ok(parts
            .map(|(i, codes)| {
                Matrix::Quantized(QuantMatrix {
                    code: QuantCode::F8E4M3,
                    rows,
                    cols,
                    group: cols,
                    block_rows: 1,
                    codes: codes.to_vec(),
                    scales: vec![scales[i * scales.len() / count]; rows],
                    zeros: Vec::new(),
                    mins: Vec::new(),
                })
            })
            .collect());
    }
    let info = source.tensor_info(name)?;
    // The same rows, whether an expert's gate and up are one matrix or two.
    let same = info.shape.len() == 3
        && info.shape[2] == cols
        && info.shape[0] * info.shape[1] == count * rows
        && count.is_multiple_of(info.shape[0]);
    let bytes = source.tensor_bytes(name)?;
    let one = bytes.len() / count.max(1);
    if !same || one * count != bytes.len() {
        return Err(shape_error(name, vec![count, rows, cols], &info.shape));
    }
    let blocks = info.format.info().block_values > 1;
    bytes
        .chunks_exact(one)
        .map(|b| {
            if blocks {
                let m = QuantMatrix::block_format(info.format, rows, cols, b.to_vec());
                m.validate()
                    .map_err(|e| ModelError::Config(format!("`{name}`: {e}")))?;
                return Ok(Matrix::Quantized(m));
            }
            let mut values = vec![0.0; rows * cols];
            registry
                .get(info.format)
                .and_then(|d| d.dequantize(b, &mut values))
                .map_err(|e| ModelError::Config(format!("`{name}`: {e}")))?;
            Ok(Matrix::Dense(values))
        })
        .collect()
}

/// Row by row, the `rows` from row `first` of the matrix whose columns are the
/// rows of `side`, of `wide` values each.
fn turned<T: Copy>(side: &[T], wide: usize, first: usize, rows: usize) -> Vec<T> {
    let cols = side.len() / wide.max(1);
    let row = |r: usize| (0..cols).map(move |c| side[c * wide + r]);
    (first..first + rows).flat_map(row).collect()
}

/// The same of a tensor whose matrices lie on their sides (`[count, cols,
/// parts × rows]`, Qwen3-VL's experts): `parts` matrices of each, one after
/// another. Over the machine's cores: a large model has 30 billion such values.
pub fn load_turned_stack(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    name: &str,
    [count, parts, rows, cols]: [usize; 4],
) -> Result<Vec<Matrix>, ModelError> {
    let (wide, count) = (parts * rows, count.max(1));
    let shape = vec![count, cols, wide];
    // In FP8 with a scale for each block of each matrix, or as values.
    let eight = raw(source, name).filter(|w| w.kind == "F8_E4M3");
    let (got, bytes) = match &eight {
        Some(w) => (w.shape.to_vec(), w.bytes),
        None => {
            let shape = source.tensor_info(name)?.shape.clone();
            (shape, source.tensor_bytes(name)?)
        }
    };
    if got != shape || !bytes.len().is_multiple_of(count) {
        return Err(shape_error(name, shape, &got));
    }
    let fail = |e: &dyn std::fmt::Display| ModelError::Config(format!("`{name}`: {e}"));
    let scales = match &eight {
        None => None,
        Some(_) => {
            let scale = format!("{name}_scale_inv");
            let s = source.tensor_info(&scale)?.shape.clone();
            let [n, down, across] = s[..] else {
                return Err(shape_error(&scale, vec![count, 1, 1], &s));
            };
            let whole = n == count
                && down > 0
                && across > 0
                && cols.is_multiple_of(down)
                && wide.is_multiple_of(across)
                && rows.is_multiple_of(wide / across);
            if !whole {
                return Err(shape_error(&scale, vec![count, 1, 1], &s));
            }
            Some((tensor(source, registry, &scale, &s)?, down, across))
        }
    };
    let values = match &eight {
        Some(_) => None,
        None => {
            let format = source.tensor_info(name)?.format;
            if format.info().block_values > 1 {
                return Err(shape_error(name, shape, &got));
            }
            Some(registry.get(format).map_err(|e| fail(&e))?)
        }
    };
    let each = bytes.len() / count;
    let turn = |e: usize, side: &mut Vec<f32>, out: &mut Vec<Matrix>| {
        let b = &bytes[e * each..(e + 1) * each];
        if let Some(values) = values {
            side.resize(cols * wide, 0.0);
            values.dequantize(b, side).map_err(|e| fail(&e))?;
        }
        for part in 0..parts {
            out.push(match &scales {
                None => Matrix::Dense(turned(side, wide, part * rows, rows)),
                Some((scales, down, across)) => {
                    let (one, high) = (down * across, rows * across / wide);
                    let some = &scales[e * one..(e + 1) * one];
                    Matrix::Quantized(QuantMatrix {
                        code: QuantCode::F8E4M3,
                        rows,
                        cols,
                        group: cols / down,
                        block_rows: wide / across,
                        codes: turned(b, wide, part * rows, rows),
                        scales: turned(some, *across, part * high, high),
                        zeros: Vec::new(),
                        mins: Vec::new(),
                    })
                }
            });
        }
        Ok::<_, ModelError>(())
    };
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = count.div_ceil(workers);
    let all: Vec<Vec<Matrix>> = std::thread::scope(|s| {
        let some = (0..count).step_by(share).map(|first| {
            let turn = &turn;
            s.spawn(move || {
                let (mut side, mut out) = (Vec::new(), Vec::new());
                for e in first..(first + share).min(count) {
                    turn(e, &mut side, &mut out)?;
                }
                Ok::<_, ModelError>(out)
            })
        });
        let some: Vec<_> = some.collect();
        let join = |w: std::thread::ScopedJoinHandle<'_, _>| {
            w.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
        };
        some.into_iter().map(join).collect::<Result<_, _>>()
    })?;
    Ok(all.into_iter().flatten().collect())
}

pub(crate) fn raw<'a>(source: &'a dyn WeightSource, name: &str) -> Option<RawTensor<'a>> {
    source.raw_tensor(name).ok()
}

pub(crate) fn shape_error(name: &str, expected: Vec<usize>, got: &[usize]) -> ModelError {
    ModelError::Shape {
        name: name.to_string(),
        expected,
        got: got.to_vec(),
    }
}

/// An `I32` tensor of `shape`, as unsigned words.
fn words(source: &dyn WeightSource, name: &str, shape: &[usize]) -> Result<Vec<u32>, ModelError> {
    let t = source.raw_tensor(name)?;
    if t.kind != "I32" {
        return Err(ModelError::Config(format!(
            "`{name}` is {}, not I32",
            t.kind
        )));
    }
    if t.shape != shape {
        return Err(shape_error(name, shape.to_vec(), t.shape));
    }
    Ok(t.bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// The codes of `outs` rows of `ins` values as `kind` keeps them, `code` giving
/// the one of a row and column: over the machine's cores, a large model's
/// feed-forward having 90 million a matrix.
pub(crate) fn gather_codes(
    kind: QuantCode,
    [outs, ins]: [usize; 2],
    code: impl Fn(usize, usize) -> u8 + Sync,
) -> Vec<u8> {
    let mut codes = vec![0u8; kind.code_bytes(outs * ins).unwrap_or(0)];
    let two = kind == QuantCode::U4;
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    // Even numbers of rows: whole bytes, whatever a row's length.
    let share = outs.div_ceil(workers).next_multiple_of(2);
    let bytes = share * ins / if two { 2 } else { 1 };
    if bytes == 0 {
        return codes;
    }
    std::thread::scope(|s| {
        for (w, part) in codes.chunks_mut(bytes).enumerate() {
            let code = &code;
            s.spawn(move || {
                let first = w * share;
                for o in first..(first + share).min(outs) {
                    let row = (o - first) * ins;
                    for i in 0..ins {
                        let (at, v) = (row + i, code(o, i));
                        if two {
                            part[at / 2] |= v << (4 * (at % 2));
                        } else {
                            part[at] = v;
                        }
                    }
                }
            });
        }
    });
    codes
}

/// AWQ's GEMM packing (AutoAWQ; transformers' `dequantize_gemm`): `qweight`
/// `[in, out/8]` and `qzeros` `[in/group, out/8]` pack 8 outputs a word in
/// the order 0, 2, 4, 6, 1, 3, 5, 7 (output `t` of a word in nibble
/// `[0, 4, 1, 5, 2, 6, 3, 7][t]`); `scales` is `[in/group, out]`. Weight
/// (o, i) is `(q − zero) · scale` of group `i / group`.
fn awq(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    name: &str,
    [outs, ins]: [usize; 2],
    bits: usize,
    group: usize,
) -> Result<QuantMatrix, ModelError> {
    const NIBBLE: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
    debug_assert_eq!(bits, 4);
    if !outs.is_multiple_of(8) || !ins.is_multiple_of(group) {
        return Err(ModelError::Config(format!(
            "`{name}`: AWQ needs outputs in eights and inputs in groups of {group}, not {outs} × {ins}"
        )));
    }
    let groups = ins / group;
    let q = words(source, &format!("{name}.qweight"), &[ins, outs / 8])?;
    let z = words(source, &format!("{name}.qzeros"), &[groups, outs / 8])?;
    let scales = tensor(source, registry, &format!("{name}.scales"), &[groups, outs])?;
    let nibble = |w: &[u32], row: usize, o: usize| {
        ((w[row * (outs / 8) + o / 8] >> (4 * NIBBLE[o % 8])) & 15) as u8
    };
    let codes = gather_codes(QuantCode::U4, [outs, ins], |o, i| nibble(&q, i, o));
    let mut m = QuantMatrix {
        code: QuantCode::U4,
        rows: outs,
        cols: ins,
        group,
        block_rows: 1,
        codes,
        scales: Vec::with_capacity(outs * groups),
        zeros: Vec::with_capacity(outs * groups),
        mins: Vec::new(),
    };
    for o in 0..outs {
        for g in 0..groups {
            m.scales.push(scales[g * outs + o]);
            m.zeros.push(nibble(&z, g, o));
        }
    }
    Ok(m)
}

/// GPTQ (AutoGPTQ, GPTQModel; exllama's layout): `qweight` `[in/(32/bits),
/// out]` packs consecutive inputs a word (input `k` of a word at bits
/// `bits·k`); `qzeros` `[groups, out/(32/bits)]` packs consecutive outputs
/// the same way, each stored as zero − 1 unless the checkpoint is
/// `gptq_v2`; `scales` is `[groups, out]`. Act-order checkpoints (`g_idx`
/// not `i / group`) are refused: their groups are not contiguous.
fn gptq(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    name: &str,
    [outs, ins]: [usize; 2],
    bits: usize,
    group: usize,
    v2: bool,
) -> Result<QuantMatrix, ModelError> {
    let per = 32 / bits;
    let mask = (1u32 << bits) - 1;
    if !ins.is_multiple_of(group) || !ins.is_multiple_of(per) || !outs.is_multiple_of(per) {
        return Err(ModelError::Config(format!(
            "`{name}`: GPTQ {bits}-bit needs {outs} × {ins} in whole words and groups of {group}"
        )));
    }
    let groups = ins / group;
    if let Ok(g_idx) = source.int_tensor(&format!("{name}.g_idx"))
        && g_idx
            .iter()
            .enumerate()
            .any(|(i, &g)| g != (i / group) as i64)
    {
        return Err(ModelError::Unsupported(format!(
            "`{name}`: a GPTQ act-order (desc_act) checkpoint whose groups are not contiguous"
        )));
    }
    let q = words(source, &format!("{name}.qweight"), &[ins / per, outs])?;
    let z = words(source, &format!("{name}.qzeros"), &[groups, outs / per])?;
    let scales = tensor(source, registry, &format!("{name}.scales"), &[groups, outs])?;
    let code = if bits == 4 {
        QuantCode::U4
    } else {
        QuantCode::U8
    };
    let codes = gather_codes(code, [outs, ins], |o, i| {
        ((q[(i / per) * outs + o] >> (bits * (i % per))) & mask) as u8
    });
    let mut m = QuantMatrix {
        code,
        rows: outs,
        cols: ins,
        group,
        block_rows: 1,
        codes,
        scales: Vec::with_capacity(outs * groups),
        zeros: Vec::with_capacity(outs * groups),
        mins: Vec::new(),
    };
    for o in 0..outs {
        for g in 0..groups {
            let stored = (z[g * (outs / per) + o / per] >> (bits * (o % per))) & mask;
            // v1 stores zero − 1 (wrapping): add it back within the bits.
            let zero = if v2 { stored } else { (stored + 1) & mask };
            m.scales.push(scales[g * outs + o]);
            m.zeros.push(zero as u8);
        }
    }
    Ok(m)
}

/// FP8 (`quant_method: fp8`): `weight` stored E4M3 `[out, in]`, with
/// `weight_scale_inv` per `block` (`[out/rows, in/cols]`, rounded up).
/// Weight = fp8 · scale. (With one scale for all of it: `stored.rs`.)
fn fp8(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    name: &str,
    [outs, ins]: [usize; 2],
    w: RawTensor<'_>,
    [block_rows, group]: [usize; 2],
) -> Result<QuantMatrix, ModelError> {
    let weight = format!("{name}.weight");
    if w.kind != "F8_E4M3" {
        return Err(ModelError::Unsupported(format!(
            "`{weight}` stored as {} (FP8 reads F8_E4M3)",
            w.kind
        )));
    }
    if w.shape != [outs, ins] {
        return Err(shape_error(&weight, vec![outs, ins], w.shape));
    }
    let scales = tensor(
        source,
        registry,
        &format!("{name}.weight_scale_inv"),
        &[outs.div_ceil(block_rows), ins.div_ceil(group)],
    )?;
    Ok(QuantMatrix {
        code: QuantCode::F8E4M3,
        rows: outs,
        cols: ins,
        group,
        block_rows,
        codes: w.bytes.to_vec(),
        scales,
        zeros: Vec::new(),
        mins: Vec::new(),
    })
}

/// The storage, under weight precision `wd`, of what is not a matrix a
/// matmul reads (an embedding table, a convolution's taps read directly):
/// int8 is for matmuls, so f16 then.
pub fn table_dtype(wd: Dtype) -> Dtype {
    if wd == Dtype::F32 {
        Dtype::F32
    } else {
        Dtype::F16
    }
}

fn stack(parts: &[&Vec<f32>]) -> Vec<f32> {
    let mut all = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
    for p in parts {
        all.extend_from_slice(p);
    }
    all
}

/// Weight matrices one above another, uploaded as one: values stored as
/// `wd`, or a checkpoint's quantized matrices as they are. Quantized parts
/// that cannot stack (or come with values) are dequantized and stored as
/// `table_dtype(wd)`. `ins` is how many inputs a row has: int8 made here
/// tells the backend, which may store whole rows in an order of its own.
pub fn upload_matrix<B: Backend>(
    b: &B,
    parts: &[&Matrix],
    wd: Dtype,
    ins: usize,
) -> Result<B::Buffer, ModelError> {
    upload_parts(b, parts, wd, ins, |data, dtype| {
        b.upload_matrix(data, ins, dtype)
    })
}

/// `upload_matrix` for one expert of a mixture: `matmul_experts` reads f16
/// as plain rows.
pub fn upload_expert<B: Backend>(
    b: &B,
    parts: &[&Matrix],
    wd: Dtype,
    ins: usize,
) -> Result<B::Buffer, ModelError> {
    upload_parts(b, parts, wd, ins, |data, dtype| b.upload_as(data, dtype))
}

/// `floats` uploads values as `f32` or `f16`.
fn upload_parts<B: Backend>(
    b: &B,
    parts: &[&Matrix],
    wd: Dtype,
    ins: usize,
    floats: impl Fn(&[f32], Dtype) -> Result<B::Buffer, BackendError>,
) -> Result<B::Buffer, ModelError> {
    let dense: Vec<&Vec<f32>> = parts
        .iter()
        .filter_map(|m| match m {
            Matrix::Dense(v) => Some(v),
            Matrix::Quantized(_) => None,
        })
        .collect();
    if dense.len() == parts.len() {
        let values = stack(&dense);
        if wd != Dtype::I8 {
            return Ok(floats(&values, wd)?);
        }
        return upload_values(b, &values, wd, ins);
    }
    let fallback = table_dtype(wd);
    let quantized: Vec<&QuantMatrix> = parts
        .iter()
        .filter_map(|m| match m {
            Matrix::Quantized(q) => Some(q),
            Matrix::Dense(_) => None,
        })
        .collect();
    if quantized.len() == parts.len()
        && let Some(q) = QuantMatrix::stack(&quantized)
    {
        return Ok(b.upload_quant(&q, fallback)?);
    }
    let values: Vec<Vec<f32>> = parts.iter().map(|m| (*m).clone().into_dense()).collect();
    Ok(floats(
        &stack(&values.iter().collect::<Vec<_>>()),
        fallback,
    )?)
}

/// `data`, rows of `ins` values, stored as `wd`.
pub fn upload_values<B: Backend>(
    b: &B,
    data: &[f32],
    wd: Dtype,
    ins: usize,
) -> Result<B::Buffer, ModelError> {
    if wd != Dtype::I8 {
        return Ok(b.upload_matrix(data, ins, wd)?);
    }
    if ins == 0 || !data.len().is_multiple_of(ins) {
        return Err(ModelError::Config(format!(
            "{} weights are not rows of {ins}",
            data.len()
        )));
    }
    let m = QuantMatrix::int8(data, data.len() / ins, ins);
    Ok(b.upload_quant(&m, table_dtype(wd))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use attunellm_cpu::CpuBackend;

    #[test]
    fn a_config_without_quantization_reads_values() {
        let json = serde_json::json!({"model_type": "qwen3"});
        assert_eq!(
            CheckpointQuant::from_config(&json).unwrap(),
            CheckpointQuant::None
        );
    }

    #[test]
    fn an_unknown_method_is_refused_by_name() {
        let json = serde_json::json!({"quantization_config": {"quant_method": "bitsandbytes"}});
        let err = CheckpointQuant::from_config(&json).unwrap_err().to_string();
        assert!(err.contains("bitsandbytes"), "{err}");
    }

    #[test]
    fn matrices_upload_as_values_or_as_they_are_quantized() {
        let b = CpuBackend;
        let w: Vec<f32> = (0..256).map(|i| i as f32 / 100.0 - 1.0).collect();
        let dense = Matrix::Dense(w.clone());
        let q = QuantMatrix::int8(&w, 2, 128);
        let quantized = Matrix::Quantized(q.clone());
        // Values as the precision says; quantized as they are.
        let up = upload_matrix(&b, &[&dense, &dense], Dtype::F32, 128).unwrap();
        assert_eq!(&up[..256], &w[..]);
        let up = upload_matrix(&b, &[&quantized, &quantized], Dtype::F32, 128).unwrap();
        assert_eq!(up[..256], q.dequantize()[..]);
        // Mixed: dequantized, stored f16 under any precision but f32.
        let up = upload_matrix(&b, &[&dense, &quantized], Dtype::I8, 128).unwrap();
        assert_eq!(up.len(), 512);
        assert_eq!(table_dtype(Dtype::I8), Dtype::F16);
        // int8 made at load: the same values as `upload_as`, with a shape.
        let up = upload_matrix(&b, &[&dense, &dense], Dtype::I8, 128).unwrap();
        assert_eq!(up[..256], b.upload_as(&w, Dtype::I8).unwrap()[..]);
        assert!(upload_matrix(&b, &[&dense], Dtype::I8, 100).is_err());
    }
}
