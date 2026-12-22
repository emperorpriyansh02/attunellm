//! Weight matrices for every model, whatever form the checkpoint stores
//! them in: values, or a quantized checkpoint's matrices (AWQ, GPTQ, FP8,
//! GGUF's blocks) kept as they are for the backend's matmul to read. A model
//! names its matrices; `load_matrix` reads each, `upload_matrix` puts it on
//! the device, so no model has code of its own for any format.

use attunellm_core::{Backend, Dtype, QuantMatrix, WeightSource};
use attunellm_quant::DequantRegistry;

use crate::error::ModelError;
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
}

impl CheckpointQuant {
    /// Reads `quantization_config` from a `config.json`'s top level (absent:
    /// `None`). A method AttuneLLM does not read is refused here, before
    /// any weight is loaded.
    pub fn from_config(json: &serde_json::Value) -> Result<Self, ModelError> {
        let Some(q) = json.get("quantization_config") else {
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
        let scheme = match method {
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
                    "quantization method `{other}` (AttuneLLM reads AWQ, GPTQ and FP8 \
                     checkpoints, and GGUF files)"
                )));
            }
        };
        scheme.check()?;
        Ok(scheme)
    }

    /// Refuses what the loaders cannot read yet.
    fn check(&self) -> Result<(), ModelError> {
        match self {
            Self::None => Ok(()),
            other => Err(ModelError::Unsupported(format!(
                "{} checkpoints: not read yet",
                other.name()
            ))),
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
        }
    }

    pub fn is_quantized(&self) -> bool {
        *self != Self::None
    }
}

/// The weight matrix `{name}.weight` (`[out, in]`), as `quant` says the
/// checkpoint stores it.
pub fn load_matrix(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    quant: &CheckpointQuant,
    name: &str,
    shape: [usize; 2],
) -> Result<Matrix, ModelError> {
    match quant {
        CheckpointQuant::None => Ok(Matrix::Dense(tensor(
            source,
            registry,
            &format!("{name}.weight"),
            &shape,
        )?)),
        other => Err(ModelError::Unsupported(format!(
            "{} checkpoints: not read yet",
            other.name()
        ))),
    }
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
/// `table_dtype(wd)`.
pub fn upload_matrix<B: Backend>(
    b: &B,
    parts: &[&Matrix],
    wd: Dtype,
) -> Result<B::Buffer, ModelError> {
    let dense: Vec<&Vec<f32>> = parts
        .iter()
        .filter_map(|m| match m {
            Matrix::Dense(v) => Some(v),
            Matrix::Quantized(_) => None,
        })
        .collect();
    if dense.len() == parts.len() {
        return Ok(b.upload_as(&stack(&dense), wd)?);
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
    Ok(b.upload_as(&stack(&values.iter().collect::<Vec<_>>()), fallback)?)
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
        let up = upload_matrix(&b, &[&dense, &dense], Dtype::F32).unwrap();
        assert_eq!(&up[..256], &w[..]);
        let up = upload_matrix(&b, &[&quantized, &quantized], Dtype::F32).unwrap();
        assert_eq!(up[..256], q.dequantize()[..]);
        // Mixed: dequantized, stored f16 under any precision but f32.
        let up = upload_matrix(&b, &[&dense, &quantized], Dtype::I8).unwrap();
        assert_eq!(up.len(), 512);
        assert_eq!(table_dtype(Dtype::I8), Dtype::F16);
    }
}
