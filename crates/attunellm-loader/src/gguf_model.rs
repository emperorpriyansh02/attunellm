//! A GGUF model (llama.cpp's) as a Hugging Face model: its tensors under
//! Hugging Face's names, and the files a model folder holds (`config.json`,
//! `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`)
//! built from its metadata. Weight matrices stay in their GGUF blocks; the
//! engine's matmul reads them as they are.
//!
//! llama.cpp's converter reorders the rows of the query and key projections
//! of `llama` models (and their kin) for its interleaved rotary embedding:
//! that is undone here, whole rows at a time, so blocks are untouched.
//! Gemma's norms are stored with their 1 added: `config.json` then says
//! `gguf_norms_offset`, which the model reads as plain weights. So are those
//! of Qwen3.5, whose value heads stay in llama.cpp's order too
//! (`gguf_tiled_value_heads`): the columns of an output matrix cannot be put
//! back without taking its blocks apart.
//!
//! A model over some gigabytes may come in several files, named
//! `…-00001-of-00002.gguf` and so on, the first of which has the metadata.

use std::collections::HashMap;

use std::path::{Path, PathBuf};

use attunellm_core::{NumberFormat, RawTensor, SharedBytes, TensorInfo, WeightError, WeightSource};
use serde_json::{Value, json};

use crate::file::WeightFile;

/// Architectures (`general.architecture`) this adapter maps, with the
/// `model_type` they become and whether q and k rows are permuted.
const ARCHITECTURES: [(&str, &str, bool); 20] = [
    ("llama", "llama", true),
    (MISTRAL3, "ministral3", true),
    (MISTRAL4, "mistral4", false),
    ("qwen2", "qwen2", false),
    ("qwen3", "qwen3", false),
    ("qwen2moe", "qwen2_moe", false),
    ("qwen3moe", "qwen3_moe", false),
    // The decoders of those that see.
    ("qwen2vl", "qwen2", false),
    ("qwen3vl", "qwen3", false),
    ("qwen3vlmoe", "qwen3_moe", false),
    ("qwen35", "qwen3_5_text", false),
    ("qwen35moe", "qwen3_5_moe_text", false),
    ("qwen3next", QWEN3_NEXT, false),
    ("qwen4exp", "qwen4_moe_text", false),
    ("gemma", "gemma", false),
    ("gemma2", "gemma2", false),
    ("gemma3", "gemma3_text", false),
    ("gemma3n", "gemma3n_text", false),
    ("gemma4", "gemma4_text", false),
    (DIFFUSION_GEMMA, "gemma4_text", false),
];

/// Ministral 3's, with YaRN and a scale of the queries.
const MISTRAL3: &str = "mistral3";

/// Mistral Small 4's, with latent attention.
const MISTRAL4: &str = "mistral4";

/// Gemma 4's layers, for text written a block at a time.
const DIFFUSION_GEMMA: &str = "diffusion-gemma";

/// The architecture whose layers `arch` has, by its names and numbers.
fn family(arch: &str) -> &str {
    if arch == DIFFUSION_GEMMA {
        "gemma4"
    } else {
        arch
    }
}

fn malformed(what: impl Into<String>) -> WeightError {
    WeightError::Malformed(what.into())
}

fn unsupported(tensor: &str, kind: impl Into<String>) -> WeightError {
    WeightError::Unsupported {
        tensor: tensor.to_string(),
        kind: kind.into(),
    }
}

/// Factors of the rotary embedding's frequencies.
const ROPE_FREQS: &str = "rope_freqs.weight";

/// The Hugging Face name of a GGUF tensor in an `arch` model.
fn hf_name(arch: &str, name: &str) -> Option<String> {
    if arch == DIFFUSION_GEMMA {
        let beside = match name {
            "self_cond_pre_norm.weight" => Some("pre_norm"),
            "self_cond_gate.weight" => Some("gate_proj"),
            "self_cond_up.weight" => Some("up_proj"),
            "self_cond_down.weight" => Some("down_proj"),
            _ => None,
        };
        if let Some(part) = beside {
            return Some(format!("model.self_conditioning.{part}.weight"));
        }
        // The same scale for text as for blocks, a second time.
        let layer = (name.strip_prefix("blk."))
            .and_then(|n| n.strip_suffix(".enc_layer_output_scale.weight"));
        if let Some(layer) = layer {
            return Some(format!(
                "model.encoder.language_model.layers.{layer}.layer_scalar"
            ));
        }
    }
    let arch = family(arch);
    let gemma = arch.starts_with("gemma");
    let (gemma4, gemma3n) = (arch == "gemma4", arch == "gemma3n");
    let late = gemma4 || gemma3n;
    let (hybrid, qwen4) = (is_hybrid(arch), arch == QWEN4);
    let latent = arch == MISTRAL4;
    let fixed = match name {
        "output_hc_norm.weight" => Some("model.hyper_connection_mixer.hc_norm.weight"),
        "output_hc_down.weight" => {
            Some("model.hyper_connection_mixer.input_mix_weight_down.weight")
        }
        "output_hc_up.weight" => Some("model.hyper_connection_mixer.input_mix_weight_up.weight"),
        "token_embd.weight" => Some("model.embed_tokens.weight"),
        "output_norm.weight" => Some("model.norm.weight"),
        "output.weight" => Some("lm_head.weight"),
        "per_layer_token_embd.weight" => Some("model.embed_tokens_per_layer.weight"),
        "per_layer_model_proj.weight" => Some("model.per_layer_model_projection.weight"),
        "per_layer_proj_norm.weight" => Some("model.per_layer_projection_norm.weight"),
        _ => None,
    };
    if let Some(f) = fixed {
        return Some(f.to_string());
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, tail) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    if hybrid && tail.trim_end_matches(".weight") == "ssm_a" {
        return Some(format!("model.layers.{layer}.linear_attn.A_log"));
    }
    if hybrid && tail == "ssm_dt.bias" {
        return Some(format!("model.layers.{layer}.linear_attn.dt_bias"));
    }
    let (part, kind) = tail.rsplit_once('.')?;
    // Gemma 4's scales have no `.weight`, and its router its own place.
    let scale = match tail {
        "layer_output_scale.weight" => Some("layer_scalar"),
        "ffn_gate_inp.scale" => Some("router.scale"),
        "ffn_down_exps.scale" => Some("router.per_expert_scale"),
        _ => None,
    };
    if let (true, Some(scale)) = (gemma4, scale) {
        return Some(format!("model.layers.{layer}.{scale}"));
    }
    if gemma3n && tail == "altup_correct_scale.weight" {
        return Some(format!("model.layers.{layer}.altup.correct_output_scale"));
    }
    let hf = match part {
        "ffn_gate_inp" if gemma4 => "router.proj",
        "ffn_gate_exps" if gemma4 => "experts.gate_proj",
        "ffn_up_exps" if gemma4 => "experts.up_proj",
        "ffn_gate_up_exps" if gemma4 => "experts.gate_up_proj",
        "ffn_down_exps" if gemma4 => "experts.down_proj",
        "post_ffw_norm_1" if gemma4 => "post_feedforward_layernorm_1",
        "post_ffw_norm_2" if gemma4 => "post_feedforward_layernorm_2",
        "pre_ffw_norm_2" if gemma4 => "pre_feedforward_layernorm_2",
        "altup_correct_coef" if gemma3n => "altup.correction_coefs",
        "altup_predict_coef" if gemma3n => "altup.prediction_coefs",
        "altup_router" if gemma3n => "altup.modality_router",
        "altup_router_norm" if gemma3n => "altup.router_norm",
        "laurel_l" if gemma3n => "laurel.linear_left",
        "laurel_r" if gemma3n => "laurel.linear_right",
        "laurel_post_norm" if gemma3n => "laurel.post_laurel_norm",
        "inp_gate" if late => "per_layer_input_gate",
        "proj" if late => "per_layer_projection",
        "post_norm" if late => "post_per_layer_input_norm",
        "attn_qkv" if hybrid => "linear_attn.in_proj_qkv",
        "attn_gate" if hybrid => "linear_attn.in_proj_z",
        "ssm_beta" if hybrid => "linear_attn.in_proj_b",
        "ssm_alpha" if hybrid => "linear_attn.in_proj_a",
        "ssm_ba" if hybrid => "linear_attn.in_proj_ba",
        // Qwen's own files of Qwen3-Next: rows as in its checkpoint.
        "ssm_in" if arch == "qwen3next" => "linear_attn.in_proj_qkvz",
        "ssm_conv1d" if hybrid => "linear_attn.conv1d",
        "ssm_norm" if hybrid => "linear_attn.norm",
        "ssm_out" if hybrid => "linear_attn.out_proj",
        "post_attention_norm" if hybrid => "post_attention_layernorm",
        "hc_attn_norm" if qwen4 => "attn_hyper_connection.hc_norm",
        "hc_attn_down_inject" if qwen4 => "attn_hyper_connection.down_inject",
        "hc_attn_down" if qwen4 => "attn_hyper_connection.input_mix_weight_down",
        "hc_attn_inject" if qwen4 => "attn_hyper_connection.block_inject_weight",
        "hc_attn_up" if qwen4 => "attn_hyper_connection.input_mix_weight_up",
        "hc_ffn_norm" if qwen4 => "mlp_hyper_connection.hc_norm",
        "hc_ffn_down_inject" if qwen4 => "mlp_hyper_connection.down_inject",
        "hc_ffn_down" if qwen4 => "mlp_hyper_connection.input_mix_weight_down",
        "hc_ffn_inject" if qwen4 => "mlp_hyper_connection.block_inject_weight",
        "hc_ffn_up" if qwen4 => "mlp_hyper_connection.input_mix_weight_up",
        "indexer.q_proj" if qwen4 => "self_attn.indexer.q_proj",
        "indexer.k_proj" if qwen4 => "self_attn.indexer.k_proj",
        "indexer.q_norm" if qwen4 => "self_attn.indexer.q_layernorm",
        "indexer.k_norm" if qwen4 => "self_attn.indexer.k_layernorm",
        "ple_key" if qwen4 => "ple.key_proj",
        "ple_value" if qwen4 => "ple.value_proj",
        "ple_norm_key" if qwen4 => "ple.norm_key",
        "ple_norm_query" if qwen4 => "ple.norm_query",
        "ple_norm_conv" if qwen4 => "ple.norm_conv",
        "ple_conv1d" if qwen4 => "ple.conv1d",
        "attn_q_a" if latent => "self_attn.q_a_proj",
        "attn_q_a_norm" if latent => "self_attn.q_a_layernorm",
        "attn_q_b" if latent => "self_attn.q_b_proj",
        "attn_kv_a_mqa" if latent => "self_attn.kv_a_proj_with_mqa",
        "attn_kv_a_norm" if latent => "self_attn.kv_a_layernorm",
        // One matrix in a checkpoint, in two here, the keys' turned over.
        "attn_k_b" if latent => "self_attn.k_b_proj",
        "attn_v_b" if latent => "self_attn.v_b_proj",
        "ffn_gate_shexp" if latent => "mlp.shared_experts.gate_proj",
        "ffn_up_shexp" if latent => "mlp.shared_experts.up_proj",
        "ffn_down_shexp" if latent => "mlp.shared_experts.down_proj",
        "attn_norm" => "input_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        "ffn_gate_inp" => "mlp.gate",
        "ffn_gate_exps" => "mlp.experts.gate_proj",
        "ffn_up_exps" => "mlp.experts.up_proj",
        "ffn_gate_up_exps" => "mlp.experts.gate_up_proj",
        "ffn_down_exps" => "mlp.experts.down_proj",
        "ffn_gate_inp_shexp" => "mlp.shared_expert_gate",
        "ffn_gate_shexp" => "mlp.shared_expert.gate_proj",
        "ffn_up_shexp" => "mlp.shared_expert.up_proj",
        "ffn_down_shexp" => "mlp.shared_expert.down_proj",
        "ffn_norm" if gemma => "pre_feedforward_layernorm",
        "ffn_norm" => "post_attention_layernorm",
        "post_attention_norm" if gemma => "post_attention_layernorm",
        "post_ffw_norm" if gemma => "post_feedforward_layernorm",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{hf}.{kind}"))
}

/// The `model_type` of Qwen3-Next.
const QWEN3_NEXT: &str = "qwen3_next";

/// llama.cpp's name for Qwen4 and Qwen3.8-Flash-Next.
const QWEN4: &str = "qwen4exp";

/// The tensor of Qwen4's table of n-gram embeddings, which names no layer.
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// A GGUF model's tensors under Hugging Face's names.
pub struct GgufWeights {
    /// The first has the model's metadata.
    files: Vec<WeightFile>,
    infos: Vec<TensorInfo>,
    /// Hugging Face name → its file and its name there.
    names: HashMap<String, (usize, String)>,
    /// q and k matrices with llama.cpp's row order undone, and the decay rates
    /// of Qwen3.5 as their logarithms.
    reordered: HashMap<String, Vec<u8>>,
    /// Matrices that share a GGUF tensor: their bytes of it.
    parts: HashMap<String, std::ops::Range<usize>>,
    /// The constants of Qwen4's n-gram hashing, which are metadata here and
    /// tensors in a checkpoint of Hugging Face's.
    constants: HashMap<String, Vec<i64>>,
}

/// Whether most layers are Gated DeltaNets.
fn is_hybrid(arch: &str) -> bool {
    matches!(arch, "qwen35" | "qwen35moe" | "qwen3next") || arch == QWEN4
}

/// The files of the model `path` is a file of: itself, or all of those a
/// split model is in, whichever of them it is.
pub fn gguf_parts(path: &Path) -> Result<Vec<PathBuf>, WeightError> {
    let name = path.file_name().map(|n| n.to_string_lossy().to_string());
    let split = name.as_deref().and_then(|n| {
        let (rest, of) = n.strip_suffix(".gguf")?.rsplit_once("-of-")?;
        let (stem, part) = rest.rsplit_once('-')?;
        let digits = |t: &str| t.len() == 5 && t.bytes().all(|b| b.is_ascii_digit());
        let count: usize = of.parse().ok()?;
        (digits(of) && digits(part) && count > 0).then_some((stem.to_string(), count))
    });
    let Some((stem, count)) = split else {
        return Ok(vec![path.to_path_buf()]);
    };
    let parts: Vec<PathBuf> = (1..=count)
        .map(|i| path.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf")))
        .collect();
    match parts.iter().find(|p| !p.exists()) {
        Some(missing) => Err(malformed(format!(
            "the model is in {count} files, and {} is not there",
            missing.display()
        ))),
        None => Ok(parts),
    }
}

/// Two matrices newer files keep one above the other, and the first one's
/// rows: q, k and v over the output gate, `b` over `a`.
fn halves(
    meta: &Value,
    arch: &str,
    name: &str,
) -> Result<Option<[(String, usize); 2]>, WeightError> {
    let Some((at, tail)) = name.rsplit_once('.').and_then(|(n, _)| n.rsplit_once('.')) else {
        return Ok(None);
    };
    let ssm = |k: &str| number(meta, &format!("{arch}.ssm.{k}"));
    let (first, second, rows) = match tail {
        "attn_qkv_gate" => {
            let keys = 2 * ssm("group_count")? * ssm("state_size")?;
            let values = ssm("inner_size")?;
            ("attn_qkv", "attn_gate", [keys + values, values])
        }
        "ssm_beta_alpha" => {
            let heads = ssm("time_step_rank")?;
            ("ssm_beta", "ssm_alpha", [heads, heads])
        }
        _ => return Ok(None),
    };
    Ok(Some([
        (format!("{at}.{first}.weight"), rows[0]),
        (format!("{at}.{second}.weight"), rows[1]),
    ]))
}

impl GgufWeights {
    /// Opens the model `path` is a file of (`gguf_parts`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        let files = gguf_parts(path.as_ref())?;
        Self::of_files(
            files
                .iter()
                .map(WeightFile::open)
                .collect::<Result<_, _>>()?,
        )
    }

    pub fn new(file: WeightFile) -> Result<Self, WeightError> {
        Self::of_files(vec![file])
    }

    /// The model in `files`, in their order.
    fn of_files(files: Vec<WeightFile>) -> Result<Self, WeightError> {
        let meta = (files.first())
            .and_then(WeightFile::gguf_metadata)
            .ok_or_else(|| malformed("not a GGUF file"))?
            .clone();
        let count = meta["split.count"].as_u64().unwrap_or(1).max(1);
        if count != files.len() as u64 {
            return Err(malformed(format!(
                "a model of {count} files, opened with {} of them",
                files.len()
            )));
        }
        let arch = architecture(&meta)?;
        let permuted = ARCHITECTURES
            .iter()
            .find(|(a, _, _)| *a == arch)
            .is_some_and(|a| a.2);
        let (mut infos, mut names, mut reordered) = (Vec::new(), HashMap::new(), HashMap::new());
        let mut parts = HashMap::new();
        let hybrid = is_hybrid(&arch);
        let layers = layers(&meta, &arch)?;
        let table = ngram_table(&meta, &arch);
        let all = (files.iter().enumerate())
            .flat_map(|(at, file)| file.tensors().iter().map(move |info| (at, file, info)));
        for (at, file, info) in all {
            if info.name == ROPE_FREQS && family(&arch) == "gemma4" {
                continue; // which pairs turn: `gemma4_config` reads it
            }
            if info.name == ROPE_FREQS {
                return Err(unsupported(
                    &info.name,
                    "rope frequency factors (Llama 3.1's RoPE scaling)",
                ));
            }
            let layer = (info.name.strip_prefix("blk."))
                .and_then(|n| n.split('.').next()?.parse::<usize>().ok());
            if hybrid && layer.is_some_and(|l| l >= layers) {
                continue; // the layers that draft (MTP), which are not run
            }
            // Gemma 3n's projections into the other streams, and out of them.
            let altup = match info.name.as_str() {
                "altup_proj.weight" => Some("altup_projections"),
                "altup_unembd_proj.weight" => Some("altup_unembed_projections"),
                _ => None,
            };
            if let (Some(hf), [streams, shape @ ..]) = (altup, &info.shape[..]) {
                let bytes = file.tensor_bytes(&info.name)?.len() / (*streams).max(1);
                for i in 0..*streams {
                    let hf = format!("model.{hf}.{i}.weight");
                    parts.insert(hf.clone(), i * bytes..(i + 1) * bytes);
                    names.insert(hf.clone(), (at, info.name.clone()));
                    infos.push(TensorInfo {
                        name: hf,
                        shape: shape.to_vec(),
                        ..info.clone()
                    });
                }
                continue;
            }
            if let Some(two) = halves(&meta, &arch, &info.name)?.filter(|_| hybrid) {
                let rows: usize = two.iter().map(|t| t.1).sum();
                let bytes = file.tensor_bytes(&info.name)?.len();
                if info.shape.first() != Some(&rows) || !bytes.is_multiple_of(rows) {
                    return Err(malformed(format!(
                        "{}: {:?}, not {rows} rows",
                        info.name, info.shape
                    )));
                }
                let mut from = 0;
                for (own, n) in two {
                    let hf = hf_name(&arch, &own).ok_or_else(|| malformed(own.clone()))?;
                    let row = bytes / rows;
                    parts.insert(hf.clone(), from * row..(from + n) * row);
                    names.insert(hf.clone(), (at, info.name.clone()));
                    let mut shape = info.shape.clone();
                    shape[0] = n;
                    infos.push(TensorInfo {
                        name: hf,
                        shape,
                        ..info.clone()
                    });
                    from += n;
                }
                continue;
            }
            let hf = match &table {
                Some(table) if info.name == NGRAM_TABLE => Some(format!("{table}.weight")),
                _ => hf_name(&arch, &info.name),
            };
            let hf = hf.ok_or_else(|| {
                unsupported(
                    &info.name,
                    format!("a tensor with no place in a {arch} model"),
                )
            })?;
            let heads = if !permuted {
                None
            } else if info.name.ends_with("attn_q.weight") {
                Some(number(&meta, &format!("{arch}.attention.head_count"))?)
            } else if info.name.ends_with("attn_k.weight") {
                Some(kv_heads(&meta, &arch)?)
            } else {
                None
            };
            if let Some(heads) = heads {
                let bytes = file.tensor_bytes(&info.name)?;
                reordered.insert(hf.clone(), unpermute(bytes, &info.shape, heads)?);
            }
            if hf.ends_with(".A_log") {
                // Stored as -exp(A_log).
                if info.format != NumberFormat::F32 {
                    return Err(unsupported(&info.name, "decay rates that are not f32"));
                }
                let logs = file.tensor_bytes(&info.name)?.chunks_exact(4);
                let logs = logs.flat_map(|b| {
                    let rate = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    (-rate).ln().to_le_bytes()
                });
                reordered.insert(hf.clone(), logs.collect());
            }
            names.insert(hf.clone(), (at, info.name.clone()));
            let mut info = TensorInfo {
                name: hf,
                ..info.clone()
            };
            if info.name.ends_with(".conv1d.weight") && info.shape.len() == 2 {
                info.shape.insert(1, 1); // the converter drops dimensions of 1
            }
            infos.push(info);
        }
        let mut constants = HashMap::new();
        if let Some((base, _)) = table.as_deref().and_then(|t| t.rsplit_once('.')) {
            for (own, key) in [
                ("layer_multipliers", "layer_multipliers"),
                ("ngram_heads_offsets", "head_offsets"),
                ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
            ] {
                let values = meta[format!("{arch}.ple.{key}")].as_array();
                let values = values.and_then(|v| v.iter().map(Value::as_i64).collect());
                let values = values.ok_or_else(|| malformed(format!("no {arch}.ple.{key}")))?;
                constants.insert(format!("{base}.{own}"), values);
            }
        }
        // One file after another: a tensor in two of them is an error.
        if names.len() != infos.len() {
            return Err(malformed("a tensor is there twice"));
        }
        Ok(Self {
            files,
            infos,
            names,
            reordered,
            parts,
            constants,
        })
    }

    pub fn metadata(&self) -> &Value {
        self.files[0].gguf_metadata().expect("a GGUF file")
    }

    /// The tensor `name` of the files, by its own name.
    fn own_bytes(&self, name: &str) -> Option<&[u8]> {
        self.files.iter().find_map(|f| f.tensor_bytes(name).ok())
    }

    /// The file a tensor is in, and its name there.
    fn find(&self, name: &str) -> Result<(&WeightFile, &str), WeightError> {
        let (at, own) =
            (self.names.get(name)).ok_or_else(|| WeightError::NotFound(name.to_string()))?;
        Ok((&self.files[*at], own))
    }
}

/// Hugging Face's name for Qwen4's table of n-gram embeddings, if the model
/// has one.
fn ngram_table(meta: &Value, arch: &str) -> Option<String> {
    let layer = meta[format!("{arch}.ple.layers")].get(0)?.as_u64()?;
    Some(format!(
        "model.layers.{layer}.ple.ple_embedding.ngram_embedding"
    ))
}

/// Undoes llama.cpp's `permute`: within each of `heads` heads, Hugging
/// Face row `p·half + j` is GGUF row `2j + p`.
pub(crate) fn unpermute(
    bytes: &[u8],
    shape: &[usize],
    heads: usize,
) -> Result<Vec<u8>, WeightError> {
    let rows = shape.first().copied().unwrap_or(0);
    if heads == 0
        || rows == 0
        || !rows.is_multiple_of(2 * heads)
        || !bytes.len().is_multiple_of(rows)
    {
        return Err(malformed(format!(
            "{rows} rows do not split into {heads} heads"
        )));
    }
    let (row, dim) = (bytes.len() / rows, rows / heads);
    let half = dim / 2;
    let mut out = vec![0u8; bytes.len()];
    for h in 0..heads {
        for p in 0..2 {
            for j in 0..half {
                let (to, from) = (h * dim + p * half + j, h * dim + 2 * j + p);
                out[to * row..(to + 1) * row].copy_from_slice(&bytes[from * row..(from + 1) * row]);
            }
        }
    }
    Ok(out)
}

impl WeightSource for GgufWeights {
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }

    fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        if let Some(b) = self.reordered.get(name) {
            return Ok(b);
        }
        let (file, own) = self.find(name)?;
        let bytes = file.tensor_bytes(own)?;
        Ok(match self.parts.get(name) {
            Some(part) => &bytes[part.clone()],
            None => bytes,
        })
    }

    fn tensor_info(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        self.infos
            .iter()
            .find(|i| i.name == name)
            .ok_or_else(|| WeightError::NotFound(name.to_string()))
    }

    fn raw_tensor(&self, name: &str) -> Result<RawTensor<'_>, WeightError> {
        Err(WeightError::NotFound(name.to_string()))
    }

    fn int_tensor(&self, name: &str) -> Result<Vec<i64>, WeightError> {
        (self.constants.get(name).cloned()).ok_or_else(|| WeightError::NotFound(name.to_string()))
    }

    fn shared_bytes(&self, name: &str) -> Result<SharedBytes, WeightError> {
        if let Some(bytes) = self.reordered.get(name) {
            return SharedBytes::new(std::sync::Arc::new(bytes.clone()), 0..bytes.len());
        }
        let (file, own) = self.find(name)?;
        let bytes = file.shared_bytes(own)?;
        match self.parts.get(name) {
            Some(part) => bytes.part(part.clone()),
            None => Ok(bytes),
        }
    }
}

fn architecture(meta: &Value) -> Result<String, WeightError> {
    let arch = meta["general.architecture"]
        .as_str()
        .ok_or_else(|| malformed("no general.architecture"))?;
    if !ARCHITECTURES.iter().any(|(a, _, _)| *a == arch) {
        let known: Vec<&str> = ARCHITECTURES.iter().map(|a| a.0).collect();
        return Err(unsupported(
            "general.architecture",
            format!("`{arch}` (GGUF models read: {})", known.join(", ")),
        ));
    }
    Ok(arch.to_string())
}

fn number(meta: &Value, key: &str) -> Result<usize, WeightError> {
    meta[key]
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| malformed(format!("no {key}")))
}

/// The model's layers, without those that draft for it (MTP).
fn layers(meta: &Value, arch: &str) -> Result<usize, WeightError> {
    let drafting = meta[&format!("{arch}.nextn_predict_layers")].as_u64();
    let all = number(meta, &format!("{arch}.block_count"))?;
    Ok(all.saturating_sub(drafting.unwrap_or(0) as usize))
}

/// A number, or the first layer's when there is one a layer.
fn first_number(meta: &Value, key: &str) -> Result<usize, WeightError> {
    match &meta[key] {
        Value::Array(per_layer) => per_layer
            .first()
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| malformed(format!("no {key}"))),
        _ => number(meta, key),
    }
}

/// `{arch}.attention.head_count_kv`: a number, or one per layer (all equal,
/// but for Gemma 4, whose sliding layers' it is: `gemma4_config`).
fn kv_heads(meta: &Value, arch: &str) -> Result<usize, WeightError> {
    let key = format!("{arch}.attention.head_count_kv");
    match &meta[&key] {
        Value::Array(per_layer) => {
            let first = per_layer.first().and_then(Value::as_u64);
            if family(arch) != "gemma4" && per_layer.iter().any(|v| v.as_u64() != first) {
                return Err(unsupported(
                    &key,
                    "a different number of KV heads per layer",
                ));
            }
            first
                .map(|v| v as usize)
                .ok_or_else(|| malformed(format!("no {key}")))
        }
        Value::Null => number(meta, &format!("{arch}.attention.head_count")),
        _ => number(meta, &key),
    }
}

/// The files of a Hugging Face model folder, built from GGUF metadata.
pub struct HfFiles {
    pub config: Value,
    /// `None` when the GGUF's tokenizer is not one this adapter builds
    /// (WordPiece and Unigram models, unknown pre-tokenizers): then a
    /// `tokenizer.json` must come from elsewhere.
    pub tokenizer: Option<Value>,
    pub tokenizer_config: Value,
    pub generation_config: Value,
}

/// `config.json` and the tokenizer's files for the GGUF model `weights`.
pub fn hf_files(weights: &GgufWeights) -> Result<HfFiles, WeightError> {
    let meta = weights.metadata();
    let arch = architecture(meta)?;
    let model_type = ARCHITECTURES
        .iter()
        .find(|(a, _, _)| *a == arch)
        .map(|a| a.1)
        .unwrap_or_default();
    let key = |k: &str| format!("{arch}.{k}");
    let tokens = meta["tokenizer.ggml.tokens"].as_array();
    let vocab = match tokens {
        Some(t) => t.len(),
        None => number(meta, &key("vocab_size"))?,
    };
    let has_output = weights.tensor_info("lm_head.weight").is_ok();
    let heads = number(meta, &key("attention.head_count"))?;
    let mut config = json!({
        "model_type": model_type,
        "vocab_size": vocab,
        "hidden_size": number(meta, &key("embedding_length"))?,
        "intermediate_size": first_number(meta, &key("feed_forward_length"))
            .or_else(|e| number(meta, &key("expert_feed_forward_length")).map_err(|_| e))?,
        "num_hidden_layers": layers(meta, &arch)?,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads(meta, &arch)?,
        "rms_norm_eps": meta[&key("attention.layer_norm_rms_epsilon")].as_f64().unwrap_or(1e-6),
        "max_position_embeddings": number(meta, &key("context_length"))?,
        "rope_theta": meta[&key("rope.freq_base")].as_f64().unwrap_or(10000.0),
        "tie_word_embeddings": !has_output,
        "hidden_act": "silu",
        "quantization_config": {
            "quant_method": "gguf",
            "file_type": meta["general.file_type"].as_u64().unwrap_or(0),
        },
    });
    if let Some(head_dim) = meta[&key("attention.key_length")].as_u64() {
        config["head_dim"] = head_dim.into();
    }
    if let Some(kind) = meta[&key("rope.scaling.type")].as_str()
        && kind != "none"
    {
        config["rope_scaling"] = json!({
            "rope_type": kind,
            "factor": meta[&key("rope.scaling.factor")].as_f64().unwrap_or(1.0),
        });
        if [MISTRAL3, MISTRAL4].contains(&arch.as_str()) {
            let scaling = |k: &str, default: f64| {
                let v = meta[&key(&format!("rope.scaling.{k}"))].as_f64();
                Value::from(v.unwrap_or(default))
            };
            let rope = &mut config["rope_scaling"];
            rope["beta_fast"] = scaling("yarn_beta_fast", 32.0);
            rope["beta_slow"] = scaling("yarn_beta_slow", 1.0);
            // Of the two that `attention_factor` comes from, the file has one;
            // the other is 1 in every Ministral 3.
            rope["mscale"] = 1.0.into();
            let all = meta[&key("rope.scaling.yarn_log_multiplier")].as_f64();
            // Mistral 4's is a tenth of it, as in DeepSeek's.
            let (times, beta) = if arch == MISTRAL4 {
                (10.0, 0.1)
            } else {
                (1.0, 0.0)
            };
            rope["mscale_all_dim"] = (all.unwrap_or(0.0) * times).into();
            rope["original_max_position_embeddings"] =
                number(meta, &key("rope.scaling.original_context_length"))?.into();
            rope["llama_4_scaling_beta"] = meta[&key("attention.temperature_scale")]
                .as_f64()
                // The converter leaves Mistral 4's out; every one has this.
                .unwrap_or(beta)
                .into();
        }
    }
    if arch == MISTRAL4 {
        let turned = number(meta, &key("rope.dimension_count"))?;
        let head = number(meta, &key("attention.key_length_mla"))?;
        for (name, of) in [
            ("q_lora_rank", "attention.q_lora_rank"),
            ("kv_lora_rank", "attention.kv_lora_rank"),
            ("v_head_dim", "attention.value_length_mla"),
            ("moe_intermediate_size", "expert_feed_forward_length"),
            ("n_routed_experts", "expert_count"),
            ("n_shared_experts", "expert_shared_count"),
            ("first_k_dense_replace", "leading_dense_block_count"),
            ("n_group", "expert_group_count"),
            ("routed_scaling_factor", "expert_weights_scale"),
        ] {
            config[name] = meta[&key(of)].clone();
        }
        config["qk_rope_head_dim"] = turned.into();
        config["qk_nope_head_dim"] = head.saturating_sub(turned).into();
    }
    // Experts: Mixtral is a `llama` with them.
    if let Some(experts) = meta[&key("expert_count")].as_u64().filter(|&e| e > 0) {
        // A width as the first layer that has the matrix does: older files
        // leave the experts' out of their metadata.
        let layers = config["num_hidden_layers"].as_u64().unwrap_or(0);
        let width = |part: &str| {
            let of = |l| weights.tensor_info(&format!("model.layers.{l}.mlp.{part}.weight"));
            let info = (0..layers).find_map(|l| of(l).ok())?;
            Some(Value::from(*info.shape.iter().rev().nth(1)?))
        };
        if arch == "llama" {
            config["model_type"] = "mixtral".into();
        }
        config["num_experts"] = experts.into();
        config["num_experts_per_tok"] = number(meta, &key("expert_used_count"))?.into();
        config["moe_intermediate_size"] = width("experts.up_proj")
            .or_else(|| {
                meta[&key("expert_feed_forward_length")]
                    .as_u64()
                    .map(Value::from)
            })
            .unwrap_or_else(|| config["intermediate_size"].clone());
        if let Some(shared) = width("shared_expert.up_proj") {
            config["shared_expert_intermediate_size"] = shared;
        }
        // llama.cpp normalizes Qwen 3's kept probabilities and not Qwen 2's.
        config["norm_topk_prob"] = (arch != "qwen2moe").into();
        // The layers without a router are dense.
        config["mlp_only_layers"] = (0..layers)
            .filter(|l| {
                let router = format!("model.layers.{l}.mlp.gate.weight");
                weights.tensor_info(&router).is_err()
            })
            .collect::<Vec<_>>()
            .into();
    }
    if family(&arch).starts_with("gemma") {
        config["hidden_activation"] = "gelu_pytorch_tanh".into();
        // The converter stored each norm with its 1 added.
        config["gguf_norms_offset"] = true.into();
    }
    if arch == "gemma2" || arch == "gemma3" {
        // llama.cpp scales queries by the head size, except Gemma 2 27B's
        // (46 layers) by hidden / heads, as its query_pre_attn_scalar says.
        let head_dim = config["head_dim"].as_u64();
        let hidden = config["hidden_size"].as_u64().unwrap_or(0);
        let layers = config["num_hidden_layers"].as_u64().unwrap_or(0);
        config["query_pre_attn_scalar"] = match (arch.as_str(), layers) {
            ("gemma2", 46) => (hidden / heads as u64).into(),
            _ => head_dim.map_or(Value::Null, Value::from),
        };
        config["sliding_window"] = meta[&key("attention.sliding_window")].clone();
    }
    if arch == "gemma2" {
        for cap in ["attn_logit_softcapping", "final_logit_softcapping"] {
            if let Some(v) = meta[&key(cap)].as_f64() {
                config[cap] = v.into();
            }
        }
    }
    if arch == "gemma3" {
        config["rope_local_base_freq"] = 10000.0.into();
        config["sliding_window_pattern"] = 6.into();
    }
    if arch == "gemma3n" {
        gemma3n_config(weights, &mut config)?;
    }
    if family(&arch) == "gemma4" {
        gemma4_config(weights, &arch, &mut config)?;
    }
    if arch == DIFFUSION_GEMMA {
        config["canvas_length"] = number(meta, "diffusion.canvas_length")?.into();
    }
    if is_hybrid(&arch) {
        hybrid_config(meta, &arch, &mut config)?;
    }
    if arch == QWEN4 {
        qwen4_config(weights, &mut config)?;
    }
    // Qwens that see: which pairs of a head turn by a token's place in time,
    // down and across.
    if let Some([time, down, across, ..]) = meta[&key("rope.dimension_sections")]
        .as_array()
        .map(Vec::as_slice)
        && arch != QWEN4
    {
        if !is_hybrid(&arch) {
            config["rope_parameters"] = json!({
                "rope_type": "default", "rope_theta": config["rope_theta"],
            });
        }
        let rope = &mut config["rope_parameters"];
        rope["mrope_section"] = json!([time, down, across]);
        rope["mrope_interleaved"] = (arch != "qwen2vl").into();
    }
    let id = |k: &str| meta[format!("tokenizer.ggml.{k}")].as_u64();
    let token = |i: Option<u64>| -> Value {
        match (i, tokens) {
            (Some(i), Some(t)) => t.get(i as usize).cloned().unwrap_or(Value::Null),
            _ => Value::Null,
        }
    };
    let mut eos: Vec<u64> = [id("eos_token_id"), id("eot_token_id")]
        .into_iter()
        .flatten()
        .chain(turn_ends(meta))
        .collect();
    eos.sort_unstable();
    eos.dedup();
    let mut tokenizer_config = json!({
        "eos_token": token(id("eos_token_id")),
        "bos_token": token(id("bos_token_id")),
    });
    if let Some(t) = meta["tokenizer.chat_template"].as_str() {
        tokenizer_config["chat_template"] = t.into();
    }
    Ok(HfFiles {
        tokenizer: tokenizer(meta)?,
        config,
        tokenizer_config,
        generation_config: json!({ "eos_token_id": eos, "bos_token_id": id("bos_token_id") }),
    })
}

/// What Qwen3.5 has beside the other Qwens: the layers of linear attention
/// (Gated DeltaNet) and their shape, a rotary embedding over a part of each
/// head, and norms stored with their 1 added.
fn hybrid_config(meta: &Value, arch: &str, config: &mut Value) -> Result<(), WeightError> {
    let key = |k: &str| format!("{arch}.{k}");
    let ssm = |k: &str| number(meta, &key(&format!("ssm.{k}")));
    let n = layers(meta, arch)?;
    let recurrent = &meta[&key("attention.recurrent_layers")];
    let every = meta[&key("full_attention_interval")].as_u64().unwrap_or(4);
    let linear = |l: usize| match recurrent.get(l) {
        Some(v) => v.as_bool().unwrap_or(v.as_u64() == Some(1)),
        None => !(l as u64 + 1).is_multiple_of(every.max(1)),
    };
    config["layer_types"] = (0..n)
        .map(|l| match linear(l) {
            true => "linear_attention",
            false => "full_attention",
        })
        .collect::<Vec<_>>()
        .into();
    let (values, inner) = (ssm("time_step_rank")?, ssm("inner_size")?);
    if values == 0 || !inner.is_multiple_of(values) {
        return Err(malformed(format!(
            "value heads: {inner} values in {values} heads"
        )));
    }
    config["linear_conv_kernel_dim"] = ssm("conv_kernel")?.into();
    config["linear_key_head_dim"] = ssm("state_size")?.into();
    config["linear_num_key_heads"] = ssm("group_count")?.into();
    config["linear_num_value_heads"] = values.into();
    config["linear_value_head_dim"] = (inner / values).into();
    let head = number(meta, &key("attention.key_length"))? as f64;
    let turning = meta[&key("rope.dimension_count")].as_f64();
    config["rope_parameters"] = json!({
        "rope_type": "default",
        "rope_theta": config["rope_theta"],
        "partial_rotary_factor": turning.map_or(0.25, |t| t / head),
    });
    config["gguf_norms_offset"] = true.into();
    // The converter puts the value heads of all but Qwen3-Next in its order.
    config["gguf_tiled_value_heads"] = (config["model_type"] != QWEN3_NEXT).into();
    Ok(())
}

/// What Qwen4 has beside Qwen3.5: hyper-connections, an indexer for its
/// attention, and n-gram embeddings.
fn qwen4_config(weights: &GgufWeights, config: &mut Value) -> Result<(), WeightError> {
    let meta = weights.metadata();
    let key = |k: &str| format!("{QWEN4}.{k}");
    let of = |k: &str| number(meta, &key(k));
    if !config["num_experts"].is_u64() {
        config["model_type"] = "qwen4_text".into();
    }
    // llama.cpp's graph has no other gate.
    config["output_gate_type"] = "sigmoid".into();
    config["hc_count"] = of("hyper_connection.count")?.into();
    config["hc_lowrank"] = of("hyper_connection.low_rank")?.into();
    config["indexer_n_heads"] = of("attention.indexer.head_count")?.into();
    config["indexer_head_dim"] = of("attention.indexer.key_length")?.into();
    config["indexer_budget"] = of("attention.indexer.top_k")?.into();
    // A block's tokens for each layer, 0 for those of linear attention.
    let ratio = match &meta[key("attention.compress_ratios")] {
        Value::Array(layers) => layers.iter().filter_map(Value::as_u64).max(),
        one => one.as_u64(),
    };
    let ratio = ratio.ok_or_else(|| malformed("no qwen4exp.attention.compress_ratios"))?;
    config["indexer_compress_ratio"] = ratio.into();
    let layers: Vec<u64> = (meta[key("ple.layers")].as_array())
        .map(|l| l.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    let [layer] = layers[..] else {
        return match layers.len() {
            0 => Ok(()),
            n => Err(unsupported(
                &key("ple.layers"),
                format!("{n} layers with one table"),
            )),
        };
    };
    let (order, heads) = (of("ple.ngram_size")?, of("ple.heads_per_ngram")?);
    config["ple_layer_ids"] = json!([layer + 1]);
    config["ple_conv_kernel_size"] = of("ple.conv_kernel")?.into();
    config["ngram_size"] = order.into();
    config["heads_per_ngram"] = heads.into();
    config["eos_token_id"] = of("ple.eos_token_id")?.into();
    let row = of("embedding_length_per_layer_input")?;
    config["ple_embed_dim"] = (row * heads * order.saturating_sub(1)).into();
    // The heads' sizes are the primes from the first of them on, and the
    // table is as long as it is: the loader compares both with the file's.
    let sizes = &meta[key("ple.head_vocab_sizes")];
    config["ngram_vocab_size_base"] = sizes[0].clone();
    let table = format!("model.layers.{layer}.ple.ple_embedding.ngram_embedding.weight");
    let rows = weights.tensor_info(&table)?.shape.first().copied();
    config["make_ngram_vocab_size_divisible_by"] = rows.unwrap_or(0).into();
    Ok(())
}

/// The layers that slide, one a layer, and their `layer_types`.
fn sliding_layers(meta: &Value, arch: &str) -> Result<(Vec<bool>, Value), WeightError> {
    let key = format!("{arch}.attention.sliding_window_pattern");
    let sliding: Vec<bool> = (meta[&key].as_array())
        .and_then(|a| a.iter().map(Value::as_bool).collect())
        .ok_or_else(|| malformed(format!("no {key}, one a layer")))?;
    let kinds = ["full_attention", "sliding_attention"];
    let types: Vec<_> = sliding.iter().map(|&s| kinds[usize::from(s)]).collect();
    Ok((sliding, types.into()))
}

/// The share of a normal distribution that is below `x`, to six digits.
fn normal_share(x: f64) -> f64 {
    // erfc by Numerical Recipes' Chebyshev fit, good to 1.2e-7.
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.5 * z);
    let fit = [
        0.17087277,
        -0.82215223,
        1.48851587,
        -1.13520398,
        0.27886807,
        -0.18628806,
        0.09678418,
        0.37409196,
        1.00002368,
        -1.26551223,
    ];
    let poly = fit.iter().fold(0.0, |sum, c| sum * t + c);
    let above = 0.5 * t * (-z * z + poly).exp();
    let share = if x > 0.0 { 1.0 - above } else { above };
    (share * 1e6).round() / 1e6
}

/// What Gemma 3n has beside the other families. What its files leave out is
/// fixed in llama.cpp too: the cap on the logits and the sliding layers' theta.
fn gemma3n_config(weights: &GgufWeights, config: &mut Value) -> Result<(), WeightError> {
    let meta = weights.metadata();
    let of = |k: &str| &meta[format!("gemma3n.{k}")];
    let (_, types) = sliding_layers(meta, "gemma3n")?;
    config["layer_types"] = types;
    config["sliding_window"] = of("attention.sliding_window").clone();
    config["rope_local_base_freq"] = of("rope.freq_base_swa").as_f64().unwrap_or(10000.0).into();
    config["final_logit_softcapping"] = 30.0.into();
    config["intermediate_size"] = of("feed_forward_length").clone();
    config["num_kv_shared_layers"] = of("attention.shared_kv_layers").clone();
    config["hidden_size_per_layer_input"] = of("embedding_length_per_layer_input").clone();
    config["altup_num_inputs"] = of("altup.num_inputs").clone();
    config["altup_active_idx"] = of("altup.active_idx").clone();
    // The share of a layer's activations below the cut, which the file has in
    // standard deviations: minus infinity (null here) where nothing is cut.
    config["activation_sparsity_pattern"] = (of("activation_sparsity_scale").as_array())
        .map(|a| a.iter().map(|v| v.as_f64().map_or(0.0, normal_share)))
        .map_or(Value::Null, |shares| shares.collect::<Vec<_>>().into());
    let rows = |name: &str| -> Result<Value, WeightError> {
        Ok(weights.tensor_info(name)?.shape.first().copied().into())
    };
    config["laurel_rank"] = rows("model.layers.0.laurel.linear_left.weight")?;
    config["vocab_size_per_layer_input"] = rows("model.embed_tokens_per_layer.weight")?;
    Ok(())
}

/// What Gemma 4 has beside the other families: two kinds of layers, each
/// with its own heads and rotary embedding, layers that read others' keys
/// and values, per-layer inputs, and experts beside the feed-forward.
fn gemma4_config(weights: &GgufWeights, arch: &str, config: &mut Value) -> Result<(), WeightError> {
    let meta = weights.metadata();
    let of = |k: &str| &meta[format!("{arch}.{k}")];
    let (sliding, types) = sliding_layers(meta, arch)?;
    // A value a layer: the sliding layers' and the full ones' (else null).
    let split = |v: &Value| -> (Value, Value) {
        let at = |kind| sliding.iter().position(|&s| s == kind);
        match v.as_array() {
            Some(a) => {
                let of = |kind| at(kind).and_then(|l| a.get(l)).cloned();
                (
                    of(true).unwrap_or(Value::Null),
                    of(false).unwrap_or(Value::Null),
                )
            }
            None => (v.clone(), Value::Null),
        }
    };
    let (kv, global_kv) = split(of("attention.head_count_kv"));
    config["num_key_value_heads"] = if kv.is_null() { global_kv.clone() } else { kv };
    config["num_global_key_value_heads"] = global_kv;
    config["head_dim"] = of("attention.key_length_swa").clone();
    config["global_head_dim"] = of("attention.key_length").clone();
    config["sliding_window"] = of("attention.sliding_window").clone();
    config["final_logit_softcapping"] = of("final_logit_softcapping").clone();
    config["layer_types"] = types;
    config["num_kv_shared_layers"] = of("attention.shared_kv_layers").clone();
    config["hidden_size_per_layer_input"] = of("embedding_length_per_layer_input").clone();
    // The layers that share keys and values may have wider feed-forwards.
    let widths = of("feed_forward_length").as_array();
    config["use_double_wide_mlp"] = widths.is_some_and(|w| w.first() != w.last()).into();
    // No value projection: the values are the keys.
    config["attention_k_eq_v"] = sliding
        .iter()
        .position(|&s| !s)
        .is_some_and(|l| {
            let has = |p: &str| {
                let name = format!("model.layers.{l}.self_attn.{p}_proj.weight");
                weights.tensor_info(&name).is_ok()
            };
            has("k") && !has("v")
        })
        .into();
    config["enable_moe_block"] = config["num_experts"].is_u64().into();
    // The frequency factors turn the first pairs and stop the others.
    let share = match weights.own_bytes(ROPE_FREQS) {
        Some(bytes) => {
            let pairs = bytes.len() / 4;
            let turning = bytes
                .chunks_exact(4)
                .take_while(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) == 1.0)
                .count();
            turning as f64 / pairs.max(1) as f64
        }
        None => 0.25,
    };
    config["rope_parameters"] = json!({
        "full_attention": {
            "rope_type": "proportional",
            "partial_rotary_factor": share,
            "rope_theta": of("rope.freq_base"),
        },
        "sliding_attention": {
            "rope_type": "default",
            "rope_theta": of("rope.freq_base_swa").as_f64().unwrap_or(10000.0),
        },
    });
    Ok(())
}

/// The split before byte-level BPE, by `tokenizer.ggml.pre` (llama.cpp's
/// names for the tokenizers' regexes), and whether to normalize to NFC.
fn pre_tokenizer(pre: &str) -> Option<(&'static str, bool)> {
    Some(match pre {
        "qwen2" => (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            true,
        ),
        "qwen35" => (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            true,
        ),
        // Qwen4's has Qwen3.5's words, not normalized, and takes a word that
        // is a token whole (`ignore_merges`).
        "qwen4" => (pre_tokenizer("qwen35")?.0, false),
        "llama-bpe" | "llama3" => (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            false,
        ),
        "tekken" => (
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            false,
        ),
        "default" | "gpt-2" | "gpt2" => (
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
            false,
        ),
        _ => return None,
    })
}

/// Tokens that end a chat turn, by their text: many files name only the end
/// of a document as their end-of-sequence token (Gemma 2's do), and a chat
/// would run on past its answer. llama.cpp knows them by their text too.
const TURN_ENDS: [&str; 8] = [
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<end_of_turn>",
    "<turn|>",
    "<|endoftext|>",
    "<|eom_id|>",
    "<EOT>",
];

fn turn_ends(meta: &Value) -> Vec<u64> {
    let Some(tokens) = meta["tokenizer.ggml.tokens"].as_array() else {
        return Vec::new();
    };
    (0u64..)
        .zip(tokens)
        .filter(|&(id, t)| {
            // Gemma 4 waits for a tool's answer there: its generation_config
            // names the token, which no GGUF key does.
            t.as_str() == Some("<|tool_response>")
                || token_type(meta, id as usize) == CONTROL
                    && t.as_str().is_some_and(|t| TURN_ENDS.contains(&t))
        })
        .map(|(id, _)| id)
        .collect()
}

// llama.cpp's token types.
const NORMAL: u64 = 1;
const UNKNOWN: u64 = 2;
const CONTROL: u64 = 3;
const USER_DEFINED: u64 = 4;

fn token_type(meta: &Value, id: usize) -> u64 {
    meta["tokenizer.ggml.token_type"][id]
        .as_u64()
        .unwrap_or(NORMAL)
}

/// The post-processor that puts the start token first, when the file asks
/// for one (`default` is what an absent key means for its model).
fn start_token(meta: &Value, tokens: &[Value], default: bool) -> Option<Value> {
    if !meta["tokenizer.ggml.add_bos_token"]
        .as_bool()
        .unwrap_or(default)
    {
        return None;
    }
    let id = meta["tokenizer.ggml.bos_token_id"].as_u64()?;
    let t = tokens.get(id as usize)?.as_str()?;
    Some(json!({
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": t, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [{"SpecialToken": {"id": t, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                 {"SpecialToken": {"id": t, "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}],
        "special_tokens": {t: {"id": t, "ids": [id], "tokens": [t]}},
    }))
}

/// A `tokenizer.json` from a GGUF's tokenizer, or `None` for one this
/// adapter does not build.
fn tokenizer(meta: &Value) -> Result<Option<Value>, WeightError> {
    match meta["tokenizer.ggml.model"].as_str() {
        Some("gpt2") => byte_level_bpe(meta),
        // Gemma 4's holds its merges.
        Some("llama" | "gemma4") => sentencepiece_bpe(meta).map(Some),
        _ => Ok(None),
    }
}

/// SentencePiece's BPE (`llama`: Llama 2, Mistral, Gemma). The file holds a
/// score per piece and usually no merges: joining two neighbours is worth
/// the score of the piece they make, so every way to split a piece in two
/// is a merge, ranked by that piece's score.
fn sentencepiece_bpe(meta: &Value) -> Result<Value, WeightError> {
    const SPACE: &str = "\u{2581}";
    let values = meta["tokenizer.ggml.tokens"]
        .as_array()
        .ok_or_else(|| malformed("no tokenizer.ggml.tokens"))?;
    let tokens = values
        .iter()
        .map(|t| t.as_str())
        .collect::<Option<Vec<&str>>>()
        .ok_or_else(|| malformed("a token that is not text"))?;
    let mut vocab = serde_json::Map::new();
    let mut ids = std::collections::HashMap::new();
    let mut added = Vec::new();
    let mut unknown = None;
    for (id, &t) in tokens.iter().enumerate() {
        vocab.insert(t.to_string(), id.into());
        let kind = token_type(meta, id);
        match kind {
            NORMAL => {
                ids.insert(t, id);
            }
            UNKNOWN => unknown = Some(t),
            _ => {}
        }
        if matches!(kind, UNKNOWN | CONTROL | USER_DEFINED) {
            added.push(json!({
                "id": id, "content": t, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": kind != USER_DEFINED,
            }));
        }
    }
    let merges: Vec<String> = match meta["tokenizer.ggml.merges"].as_array() {
        Some(m) => m
            .iter()
            .map(|m| m.as_str().map(str::to_string))
            .collect::<Option<_>>()
            .ok_or_else(|| malformed("a merge that is not text"))?,
        None => {
            let scores = meta["tokenizer.ggml.scores"]
                .as_array()
                .filter(|s| s.len() == tokens.len())
                .ok_or_else(|| malformed("no tokenizer.ggml.scores, one a token"))?;
            let mut ranked = Vec::new();
            for (id, &t) in tokens.iter().enumerate() {
                if token_type(meta, id) != NORMAL {
                    continue;
                }
                let score = scores[id]
                    .as_f64()
                    .ok_or_else(|| malformed("a score that is not a number"))?;
                for (cut, _) in t.char_indices().skip(1) {
                    let (l, r) = t.split_at(cut);
                    if let (Some(&li), Some(&ri)) = (ids.get(l), ids.get(r)) {
                        ranked.push((score, id, li, ri));
                    }
                }
            }
            // The best score first; for one score, the pieces' own order.
            ranked.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then((a.1, a.2, a.3).cmp(&(b.1, b.2, b.3)))
            });
            ranked
                .into_iter()
                .map(|(_, _, l, r)| format!("{} {}", tokens[l], tokens[r]))
                .collect()
        }
    };
    // A space before the first word, and only there: not after a special
    // token inside a chat, as transformers has it.
    let space_first = meta["tokenizer.ggml.add_space_prefix"]
        .as_bool()
        .unwrap_or(true);
    let mut decoders = vec![
        json!({"type": "Replace", "pattern": {"String": SPACE}, "content": " "}),
        json!({"type": "ByteFallback"}),
        json!({"type": "Fuse"}),
    ];
    if space_first {
        decoders.push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
    }
    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Metaspace", "replacement": SPACE,
            "prepend_scheme": if space_first { "first" } else { "never" }, "split": false,
        },
        "post_processor": start_token(meta, values, true),
        "decoder": {"type": "Sequence", "decoders": decoders},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": unknown,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
            "vocab": vocab,
            "merges": merges,
        },
    }))
}

/// Byte-level BPE (`gpt2`: Qwen, Llama 3), or `None` when its split into
/// words is not one this adapter knows.
fn byte_level_bpe(meta: &Value) -> Result<Option<Value>, WeightError> {
    let Some((regex, nfc)) =
        pre_tokenizer(meta["tokenizer.ggml.pre"].as_str().unwrap_or("default"))
    else {
        return Ok(None);
    };
    let tokens = meta["tokenizer.ggml.tokens"]
        .as_array()
        .ok_or_else(|| malformed("no tokenizer.ggml.tokens"))?;
    let merges = meta["tokenizer.ggml.merges"]
        .as_array()
        .ok_or_else(|| malformed("no tokenizer.ggml.merges"))?;
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    for (id, t) in tokens.iter().enumerate() {
        let t = t
            .as_str()
            .ok_or_else(|| malformed("a token that is not text"))?;
        vocab.insert(t.to_string(), id.into());
        let kind = token_type(meta, id);
        if kind == CONTROL || kind == USER_DEFINED {
            added.push(json!({
                "id": id, "content": t, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": kind == CONTROL,
            }));
        }
    }
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false,
    });
    let post = start_token(meta, tokens, false).unwrap_or_else(|| byte_level.clone());
    Ok(Some(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": if nfc { json!({"type": "NFC"}) } else { Value::Null },
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": false},
            byte_level.clone(),
        ]},
        "post_processor": post,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": matches!(meta["tokenizer.ggml.pre"].as_str(), Some("llama-bpe" | "llama3" | "qwen4")),
            "vocab": vocab,
            "merges": merges,
        },
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_map_by_architecture() {
        assert_eq!(
            hf_name("qwen3", "blk.3.attn_k_norm.weight").unwrap(),
            "model.layers.3.self_attn.k_norm.weight"
        );
        assert_eq!(
            hf_name("llama", "blk.0.ffn_norm.weight").unwrap(),
            "model.layers.0.post_attention_layernorm.weight"
        );
        for (gguf, hf) in [
            ("ssm_a", "linear_attn.A_log"),
            ("ssm_dt.bias", "linear_attn.dt_bias"),
            ("attn_gate.weight", "linear_attn.in_proj_z.weight"),
            (
                "post_attention_norm.weight",
                "post_attention_layernorm.weight",
            ),
        ] {
            let got = hf_name("qwen35", &format!("blk.2.{gguf}")).unwrap();
            assert_eq!(got, format!("model.layers.2.{hf}"));
        }
        assert_eq!(
            hf_name("gemma3", "blk.0.ffn_norm.weight").unwrap(),
            "model.layers.0.pre_feedforward_layernorm.weight"
        );
        assert_eq!(
            hf_name("gemma3", "blk.1.post_attention_norm.weight").unwrap(),
            "model.layers.1.post_attention_layernorm.weight"
        );
        assert_eq!(
            hf_name("qwen2", "blk.0.attn_q.bias").unwrap(),
            "model.layers.0.self_attn.q_proj.bias"
        );
        for (gguf, hf) in [
            ("indexer.q_proj", "self_attn.indexer.q_proj"),
            ("hc_attn_down_inject", "attn_hyper_connection.down_inject"),
            ("ple_norm_conv", "ple.norm_conv"),
            ("ssm_out", "linear_attn.out_proj"),
        ] {
            let got = hf_name(QWEN4, &format!("blk.3.{gguf}.weight")).unwrap();
            assert_eq!(got, format!("model.layers.3.{hf}.weight"));
            assert!(hf_name("qwen3", &format!("blk.3.{gguf}.weight")).is_none());
        }
        assert_eq!(
            hf_name("qwen3next", "blk.0.ssm_in.weight").unwrap(),
            "model.layers.0.linear_attn.in_proj_qkvz.weight"
        );
        assert_eq!(
            hf_name(MISTRAL3, "blk.2.ffn_norm.weight").unwrap(),
            "model.layers.2.post_attention_layernorm.weight"
        );
        assert_eq!(
            hf_name(MISTRAL4, "blk.2.attn_kv_a_mqa.weight").unwrap(),
            "model.layers.2.self_attn.kv_a_proj_with_mqa.weight"
        );
        assert!(hf_name(MISTRAL3, "blk.2.attn_kv_a_mqa.weight").is_none());
        assert!(hf_name("llama", "blk.0.post_ffw_norm.weight").is_none());
        assert!(hf_name("llama", "something.else").is_none());
    }

    #[test]
    fn unpermute_puts_each_heads_halves_back_together() {
        // 2 heads of 4 rows, one byte a row: GGUF order (h, j, p).
        let gguf: Vec<u8> = vec![0, 2, 1, 3, 4, 6, 5, 7];
        assert_eq!(
            unpermute(&gguf, &[8, 1], 2).unwrap(),
            vec![0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert!(unpermute(&gguf, &[8, 1], 3).is_err());
    }

    #[test]
    fn a_normal_distribution_s_shares_are_the_tables() {
        for (x, share) in [
            (0.0, 0.5),
            (1.644_853_6, 0.95),
            (-1.0, 0.158_655),
            (3.0, 0.998_65),
        ] {
            assert_eq!(normal_share(x), share, "{x}");
        }
    }

    #[test]
    fn a_split_model_is_all_of_its_files() {
        let dir = std::env::temp_dir().join(format!("attunellm-parts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let at = |name: &str| dir.join(name);
        let alone = at("m-Q4_K_M.gguf");
        assert_eq!(gguf_parts(&alone).unwrap(), [alone]);
        std::fs::write(at("m-00001-of-00002.gguf"), "").unwrap();
        let e = gguf_parts(&at("m-00001-of-00002.gguf")).unwrap_err();
        assert!(e.to_string().contains("m-00002-of-00002.gguf"), "{e}");
        std::fs::write(at("m-00002-of-00002.gguf"), "").unwrap();
        let all = gguf_parts(&at("m-00002-of-00002.gguf")).unwrap();
        assert_eq!(
            all,
            ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"].map(at)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_known_pre_tokenizer_has_its_regex() {
        assert!(pre_tokenizer("qwen2").unwrap().1);
        assert!(pre_tokenizer("llama-bpe").is_some());
        assert!(pre_tokenizer("made-up").is_none());
    }
}
