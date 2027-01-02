//! llama.cpp's second file of a model that sees or hears (`mmproj-*.gguf`):
//! its towers, apart from the decoder's file, under Hugging Face's names and
//! with the `config.json` they would have there.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use attunellm_core::{NumberFormat, TensorInfo, WeightError, WeightSource, load_f32};
use attunellm_quant::DequantRegistry;
use serde_json::{Value, json};

use crate::WeightFile;
use crate::gguf_model::unpermute;

/// The towers' tensors under Hugging Face's names.
pub struct MmprojWeights {
    file: WeightFile,
    infos: Vec<TensorInfo>,
    /// Hugging Face's name → the file's.
    names: HashMap<String, String>,
    /// The f32 values of tensors llama.cpp's converter changed, as they were.
    changed: HashMap<String, Vec<u8>>,
    config: Value,
    preprocessor: Value,
}

fn wrong(what: impl Into<String>) -> WeightError {
    WeightError::Malformed(what.into())
}

/// The `mmproj` file among a model's others in `dir`: the f16 one if there
/// are several, which are the same weights.
pub fn find_mmproj(dir: &Path) -> Option<PathBuf> {
    let name = |p: &Path| {
        let name = p.file_name().unwrap_or_default();
        name.to_string_lossy().to_lowercase()
    };
    let mut all: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| is_mmproj(p))
        .collect();
    all.sort_by_key(|p| {
        let name = name(p);
        let bf16 = name.contains("bf16");
        (!name.contains("f16"), bf16, name)
    });
    all.into_iter().next()
}

/// Whether a file's name says that it holds a model's towers alone.
pub fn is_mmproj(path: &Path) -> bool {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let name = name.to_lowercase();
    name.contains("mmproj") && name.ends_with(".gguf")
}

/// Names of parts of SigLIP's and Gemma 4's layers: the file's, and Hugging
/// Face's.
const SIGLIP_PARTS: [(&str, &str); 8] = [
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_out", "self_attn.out_proj"),
    ("ln1", "layer_norm1"),
    ("ln2", "layer_norm2"),
    ("ffn_up", "mlp.fc1"),
    ("ffn_down", "mlp.fc2"),
];
const GEMMA4_EYE: [(&str, &str); 13] = [
    ("attn_q", "self_attn.q_proj.linear"),
    ("attn_k", "self_attn.k_proj.linear"),
    ("attn_v", "self_attn.v_proj.linear"),
    ("attn_out", "self_attn.o_proj.linear"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("ffn_gate", "mlp.gate_proj.linear"),
    ("ffn_up", "mlp.up_proj.linear"),
    ("ffn_down", "mlp.down_proj.linear"),
    ("ln1", "input_layernorm"),
    ("attn_post_norm", "post_attention_layernorm"),
    ("ln2", "pre_feedforward_layernorm"),
    ("ffn_post_norm", "post_feedforward_layernorm"),
];
const GEMMA4_EAR: [(&str, &str); 22] = [
    ("ffn_norm", "feed_forward1.pre_layer_norm"),
    ("ffn_up", "feed_forward1.ffw_layer_1.linear"),
    ("ffn_down", "feed_forward1.ffw_layer_2.linear"),
    ("ffn_post_norm", "feed_forward1.post_layer_norm"),
    ("ffn_norm_1", "feed_forward2.pre_layer_norm"),
    ("ffn_up_1", "feed_forward2.ffw_layer_1.linear"),
    ("ffn_down_1", "feed_forward2.ffw_layer_2.linear"),
    ("ffn_post_norm_1", "feed_forward2.post_layer_norm"),
    ("attn_pre_norm", "norm_pre_attn"),
    ("attn_post_norm", "norm_post_attn"),
    ("ln2", "norm_out"),
    ("attn_q", "self_attn.q_proj.linear"),
    ("attn_k", "self_attn.k_proj.linear"),
    ("attn_v", "self_attn.v_proj.linear"),
    ("attn_out", "self_attn.post.linear"),
    ("attn_k_rel", "self_attn.relative_k_proj"),
    ("per_dim_scale", "self_attn.per_dim_scale"),
    ("norm_conv", "lconv1d.conv_norm"),
    ("conv_norm", "lconv1d.pre_layer_norm"),
    ("conv_pw1", "lconv1d.linear_start.linear"),
    ("conv_pw2", "lconv1d.linear_end.linear"),
    ("conv_dw", "lconv1d.depthwise_conv1d"),
];
/// What of Gemma 4's is in no layer.
const GEMMA4_REST: [(&str, &str); 17] = [
    ("mm.input_projection", "embed_vision.embedding_projection"),
    ("mm.a.input_projection", "embed_audio.embedding_projection"),
    ("v.patch_embd", "vision_tower.patch_embedder.input_proj"),
    (
        "v.position_embd",
        "vision_tower.patch_embedder.position_embedding_table",
    ),
    ("v.std_bias", "vision_tower.std_bias"),
    ("v.std_scale", "vision_tower.std_scale"),
    (
        "a.conv1d.0",
        "audio_tower.subsample_conv_projection.layer0.conv",
    ),
    (
        "a.conv1d.0.norm",
        "audio_tower.subsample_conv_projection.layer0.norm",
    ),
    (
        "a.conv1d.1",
        "audio_tower.subsample_conv_projection.layer1.conv",
    ),
    (
        "a.conv1d.1.norm",
        "audio_tower.subsample_conv_projection.layer1.norm",
    ),
    (
        "a.input_projection",
        "audio_tower.subsample_conv_projection.input_proj_linear",
    ),
    ("a.pre_encode.out", "audio_tower.output_proj"),
    // Without a tower.
    ("uv.patch_embd", "vision_embedder.patch_dense"),
    ("uv.position_embd", "vision_embedder.pos_embedding"),
    ("uv.patch_norm.1", "vision_embedder.patch_ln1"),
    ("uv.patch_norm.2", "vision_embedder.patch_ln2"),
    ("uv.patch_norm.3", "vision_embedder.pos_norm"),
];

const PIXTRAL_PARTS: [(&str, &str); 9] = [
    ("attn_q", "attention.q_proj"),
    ("attn_k", "attention.k_proj"),
    ("attn_v", "attention.v_proj"),
    ("attn_out", "attention.o_proj"),
    ("ln1", "attention_norm"),
    ("ln2", "ffn_norm"),
    ("ffn_gate", "feed_forward.gate_proj"),
    ("ffn_up", "feed_forward.up_proj"),
    ("ffn_down", "feed_forward.down_proj"),
];
const PIXTRAL_REST: [(&str, &str); 6] = [
    ("v.patch_embd", "vision_tower.patch_conv"),
    ("v.pre_ln", "vision_tower.ln_pre"),
    ("mm.input_norm", "multi_modal_projector.norm"),
    (
        "mm.patch_merger",
        "multi_modal_projector.patch_merger.merging_layer",
    ),
    ("mm.1", "multi_modal_projector.linear_1"),
    ("mm.2", "multi_modal_projector.linear_2"),
];

const QWEN_PARTS: [(&str, &str); 6] = [
    ("attn_qkv", "attn.qkv"),
    ("attn_out", "attn.proj"),
    ("ln1", "norm1"),
    ("ln2", "norm2"),
    ("ffn_up", "mlp.linear_fc1"),
    ("ffn_down", "mlp.linear_fc2"),
];
const QWEN25_PARTS: [(&str, &str); 6] = [
    ("attn_out", "attn.proj"),
    ("ln1", "norm1"),
    ("ln2", "norm2"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
];

fn lookup(table: &[(&str, &'static str)], name: &str) -> Option<&'static str> {
    table.iter().find(|(n, _)| *n == name).map(|(_, to)| *to)
}

/// Layer and part of `{tower}.blk.3.attn_q`.
fn in_layer<'a>(stem: &'a str, tower: &str) -> Option<(&'a str, &'a str)> {
    stem.strip_prefix(tower)?
        .strip_prefix(".blk.")?
        .split_once('.')
}

/// SigLIP's tensor `name` of the file in Hugging Face's words; `up_first`:
/// whether `ffn_up` is the feed-forward's first matrix, which in files made
/// before llama.cpp settled it is `ffn_down`.
fn siglip_name(name: &str, up_first: bool) -> Option<String> {
    let tower = "vision_tower.vision_model.";
    let (stem, kind) = name.rsplit_once('.')?;
    Some(match stem {
        "mm.input_projection" => "multi_modal_projector.mm_input_projection_weight".to_string(),
        "mm.soft_emb_norm" => format!("multi_modal_projector.mm_soft_emb_norm.{kind}"),
        "v.patch_embd" => format!("{tower}embeddings.patch_embedding.{kind}"),
        "v.position_embd" => format!("{tower}embeddings.position_embedding.{kind}"),
        "v.post_ln" => format!("{tower}post_layernorm.{kind}"),
        _ => {
            let (layer, part) = in_layer(stem, "v")?;
            let part = match part {
                "ffn_up" if !up_first => "ffn_down",
                "ffn_down" if !up_first => "ffn_up",
                part => part,
            };
            let part = lookup(&SIGLIP_PARTS, part)?;
            format!("{tower}encoder.layers.{layer}.{part}.{kind}")
        }
    })
}

/// A Pixtral tower's tensor `name` in Hugging Face's words. None for the
/// embedding of `[IMG_BREAK]`, which is the decoder's too.
fn pixtral_name(name: &str) -> Option<String> {
    let (stem, kind) = name.rsplit_once('.')?;
    Some(match in_layer(stem, "v") {
        Some((layer, part)) => {
            let part = lookup(&PIXTRAL_PARTS, part)?;
            format!("vision_tower.transformer.layers.{layer}.{part}.{kind}")
        }
        None => format!("{}.{kind}", lookup(&PIXTRAL_REST, stem)?),
    })
}

/// A Qwen's tensor `name` in Hugging Face's words; `old`: of Qwen2.5-VL;
/// `deep`: the layers whose rows go to the decoder's first. None for what
/// `fused` puts together.
fn qwen_name(name: &str, old: bool, deep: &[usize]) -> Option<String> {
    let (stem, kind) = name.rsplit_once('.')?;
    let (parts, norm, fc) = match old {
        true => (&QWEN25_PARTS, "ln_q", ["mlp.0", "mlp.2"]),
        false => (&QWEN_PARTS, "norm", ["linear_fc1", "linear_fc2"]),
    };
    let part = if let Some((layer, part)) = in_layer(stem, "v") {
        format!("blocks.{layer}.{}", lookup(parts, part)?)
    } else if let Some(rest) = stem.strip_prefix("v.deepstack.") {
        let (layer, part) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let at = deep.iter().position(|&l| l == layer)?;
        let part = lookup(
            &[
                ("norm", "norm"),
                ("fc1", "linear_fc1"),
                ("fc2", "linear_fc2"),
            ],
            part,
        )?;
        format!("deepstack_merger_list.{at}.{part}")
    } else {
        match stem {
            "v.patch_embd" if kind == "bias" => "patch_embed.proj".to_string(),
            "v.position_embd" => "pos_embed".to_string(),
            "v.post_ln" => format!("merger.{norm}"),
            "mm.0" => format!("merger.{}", fc[0]),
            "mm.2" => format!("merger.{}", fc[1]),
            _ => return None,
        }
    };
    Some(format!("model.visual.{part}.{kind}"))
}

/// What llama.cpp's converter took apart of a Qwen's eye, together again: the
/// patch filter's two frames, and Qwen2.5-VL's queries, keys and values.
fn fused(file: &WeightFile, config: &Value) -> Result<Vec<(String, Changed)>, WeightError> {
    let registry = DequantRegistry::with_defaults();
    let read = |name: &str| load_f32(file, &registry, name);
    let mut out = Vec::new();
    let first = "v.patch_embd.weight";
    let shape = &file.tensor_info(first)?.shape;
    let [d, colours, high, wide] = shape[..] else {
        return Err(wrong(format!("{first}: {shape:?}")));
    };
    let frames = [read(first)?, read("v.patch_embd.weight.1")?];
    let area = high * wide;
    let mut values = Vec::with_capacity(2 * d * colours * area);
    for at in (0..d * colours).map(|i| i * area) {
        for frame in &frames {
            let some = frame.get(at..at + area);
            values.extend_from_slice(some.ok_or_else(|| wrong("frames of two sizes"))?);
        }
    }
    let shape = vec![d, colours, 2, high, wide];
    let name = "model.visual.patch_embed.proj.weight".to_string();
    out.push((name, Changed { values, shape }));
    let layers = config["vision_config"]["depth"].as_u64().unwrap_or(0);
    for l in 0..layers {
        for (kind, width) in [("weight", Some(d)), ("bias", None)] {
            let name = |part: &str| format!("v.blk.{l}.attn_{part}.{kind}");
            if file.tensor_info(&name("q")).is_err() {
                continue; // as Hugging Face has them already
            }
            let values = [read(&name("q"))?, read(&name("k"))?, read(&name("v"))?].concat();
            let shape = [Some(3 * d), width].into_iter().flatten().collect();
            let name = format!("model.visual.blocks.{l}.attn.qkv.{kind}");
            out.push((name, Changed { values, shape }));
        }
    }
    Ok(out)
}

/// Gemma 4's tensor `name` in Hugging Face's words; `bare`: of the model
/// without towers.
fn gemma4_name(name: &str, bare: bool) -> Option<String> {
    if let Some(name) = name.strip_prefix("v.std_") {
        return Some(format!("model.vision_tower.std_{name}"));
    }
    let (stem, kind) = name.rsplit_once('.')?;
    let part = if let Some((layer, part)) = in_layer(stem, "v") {
        format!(
            "vision_tower.encoder.layers.{layer}.{}",
            lookup(&GEMMA4_EYE, part)?
        )
    } else if let Some((layer, part)) = in_layer(stem, "a") {
        format!("audio_tower.layers.{layer}.{}", lookup(&GEMMA4_EAR, part)?)
    } else {
        let apart = format!("u{stem}");
        let stem = if bare && stem.starts_with("v.") {
            &apart
        } else {
            stem
        };
        lookup(&GEMMA4_REST, stem)?.to_string()
    };
    // A matrix's bounds are its own, not its `linear`'s; some tensors have no
    // kind in their names.
    let (whole, kind) = match kind {
        "weight"
            if part.ends_with("per_dim_scale") || part.ends_with("position_embedding_table") =>
        {
            (part.as_str(), None)
        }
        "weight" if part.ends_with("pos_embedding") => (part.as_str(), None),
        "weight" | "bias" => (part.as_str(), Some(kind)),
        bound => (part.strip_suffix(".linear")?, Some(bound)),
    };
    Some(match kind {
        Some(kind) => format!("model.{whole}.{kind}"),
        None => format!("model.{whole}"),
    })
}

/// A tensor's values that are not as Hugging Face has them, and their shape
/// there.
struct Changed {
    values: Vec<f32>,
    shape: Vec<usize>,
}

/// Columns in the order red, green, blue of each pixel, from all red, all
/// green, all blue (`turn`: each row of `w`).
fn pixels_together(w: &[f32], values: usize) -> Vec<f32> {
    let pixels = (values / 3).max(1);
    let value = |row: &[f32], i: usize| row[i % 3 * pixels + i / 3];
    w.chunks_exact(values.max(1))
        .flat_map(|row| (0..row.len()).map(|i| value(row, i)).collect::<Vec<f32>>())
        .collect()
}

/// What llama.cpp's converter changed in `name`'s values (`shape`: the file's),
/// undone.
fn undo(
    name: &str,
    shape: &[usize],
    read: impl FnOnce() -> Result<Vec<f32>, WeightError>,
) -> Result<Option<Changed>, WeightError> {
    let values: usize = shape.iter().skip(1).product();
    let changed = |values, shape| Ok(Some(Changed { values, shape }));
    if name.ends_with("mm_soft_emb_norm.weight") {
        return changed(read()?.iter().map(|v| v - 1.0).collect(), shape.to_vec());
    }
    if name.ends_with("per_dim_scale") {
        // Through softplus already.
        let inverse = |v: &f32| f64::from(*v).exp_m1().ln() as f32;
        return changed(read()?.iter().map(inverse).collect(), shape.to_vec());
    }
    if name.ends_with("patch_embedder.input_proj.weight") {
        return changed(pixels_together(&read()?, values), vec![shape[0], values]);
    }
    if name.ends_with("patch_dense.weight") {
        return changed(pixels_together(&read()?, values), shape.to_vec());
    }
    if name.contains("patch_ln1.") {
        return changed(pixels_together(&read()?, shape[0]), shape.to_vec());
    }
    if name.ends_with("pos_embedding")
        && let [axes, rows, d] = *shape
    {
        let all = read()?;
        let row = |i: usize| &all[(i % axes * rows + i / axes) * d..][..d];
        let turned = (0..axes * rows).flat_map(row).copied().collect();
        return changed(turned, vec![rows, axes, d]);
    }
    if name.ends_with("depthwise_conv1d.weight")
        && let [d, taps] = *shape
    {
        return changed(read()?, vec![d, 1, taps]);
    }
    Ok(None)
}

impl MmprojWeights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        let file = WeightFile::open(path)?;
        let meta = file
            .gguf_metadata()
            .ok_or_else(|| wrong("not a GGUF file"))?
            .clone();
        let kind = meta["clip.vision.projector_type"]
            .as_str()
            .or(meta["clip.projector_type"].as_str())
            .unwrap_or("?")
            .to_string();
        let (config, preprocessor) = match kind.as_str() {
            "gemma3" => gemma3_config(&meta)?,
            "gemma4v" | "gemma4uv" => (
                gemma4_config(&meta, &file, kind == "gemma4uv")?,
                Value::Null,
            ),
            "pixtral" => pixtral_config(&meta, &file)?,
            QWEN3 | QWEN25 => qwen_config(&meta, &file, kind == QWEN25)?,
            _ => {
                return Err(wrong(format!(
                    "an mmproj file for `{kind}` models, which are not read here"
                )));
            }
        };
        let width = config["vision_config"]["hidden_size"].as_u64();
        let first = file.tensor_info("v.blk.0.ffn_up.weight");
        let up_first = first.is_ok_and(|t| t.shape.last().map(|&d| d as u64) == width);
        let deep = config["vision_config"]["deepstack_visual_indexes"].as_array();
        let deep = deep.into_iter().flatten().filter_map(Value::as_u64);
        let deep: Vec<usize> = deep.map(|l| l as usize).collect();
        let registry = DequantRegistry::with_defaults();
        let (mut infos, mut names) = (Vec::new(), HashMap::new());
        let mut changed = HashMap::new();
        for info in file.tensors() {
            let name = match kind.as_str() {
                "gemma3" => siglip_name(&info.name, up_first),
                "pixtral" => pixtral_name(&info.name),
                QWEN3 | QWEN25 => qwen_name(&info.name, kind == QWEN25, &deep),
                _ => gemma4_name(&info.name, kind == "gemma4uv"),
            };
            let Some(name) = name else { continue };
            // Queries and keys in the order of llama.cpp's rotary, as in its
            // files of a `llama`.
            if kind == "pixtral"
                && let Some("q_proj.weight" | "k_proj.weight") =
                    name.rsplit_once("attention.").map(|(_, part)| part)
            {
                let heads = number(&meta, "vision.attention.head_count")? as usize;
                let bytes = file.tensor_bytes(&info.name)?;
                changed.insert(name.clone(), unpermute(bytes, &info.shape, heads)?);
            }
            let read = || load_f32(&file, &registry, &info.name);
            let (format, shape) = match undo(&name, &info.shape, read)? {
                Some(c) => {
                    let bytes = c.values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    changed.insert(name.clone(), bytes);
                    (NumberFormat::F32, c.shape)
                }
                None => (info.format, info.shape.clone()),
            };
            infos.push(TensorInfo {
                name: name.clone(),
                format,
                shape,
            });
            names.insert(name, info.name.clone());
        }
        if [QWEN3, QWEN25].contains(&kind.as_str()) {
            for (name, c) in fused(&file, &config)? {
                let bytes = c.values.iter().flat_map(|v| v.to_le_bytes()).collect();
                changed.insert(name.clone(), bytes);
                infos.push(TensorInfo {
                    name,
                    format: NumberFormat::F32,
                    shape: c.shape,
                });
            }
        }
        Ok(Self {
            file,
            infos,
            names,
            changed,
            config,
            preprocessor,
        })
    }

    /// The `config.json` of a model with these towers, without what is the
    /// decoder's.
    pub fn config(&self) -> &Value {
        &self.config
    }

    /// Its `preprocessor_config.json`; null where the model's own defaults
    /// say it all.
    pub fn preprocessor(&self) -> &Value {
        &self.preprocessor
    }
}

fn number(meta: &Value, key: &str) -> Result<u64, WeightError> {
    let n = meta[&format!("clip.{key}")].as_u64();
    n.ok_or_else(|| wrong(format!("no clip.{key}")))
}

fn gemma3_config(meta: &Value) -> Result<(Value, Value), WeightError> {
    let number = |key: &str| number(meta, &format!("vision.{key}"));
    let (size, patch) = (number("image_size")?, number("patch_size")?.max(1));
    let pool = number("projector.scale_factor").unwrap_or(4).max(1);
    let side = size / patch / pool;
    let config = json!({
        "model_type": "gemma3",
        "mm_tokens_per_image": side * side,
        "text_config": {"hidden_size": number("projection_dim")?},
        "vision_config": {
            "hidden_size": number("embedding_length")?, "image_size": size, "patch_size": patch,
            "intermediate_size": number("feed_forward_length")?,
            "num_attention_heads": number("attention.head_count")?,
            "num_hidden_layers": number("block_count")?,
            "layer_norm_eps": meta["clip.vision.attention.layer_norm_epsilon"],
        },
    });
    let preprocessor = json!({
        "size": {"height": size, "width": size}, "resample": 2, "do_normalize": true,
        "image_mean": meta["clip.vision.image_mean"], "image_std": meta["clip.vision.image_std"],
    });
    Ok((config, preprocessor))
}

/// Pixtral's; without a merging matrix, the first one's.
fn pixtral_config(meta: &Value, file: &WeightFile) -> Result<(Value, Value), WeightError> {
    let vision = |key: &str| number(meta, &format!("vision.{key}"));
    let has = |name: &str| file.tensor_info(name).is_ok();
    // The metadata's projection_dim is some other width.
    let out = file.tensor_info("mm.2.weight")?.shape.first().copied();
    let act = |key: &str| meta[key] == true;
    let size = vision("image_size")?;
    let config = json!({
        "model_type": if has("mm.patch_merger.weight") { "mistral3" } else { "llava" },
        "spatial_merge_size": vision("spatial_merge_size").unwrap_or(2),
        "multimodal_projector_bias": has("mm.1.bias"),
        "projector_hidden_act": "gelu",
        "text_config": {
            "hidden_size": out,
            "rms_norm_eps": meta["clip.vision.attention.layer_norm_epsilon"],
        },
        "vision_config": {
            "model_type": "pixtral",
            "hidden_size": vision("embedding_length")?, "image_size": size,
            "patch_size": vision("patch_size")?,
            "intermediate_size": vision("feed_forward_length")?,
            "num_attention_heads": vision("attention.head_count")?,
            "num_hidden_layers": vision("block_count")?,
            "rope_theta": meta["clip.rope.freq_base"].as_f64().unwrap_or(10_000.0),
            "hidden_act": if act("clip.use_gelu") { "gelu" } else { "silu" },
        },
    });
    let preprocessor = json!({
        "size": {"longest_edge": size}, "resample": 3, "do_normalize": true,
        "image_mean": meta["clip.vision.image_mean"], "image_std": meta["clip.vision.image_std"],
    });
    Ok((config, preprocessor))
}

/// Qwen's eyes by llama.cpp's names.
const QWEN3: &str = "qwen3vl_merger";
const QWEN25: &str = "qwen2.5vl_merger";

fn qwen_config(meta: &Value, file: &WeightFile, old: bool) -> Result<(Value, Value), WeightError> {
    let vision = |key: &str| number(meta, &format!("vision.{key}"));
    let first = |name: &str| {
        let shape = file.tensor_info(name).map(|t| t.shape.first().copied());
        shape.ok().flatten()
    };
    let layers = vision("block_count")?;
    let mut eye = json!({
        "depth": layers, "hidden_size": vision("embedding_length")?,
        "intermediate_size": vision("feed_forward_length")?,
        "num_heads": vision("attention.head_count")?,
        "patch_size": vision("patch_size")?,
        "spatial_merge_size": vision("spatial_merge_size").unwrap_or(2),
        "out_hidden_size": first("mm.2.weight"),
    });
    if old {
        // In the newer files the layers themselves, in others their distance.
        let every = vision("n_wa_pattern").unwrap_or(8).max(1);
        let said = meta["clip.vision.wa_layer_indexes"].as_array();
        let whole = said.map_or_else(
            || (1..=layers / every).map(|n| n * every - 1).collect(),
            |all| all.iter().filter_map(Value::as_u64).collect::<Vec<_>>(),
        );
        eye["fullatt_block_indexes"] = whole.into();
        let patch = vision("patch_size")?;
        eye["window_size"] = vision("window_size").unwrap_or(8 * patch).into();
    } else {
        eye["num_position_embeddings"] = first("v.position_embd.weight").into();
        let deep = meta["clip.vision.is_deepstack_layers"].as_array();
        let deep = deep.into_iter().flatten().enumerate();
        let deep = deep.filter(|(_, v)| **v == true).map(|(l, _)| l);
        eye["deepstack_visual_indexes"] = deep.collect::<Vec<_>>().into();
    }
    let config = json!({
        "model_type": if old { "qwen2_5_vl" } else { "qwen3_vl" }, "vision_config": eye,
    });
    let preprocessor = json!({
        "image_mean": meta["clip.vision.image_mean"], "image_std": meta["clip.vision.image_std"],
        "min_pixels": meta["clip.vision.image_min_pixels"],
        "max_pixels": meta["clip.vision.image_max_pixels"],
    });
    Ok((config, preprocessor))
}

/// What the file does not say is the same in every Gemma 4.
fn gemma4_config(meta: &Value, file: &WeightFile, bare: bool) -> Result<Value, WeightError> {
    let vision = |key: &str| number(meta, &format!("vision.{key}"));
    let shape = |name: &str| file.tensor_info(name).ok().map(|t| t.shape.clone());
    let first = |name: &str| shape(name).and_then(|s| s.first().copied());
    let (d, patch) = (vision("embedding_length")?, vision("patch_size")?);
    let pool = vision("projector.scale_factor").unwrap_or(3);
    let eye = match bare {
        true => json!({
            "model_type": "gemma4_unified_vision", "mm_embed_dim": d, "patch_size": patch,
            "pooling_kernel_size": pool, "model_patch_size": patch * pool,
        }),
        false => json!({
            "model_type": "gemma4_vision", "hidden_size": d, "patch_size": patch,
            "pooling_kernel_size": pool, "intermediate_size": vision("feed_forward_length")?,
            "num_attention_heads": vision("attention.head_count")?,
            "num_hidden_layers": vision("block_count")?,
            "head_dim": first("v.blk.0.attn_q_norm.weight"),
            "standardize": shape("v.std_bias").is_some(),
            "use_clipped_linears": shape("v.blk.0.attn_q.input_max").is_some(),
        }),
    };
    let audio = |key: &str| number(meta, &format!("audio.{key}"));
    let ear = match (meta["clip.has_audio_encoder"] == true, bare) {
        (false, _) => Value::Null,
        (true, true) => json!({
            "model_type": "gemma4_unified_audio", "audio_embed_dim": audio("embedding_length")?,
        }),
        (true, false) => json!({
            "model_type": "gemma4_audio", "hidden_size": audio("embedding_length")?,
            "num_hidden_layers": audio("block_count")?,
            "num_attention_heads": audio("attention.head_count")?,
            "subsampling_conv_channels":
                [first("a.conv1d.0.weight"), first("a.conv1d.1.weight")],
            "conv_kernel_size": shape("a.blk.0.conv_dw.weight").and_then(|s| s.last().copied()),
            "output_proj_dims": first("a.pre_encode.out.bias"),
            "use_clipped_linears": shape("a.blk.0.attn_q.input_max").is_some(),
        }),
    };
    // No more than all in a row have places for.
    let places = shape("v.position_embd.weight").and_then(|s| s.get(1).copied());
    let side = if bare { 1 } else { pool.max(1) as usize };
    let most = 280.min(places.unwrap_or(0) / side);
    Ok(json!({
        "model_type": if bare { "gemma4_unified" } else { "gemma4" },
        "vision_soft_tokens_per_image": most,
        "text_config": {"hidden_size": vision("projection_dim")?},
        "vision_config": eye, "audio_config": ear,
    }))
}

impl WeightSource for MmprojWeights {
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }

    fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        if let Some(bytes) = self.changed.get(name) {
            return Ok(bytes);
        }
        let own = self.names.get(name);
        self.file
            .tensor_bytes(own.ok_or_else(|| WeightError::NotFound(name.to_string()))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_f16_file_is_found_among_others() {
        let dir = std::env::temp_dir().join(format!("attunellm-mmproj-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(find_mmproj(&dir), None);
        for name in [
            "model-Q4_K_M.gguf",
            "mmproj-F32.gguf",
            "mmproj-BF16.gguf",
            "mmproj-F16.gguf",
        ] {
            std::fs::write(dir.join(name), "").unwrap();
        }
        assert_eq!(find_mmproj(&dir), Some(dir.join("mmproj-F16.gguf")));
        std::fs::remove_file(dir.join("mmproj-F16.gguf")).unwrap();
        assert_eq!(find_mmproj(&dir), Some(dir.join("mmproj-BF16.gguf")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn old_files_have_their_feed_forwards_swapped() {
        let fc = |name: &str, up| siglip_name(name, up).unwrap();
        assert!(fc("v.blk.3.ffn_up.weight", true).ends_with("encoder.layers.3.mlp.fc1.weight"));
        assert!(fc("v.blk.3.ffn_up.bias", false).ends_with("encoder.layers.3.mlp.fc2.bias"));
        assert_eq!(siglip_name("v.class_embd", true), None);
        let bound = gemma4_name("a.blk.2.conv_pw1.input_max", false).unwrap();
        assert_eq!(
            bound,
            "model.audio_tower.layers.2.lconv1d.linear_start.input_max"
        );
        let mean = gemma4_name("v.std_bias", false).unwrap();
        assert_eq!(mean, "model.vision_tower.std_bias");
        let places = gemma4_name("v.position_embd.weight", true).unwrap();
        assert_eq!(places, "model.vision_embedder.pos_embedding");
    }
}
