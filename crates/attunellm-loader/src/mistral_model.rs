//! A model in Mistral's own format (`params.json`, `consolidated.safetensors`
//! and `tekken.json`, mistral-common's) as a Hugging Face model: its tensors
//! under Hugging Face's names, and a folder's `config.json`, `tokenizer.json`
//! and the rest made of its files. Some of Mistral's models come in no other:
//! Leanstral, the 4-bit Mistral Small 4, the first Pixtrals.
//!
//! Rotary turns neighbouring values here and halves of a head there, so rows
//! of the query and key projections stand in another order. `config.json` then
//! says `interleaved_rotary`, and the model puts a layer's in order as it
//! reads it; those of the eye, which are small, are put in order here.

use std::collections::HashMap;
use std::path::Path;

use attunellm_core::{RawTensor, SharedBytes, TensorInfo, WeightError, WeightSource};
use serde_json::{Value, json};

use crate::file::WeightFile;
use crate::gguf_model::unpermute;
use crate::sharded::ShardedWeights;

pub const PARAMS: &str = "params.json";
pub const TEKKEN: &str = "tekken.json";
const SINGLE: &str = "consolidated.safetensors";
const INDEX: &str = "consolidated.safetensors.index.json";

/// Whether the folder holds a model in Mistral's format and not in Hugging
/// Face's.
pub fn is_native(dir: &Path) -> bool {
    let has = |name: &str| dir.join(name).exists();
    has(PARAMS) && !has("config.json") && (has(SINGLE) || has(INDEX))
}

fn malformed(what: impl Into<String>) -> WeightError {
    WeightError::Malformed(what.into())
}

/// Parts of names, for Hugging Face's.
const PARTS: [(&str, &str); 12] = [
    ("wq", "q_proj"),
    ("wk", "k_proj"),
    ("wv", "v_proj"),
    ("wo", "o_proj"),
    ("w1", "gate_proj"),
    ("w2", "down_proj"),
    ("w3", "up_proj"),
    ("wq_a", "q_a_proj"),
    ("wq_b", "q_b_proj"),
    ("wkv_a_with_mqa", "kv_a_proj_with_mqa"),
    ("wkv_b", "kv_b_proj"),
    ("q_a_norm", "q_a_layernorm"),
];

/// What a tensor is called in Hugging Face's format.
fn hf_name(name: &str) -> Option<String> {
    let (stem, kind) = name.rsplit_once('.')?;
    let kind = match kind {
        "qscale_weight" => "weight_scale_inv",
        "qscale_act" => "activation_scale",
        other => other,
    };
    let part = |p: &str| -> String {
        let known = PARTS.iter().find(|(own, _)| *own == p).map(|(_, hf)| *hf);
        known
            .unwrap_or(if p == "kv_a_norm" {
                "kv_a_layernorm"
            } else {
                p
            })
            .to_string()
    };
    let parts = |rest: &str| rest.split('.').map(part).collect::<Vec<_>>().join(".");
    let fixed = match stem {
        "norm" => Some("model.norm".to_string()),
        "output" => Some("lm_head".to_string()),
        "tok_embeddings" => Some("model.embed_tokens".to_string()),
        "vision_encoder.ln_pre" | "vision_encoder.patch_conv" => {
            Some(stem.replace("vision_encoder", "vision_tower"))
        }
        "vision_language_adapter.w_in" => Some("multi_modal_projector.linear_1".to_string()),
        "vision_language_adapter.w_out" => Some("multi_modal_projector.linear_2".to_string()),
        "pre_mm_projector_norm" => Some("multi_modal_projector.norm".to_string()),
        "patch_merger.merging_layer" => {
            Some("multi_modal_projector.patch_merger.merging_layer".to_string())
        }
        _ => None,
    };
    let stem = if let Some(fixed) = fixed {
        fixed
    } else if let Some(rest) = stem.strip_prefix("vision_encoder.transformer.layers.") {
        format!("vision_tower.transformer.layers.{}", parts(rest))
    } else {
        let (layer, rest) = stem.strip_prefix("layers.")?.split_once('.')?;
        let rest = match rest.split_once('.').unwrap_or((rest, "")) {
            ("attention_norm", _) => "input_layernorm".to_string(),
            ("ffn_norm", _) => "post_attention_layernorm".to_string(),
            ("attention", rest) => format!("self_attn.{}", parts(rest)),
            ("feed_forward", rest) => format!("mlp.{}", parts(rest)),
            ("gate" | "experts" | "shared_experts", _) => format!("mlp.{}", parts(rest)),
            _ => return None,
        };
        format!("model.layers.{layer}.{rest}")
    };
    Some(format!("{stem}.{kind}"))
}

/// The tensors of a model in Mistral's format under Hugging Face's names.
pub struct MistralWeights {
    file: Box<dyn WeightSource>,
    infos: Vec<TensorInfo>,
    /// Hugging Face's name → this file's.
    names: HashMap<String, String>,
    at: HashMap<String, usize>,
    /// The eye's queries and keys, their rows in Hugging Face's order.
    reordered: HashMap<String, Vec<u8>>,
}

impl MistralWeights {
    pub fn open(dir: &Path) -> Result<Self, WeightError> {
        let text = std::fs::read_to_string(dir.join(PARAMS))?;
        let params: Value =
            serde_json::from_str(&text).map_err(|e| malformed(format!("{PARAMS}: {e}")))?;
        let (file, all): (Box<dyn WeightSource>, Vec<String>) = if dir.join(INDEX).exists() {
            let all = ShardedWeights::open_index(dir, INDEX)?;
            let names = all.names().map(str::to_string).collect();
            (Box::new(all), names)
        } else {
            let one = WeightFile::open(dir.join(SINGLE))?;
            let known = one.tensors().iter().map(|t| t.name.clone());
            let names = known.chain(one.raw_names().map(str::to_string)).collect();
            (Box::new(one), names)
        };
        let eye_heads = params["vision_encoder"]["num_attention_heads"].as_u64();
        let (mut infos, mut names) = (Vec::new(), HashMap::new());
        let (mut at, mut reordered) = (HashMap::new(), HashMap::new());
        for own in all {
            let hf = hf_name(&own).ok_or_else(|| WeightError::Unsupported {
                tensor: own.clone(),
                kind: "a tensor with no place in a Mistral model".to_string(),
            })?;
            if let Ok(info) = file.tensor_info(&own) {
                let eye = hf.starts_with("vision_tower.");
                if eye && (hf.contains(".q_proj.") || hf.contains(".k_proj.")) {
                    let heads = eye_heads.ok_or_else(|| malformed("an eye without heads"))?;
                    let bytes = file.tensor_bytes(&own)?;
                    let bytes = unpermute(bytes, &info.shape, heads as usize)?;
                    reordered.insert(hf.clone(), bytes);
                }
                at.insert(hf.clone(), infos.len());
                infos.push(TensorInfo {
                    name: hf.clone(),
                    ..info.clone()
                });
            }
            names.insert(hf, own);
        }
        Ok(Self {
            file,
            infos,
            names,
            at,
            reordered,
        })
    }

    fn own(&self, name: &str) -> Result<&str, WeightError> {
        let own = self.names.get(name).map(String::as_str);
        own.ok_or_else(|| WeightError::NotFound(name.to_string()))
    }
}

impl WeightSource for MistralWeights {
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }

    fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        match self.reordered.get(name) {
            Some(bytes) => Ok(bytes),
            None => self.file.tensor_bytes(self.own(name)?),
        }
    }

    fn tensor_info(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        let at = self.at.get(name);
        at.map(|&i| &self.infos[i])
            .ok_or_else(|| WeightError::NotFound(name.to_string()))
    }

    fn int_tensor(&self, name: &str) -> Result<Vec<i64>, WeightError> {
        self.file.int_tensor(self.own(name)?)
    }

    fn shared_bytes(&self, name: &str) -> Result<SharedBytes, WeightError> {
        self.file.shared_bytes(self.own(name)?)
    }

    fn raw_tensor(&self, name: &str) -> Result<RawTensor<'_>, WeightError> {
        self.file.raw_tensor(self.own(name)?)
    }
}

/// The files of a Hugging Face model folder that Mistral's are turned into.
pub struct NativeFiles {
    pub config: Value,
    pub generation_config: Value,
    /// For a model that sees.
    pub preprocessor: Option<Value>,
    pub words: TekkenFiles,
}

/// A model's tokenizer as Hugging Face has it, and what goes with it.
pub struct TekkenFiles {
    /// `None` when the folder has a `tokenizer.json`.
    pub tokenizer: Option<Value>,
    pub tokenizer_config: Value,
    /// For a model that comes without a chat template.
    pub chat_template: Option<&'static str>,
}

fn parse(dir: &Path, name: &str) -> Result<Value, WeightError> {
    let text = std::fs::read_to_string(dir.join(name))?;
    serde_json::from_str(&text).map_err(|e| malformed(format!("{name}: {e}")))
}

/// What `dir`, in Mistral's format, is in Hugging Face's.
pub fn native_files(dir: &Path) -> Result<NativeFiles, WeightError> {
    let params = parse(dir, PARAMS)?;
    let eye = params.get("vision_encoder").filter(|v| v.is_object());
    Ok(NativeFiles {
        config: config(&params)?,
        generation_config: json!({"bos_token_id": 1, "eos_token_id": 2}),
        preprocessor: eye.map(|eye| {
            let side = eye.get("max_image_size").unwrap_or(&eye["image_size"]);
            json!({
                "image_processor_type": "PixtralImageProcessor",
                "patch_size": eye["patch_size"],
                "size": {"longest_edge": side},
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "rescale_factor": 1.0 / 255.0,
            })
        }),
        words: tekken_files(dir)?,
    })
}

/// What the `tekken.json` in `dir` is in Hugging Face's format.
pub fn tekken_files(dir: &Path) -> Result<TekkenFiles, WeightError> {
    let has = |name: &str| dir.join(name).exists();
    let tekken = match has(TEKKEN) {
        true => Some(parse(dir, TEKKEN)?),
        false => None,
    };
    Ok(TekkenFiles {
        tokenizer: match (&tekken, has("tokenizer.json")) {
            (Some(tekken), false) => Some(tokenizer(tekken)?),
            _ => None,
        },
        tokenizer_config: json!({"bos_token": "<s>", "eos_token": "</s>"}),
        chat_template: match tekken.as_ref().map_or(0, version) {
            _ if has("chat_template.jinja") || has("chat_template.json") => None,
            0..=3 => Some(include_str!("templates/tekken_v3.jinja")),
            _ => Some(include_str!("templates/tekken_v7.jinja")),
        },
    })
}

/// `config.json` from `params.json`.
fn config(params: &Value) -> Result<Value, WeightError> {
    let need = |name: &str| match &params[name] {
        Value::Null => Err(malformed(format!("{PARAMS} has no `{name}`"))),
        v => Ok(v.clone()),
    };
    let number = |v: &Value, or: f64| v.as_f64().unwrap_or(or);
    let latent = !params["kv_lora_rank"].is_null();
    let scaled = params.get("yarn").filter(|y| y.is_object());
    let longest = [&params["max_position_embeddings"], &params["max_seq_len"]];
    let mut text = json!({
        "hidden_size": need("dim")?,
        "num_hidden_layers": need("n_layers")?,
        "intermediate_size": need("hidden_dim")?,
        "num_attention_heads": need("n_heads")?,
        "num_key_value_heads": params.get("n_kv_heads").unwrap_or(&params["n_heads"]),
        "vocab_size": need("vocab_size")?,
        "rms_norm_eps": need("norm_eps")?,
        "rope_theta": number(&params["rope_theta"], 10_000.0),
        "max_position_embeddings": longest
            .into_iter()
            .find_map(Value::as_u64)
            .unwrap_or(128_000),
        "sliding_window": params["sliding_window"].as_u64(),
        "tie_word_embeddings": params["tied_embeddings"].as_bool().unwrap_or(false),
        "hidden_act": "silu",
        // Latent attention turns neighbours in both formats.
        "interleaved_rotary": !latent,
    });
    if let Some(head_dim) = params["head_dim"].as_u64() {
        text["head_dim"] = head_dim.into();
    }
    let scale = &params["llama_4_scaling"];
    let mut kind = match (latent, scale.is_object()) {
        (true, _) => "mistral4",
        (_, true) => "ministral3",
        _ => "mistral",
    };
    if scaled.is_some() || scale.is_object() {
        let yarn = scaled.unwrap_or(&Value::Null);
        // Its values grow with the text's length only if `apply_scale` says.
        let grows = yarn["apply_scale"].as_bool().unwrap_or(false);
        let original = [yarn, scale].map(|v| v["original_max_position_embeddings"].as_u64());
        text["rope_parameters"] = json!({
            "rope_type": if scaled.is_some() { "yarn" } else { "default" },
            "rope_theta": text["rope_theta"],
            "factor": scaled.map(|y| y["factor"].clone()),
            "beta_fast": scaled.map(|y| number(&y["beta"], 32.0)),
            "beta_slow": scaled.map(|y| number(&y["alpha"], 1.0)),
            "mscale": if grows { 0.0 } else { 1.0 },
            "mscale_all_dim": if grows { 0.0 } else { 1.0 },
            "original_max_position_embeddings": original.into_iter().flatten().next(),
            "llama_4_scaling_beta": scale["beta"].as_f64(),
        });
    }
    let moe = &params["moe"];
    if moe.is_object() {
        for (name, own) in [
            ("num_experts", "num_experts"),
            ("n_routed_experts", "num_experts"),
            ("num_local_experts", "num_experts"),
            ("num_experts_per_tok", "num_experts_per_tok"),
            ("n_shared_experts", "num_shared_experts"),
            ("moe_intermediate_size", "expert_hidden_dim"),
            ("first_k_dense_replace", "first_k_dense_replace"),
            ("n_group", "num_expert_groups"),
            ("topk_group", "num_expert_groups_per_tok"),
            ("routed_scaling_factor", "routed_scale"),
        ] {
            if !moe[own].is_null() {
                text[name] = moe[own].clone();
            }
        }
        if kind == "mistral" {
            kind = "mixtral";
        }
    }
    for name in [
        "q_lora_rank",
        "kv_lora_rank",
        "qk_rope_head_dim",
        "qk_nope_head_dim",
        "v_head_dim",
    ] {
        if !params[name].is_null() {
            text[name] = params[name].clone();
        }
    }
    text["model_type"] = kind.into();
    let quantization = if params["quantization_config"].is_object() {
        Some(params["quantization_config"].clone())
    } else {
        match params["quantization"]["qformat_weight"].as_str() {
            None => None,
            Some("fp8_e4m3") => Some(json!({
                "quant_method": "fp8", "activation_scheme": "static", "weight_block_size": null,
            })),
            Some(other) => {
                return Err(malformed(format!("weights stored as `{other}`")));
            }
        }
    };
    let eye = &params["vision_encoder"];
    let mut config = if eye.is_object() {
        let merges = eye["mm_projector_id"] == "patch_merge";
        json!({
            "model_type": if merges { "mistral3" } else { "llava" },
            "architectures": [if merges {
                "Mistral3ForConditionalGeneration"
            } else {
                "LlavaForConditionalGeneration"
            }],
            "image_token_index": eye["image_token_id"],
            "multimodal_projector_bias": eye["adapter_bias"].as_bool().unwrap_or(!merges),
            "projector_hidden_act": "gelu",
            "spatial_merge_size": eye["spatial_merge_size"].as_u64().unwrap_or(1),
            "vision_feature_layer": -1,
            "tie_word_embeddings": text["tie_word_embeddings"],
            "text_config": text,
            "vision_config": {
                "model_type": "pixtral",
                "hidden_size": eye["hidden_size"],
                "intermediate_size": eye["intermediate_size"],
                "num_hidden_layers": eye["num_hidden_layers"],
                "num_attention_heads": eye["num_attention_heads"],
                "num_channels": eye["num_channels"].as_u64().unwrap_or(3),
                "image_size": eye["image_size"],
                "patch_size": eye["patch_size"],
                "rope_theta": number(&eye["rope_theta"], 10_000.0),
                "hidden_act": "silu",
            },
        })
    } else {
        text
    };
    if let Some(quantization) = quantization {
        config["quantization_config"] = quantization;
    }
    Ok(config)
}

/// The first of the special tokens, in a `tekken.json` that does not list
/// them. The last three came with the seventh version.
const SPECIAL: [&str; 20] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[PREFIX]",
    "[MIDDLE]",
    "[SUFFIX]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[TOOL_CONTENT]",
];

/// A `tekken.json`'s version: 15 for `v15`.
fn version(tekken: &Value) -> usize {
    let said = tekken["config"]["version"].as_str();
    said.and_then(|v| v.trim_start_matches('v').parse().ok())
        .unwrap_or(0)
}

/// The bytes of a base64 text.
fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut bits, mut n) = (0u32, 0);
    for c in text.bytes().filter(|&c| c != b'=') {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        bits = bits << 6 | u32::from(v);
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((bits >> n) as u8);
        }
    }
    Some(out)
}

/// The character that stands for each byte in a byte-level BPE (GPT-2's).
fn byte_characters() -> Vec<char> {
    let mut next = 256;
    (0..=255u8)
        .map(|b| match b {
            b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => char::from(b),
            _ => {
                next += 1;
                char::from_u32(next - 1).unwrap_or('?')
            }
        })
        .collect()
}

/// `tokenizer.json` from `tekken.json`, as transformers makes it: every way to
/// split a token in two others is a merge, in the order of the tokens.
fn tokenizer(tekken: &Value) -> Result<Value, WeightError> {
    let wrong = |what: &str| malformed(format!("{TEKKEN}: {what}"));
    let config = &tekken["config"];
    let size = |name: &str| {
        let n = config[name].as_u64().map(|n| n as usize);
        n.ok_or_else(|| wrong(&format!("no `{name}`")))
    };
    let (all, special) = (
        size("default_vocab_size")?,
        size("default_num_special_tokens")?,
    );
    let pattern = config["pattern"]
        .as_str()
        .ok_or_else(|| wrong("no `pattern`"))?;
    let listed = tekken["special_tokens"].as_array();
    let named = if version(tekken) < 7 {
        17
    } else {
        SPECIAL.len()
    };
    let mut names: Vec<String> = (0..special)
        .map(
            |i| match SPECIAL[..named].get(i).filter(|_| listed.is_none()) {
                Some(name) => name.to_string(),
                None => format!("<SPECIAL_{i}>"),
            },
        )
        .collect();
    let mut controls = vec![true; special];
    for t in listed.into_iter().flatten() {
        let rank = t["rank"].as_u64().map(|r| r as usize);
        if let (Some(at), Some(name)) = (rank.filter(|&r| r < special), t["token_str"].as_str()) {
            names[at] = name.to_string();
            controls[at] = t["is_control"].as_bool().unwrap_or(true);
        }
    }
    let vocab = tekken["vocab"]
        .as_array()
        .ok_or_else(|| wrong("no `vocab`"))?;
    let kept = all.checked_sub(special).filter(|&n| n <= vocab.len());
    let kept = kept.ok_or_else(|| wrong("fewer tokens than it says"))?;
    let tokens = vocab[..kept]
        .iter()
        .map(|t| t["token_bytes"].as_str().and_then(base64))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| wrong("a token that is not base64"))?;
    let ranks: HashMap<&[u8], usize> = tokens
        .iter()
        .enumerate()
        .map(|(rank, t)| (t.as_slice(), rank))
        .collect();
    let characters = byte_characters();
    let text = |bytes: &[u8]| -> String { bytes.iter().map(|&b| characters[b as usize]).collect() };
    let mut ids = serde_json::Map::new();
    for (id, name) in names.iter().enumerate() {
        ids.insert(name.clone(), id.into());
    }
    let mut merges = Vec::new();
    for (rank, t) in tokens.iter().enumerate() {
        ids.insert(text(t), (special + rank).into());
        let mut ways: Vec<_> = (1..t.len())
            .filter_map(|cut| {
                let (l, r) = t.split_at(cut);
                Some((*ranks.get(l)?, *ranks.get(r)?))
            })
            .collect();
        ways.sort_unstable();
        merges.extend(
            ways.iter()
                .map(|&(l, r)| [text(&tokens[l]), text(&tokens[r])]),
        );
    }
    let added = names.iter().zip(&controls).enumerate();
    let added: Vec<_> = added
        .map(|(id, (name, control))| {
            json!({
                "id": id, "content": name, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": control,
            })
        })
        .collect();
    let start = names.get(1).cloned().unwrap_or_default();
    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        ]},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": start, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"SpecialToken": {"id": start, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {&start: {"id": start, "ids": [1], "tokens": [start]}},
        },
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true,
        },
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": true, "vocab": ids, "merges": merges,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_become_hugging_face_s() {
        for (own, hf) in [
            (
                "layers.3.attention.wq.weight",
                "model.layers.3.self_attn.q_proj.weight",
            ),
            (
                "layers.3.attention.wkv_a_with_mqa.qscale_weight",
                "model.layers.3.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
            ),
            (
                "layers.3.attention.kv_a_norm.weight",
                "model.layers.3.self_attn.kv_a_layernorm.weight",
            ),
            (
                "layers.0.experts.17.w2.weight_packed",
                "model.layers.0.mlp.experts.17.down_proj.weight_packed",
            ),
            (
                "layers.0.shared_experts.w3.weight",
                "model.layers.0.mlp.shared_experts.up_proj.weight",
            ),
            ("layers.0.gate.weight", "model.layers.0.mlp.gate.weight"),
            (
                "layers.0.feed_forward.w1.qscale_act",
                "model.layers.0.mlp.gate_proj.activation_scale",
            ),
            (
                "layers.9.ffn_norm.weight",
                "model.layers.9.post_attention_layernorm.weight",
            ),
            ("output.weight", "lm_head.weight"),
            (
                "vision_encoder.transformer.layers.1.attention.wo.weight",
                "vision_tower.transformer.layers.1.attention.o_proj.weight",
            ),
            (
                "vision_encoder.transformer.layers.1.ffn_norm.weight",
                "vision_tower.transformer.layers.1.ffn_norm.weight",
            ),
            (
                "vision_language_adapter.w_in.bias",
                "multi_modal_projector.linear_1.bias",
            ),
        ] {
            assert_eq!(hf_name(own).as_deref(), Some(hf));
        }
        assert_eq!(hf_name("eagle_linear.weight"), None);
    }

    #[test]
    fn base64_reads_as_written() {
        for (text, bytes) in [
            ("", &b""[..]),
            ("QQ==", b"A"),
            ("INA=", b" \xd0"),
            ("TWFu/+8=", b"Man\xff\xef"),
        ] {
            assert_eq!(base64(text).unwrap(), bytes);
        }
        assert!(base64("a b").is_none());
    }

    #[test]
    fn a_token_splits_in_every_way_it_can() {
        let b64 = ["YQ==", "Yg==", "YWI=", "YmE=", "YWJh"]; // a b ab ba aba
        let vocab: Vec<_> = (b64.iter().enumerate())
            .map(|(rank, t)| json!({"rank": rank, "token_bytes": t}))
            .collect();
        let said = json!({
            "config": {"pattern": ".", "default_vocab_size": 8, "default_num_special_tokens": 3, "version": "v3"},
            "vocab": vocab,
        });
        let t = tokenizer(&said).unwrap();
        let merges = json!([["a", "b"], ["b", "a"], ["a", "ba"], ["ab", "a"]]);
        assert_eq!(t["model"]["merges"], merges);
        assert_eq!(t["model"]["vocab"]["aba"], 7);
        assert_eq!(t["added_tokens"][2]["content"], "</s>");
    }
}
