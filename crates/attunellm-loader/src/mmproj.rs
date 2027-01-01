//! llama.cpp's second file of a model that sees or hears (`mmproj-*.gguf`):
//! its towers, apart from the decoder's file, under Hugging Face's names and
//! with the `config.json` they would have there.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use attunellm_core::{NumberFormat, TensorInfo, WeightError, WeightSource};
use serde_json::{Value, json};

use crate::WeightFile;

/// The towers' tensors under Hugging Face's names.
pub struct MmprojWeights {
    file: WeightFile,
    infos: Vec<TensorInfo>,
    /// Hugging Face's name → the file's.
    names: HashMap<String, String>,
    /// Norms llama.cpp stores with 1 added, as they were.
    offsets: HashMap<String, Vec<u8>>,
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
            let (layer, part) = stem.strip_prefix("v.blk.")?.split_once('.')?;
            let part = match part {
                "attn_q" => "self_attn.q_proj",
                "attn_k" => "self_attn.k_proj",
                "attn_v" => "self_attn.v_proj",
                "attn_out" => "self_attn.out_proj",
                "ln1" => "layer_norm1",
                "ln2" => "layer_norm2",
                "ffn_up" if up_first => "mlp.fc1",
                "ffn_down" if up_first => "mlp.fc2",
                "ffn_up" => "mlp.fc2",
                "ffn_down" => "mlp.fc1",
                _ => return None,
            };
            format!("{tower}encoder.layers.{layer}.{part}.{kind}")
        }
    })
}

impl MmprojWeights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        let file = WeightFile::open(path)?;
        let meta = file
            .gguf_metadata()
            .ok_or_else(|| wrong("not a GGUF file"))?
            .clone();
        let kind = meta["clip.projector_type"]
            .as_str()
            .or(meta["clip.vision.projector_type"].as_str())
            .unwrap_or("?");
        if kind != "gemma3" {
            return Err(wrong(format!(
                "an mmproj file for `{kind}` models, which are not read here"
            )));
        }
        let number = |key: &str| {
            let key = format!("clip.vision.{key}");
            let n = meta[&key].as_u64();
            n.ok_or_else(|| wrong(format!("no {key}")))
        };
        let (size, patch) = (number("image_size")?, number("patch_size")?.max(1));
        let (d, out) = (number("embedding_length")?, number("projection_dim")?);
        let pool = number("projector.scale_factor").unwrap_or(4).max(1);
        let side = size / patch / pool;
        let config = json!({
            "model_type": "gemma3",
            "mm_tokens_per_image": side * side,
            "text_config": {"hidden_size": out},
            "vision_config": {
                "hidden_size": d, "image_size": size, "patch_size": patch,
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
        let first = file.tensor_info("v.blk.0.ffn_up.weight")?;
        let up_first = first.shape.last() == Some(&(d as usize));
        let (mut infos, mut names) = (Vec::new(), HashMap::new());
        let mut offsets = HashMap::new();
        for info in file.tensors() {
            let Some(name) = siglip_name(&info.name, up_first) else {
                continue;
            };
            if name.ends_with("mm_soft_emb_norm.weight") {
                if info.format != NumberFormat::F32 {
                    return Err(wrong(format!("{} is not f32", info.name)));
                }
                let bytes = file.tensor_bytes(&info.name)?;
                let less = bytes.chunks_exact(4).flat_map(|b| {
                    let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    (v - 1.0).to_le_bytes()
                });
                offsets.insert(name.clone(), less.collect());
            }
            infos.push(TensorInfo {
                name: name.clone(),
                ..info.clone()
            });
            names.insert(name, info.name.clone());
        }
        Ok(Self {
            file,
            infos,
            names,
            offsets,
            config,
            preprocessor,
        })
    }

    /// The `config.json` of a model with these towers, without what is the
    /// decoder's.
    pub fn config(&self) -> &Value {
        &self.config
    }

    /// Its `preprocessor_config.json`.
    pub fn preprocessor(&self) -> &Value {
        &self.preprocessor
    }
}

impl WeightSource for MmprojWeights {
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }

    fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        if let Some(bytes) = self.offsets.get(name) {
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
    }
}
