//! A decoder model's shape, read from its Hugging Face `config.json`.
//!
//! Three architectures share the Llama layout (RMSNorm, rotary positions,
//! grouped-query attention, a SwiGLU feed-forward) and differ in a few
//! switches:
//!
//! | `model_type` | Models | Differences from Llama |
//! |---|---|---|
//! | `llama` | Llama 2 and 3, SmolLM2 | none |
//! | `qwen2` | Qwen1.5, Qwen2, Qwen2.5 (and Coder, Math) | biases on q, k and v |
//! | `qwen3` | Qwen3 (and 2507) | RMSNorm on each query and key head (QK-norm); `head_dim` set apart from `hidden_size / heads` |
//!
//! Two layouts exist: files written by transformers 4.x put RoPE's theta at
//! the top (`"rope_theta"`); transformers 5.x nests it (`"rope_parameters"`).
//! Both are accepted. Anything that would change the arithmetic and is not
//! implemented (RoPE scaling, sliding-window attention, biases elsewhere,
//! another activation) is refused.

use serde::Deserialize;

use crate::error::ModelError;

/// Which variant of the Llama layout a model uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
    Qwen3,
}

impl Architecture {
    pub fn name(self) -> &'static str {
        match self {
            Architecture::Llama => "llama",
            Architecture::Qwen2 => "qwen2",
            Architecture::Qwen3 => "qwen3",
        }
    }
}

/// The numbers that fix a model's shape (Llama and the variants in the
/// table above).
#[derive(Clone, Debug, PartialEq)]
pub struct LlamaConfig {
    pub architecture: Architecture,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    /// Biases on the query, key and value projections (Qwen2 always).
    pub attention_bias: bool,
    /// RMSNorm over each query and key head before rotary (Qwen3).
    pub qk_norm: bool,
}

/// The JSON file as written, before checks. Unknown keys are ignored.
#[derive(Deserialize)]
struct RawConfig {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rms_norm_eps: f32,
    max_position_embeddings: usize,
    hidden_act: String,
    #[serde(default)]
    tie_word_embeddings: bool,
    attention_bias: Option<bool>,
    #[serde(default)]
    use_sliding_window: bool,
    layer_types: Option<Vec<String>>,
    #[serde(default)]
    mlp_bias: bool,
    rope_theta: Option<f32>,
    rope_scaling: Option<serde_json::Value>,
    rope_parameters: Option<RopeParameters>,
}

#[derive(Deserialize)]
struct RopeParameters {
    rope_theta: f32,
    rope_type: Option<String>,
}

impl LlamaConfig {
    /// Parses and checks a `config.json`.
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let raw: RawConfig =
            serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let architecture = match raw.model_type.as_str() {
            "llama" => Architecture::Llama,
            "qwen2" => Architecture::Qwen2,
            "qwen3" => Architecture::Qwen3,
            other => {
                return Err(ModelError::Unsupported(format!("model_type `{other}`")));
            }
        };
        if raw.hidden_act != "silu" {
            return Err(ModelError::Unsupported(format!(
                "activation `{}`",
                raw.hidden_act
            )));
        }
        // Qwen2's q, k and v always have biases (its config has no switch);
        // the others say so in `attention_bias`. o_proj never has one here:
        // Llama ties it to the same switch, which this engine does not do.
        let attention_bias = match architecture {
            Architecture::Qwen2 => true,
            _ => raw.attention_bias.unwrap_or(false),
        };
        if attention_bias && architecture != Architecture::Qwen2 {
            return Err(ModelError::Unsupported(
                "attention biases outside Qwen2 (Llama's include o_proj)".to_string(),
            ));
        }
        if raw.mlp_bias {
            return Err(ModelError::Unsupported("feed-forward biases".to_string()));
        }
        let sliding = raw
            .layer_types
            .as_ref()
            .is_some_and(|t| t.iter().any(|l| l != "full_attention"));
        if raw.use_sliding_window || sliding {
            return Err(ModelError::Unsupported(
                "sliding-window attention".to_string(),
            ));
        }
        if raw.rope_scaling.as_ref().is_some_and(|v| !v.is_null()) {
            return Err(ModelError::Unsupported("RoPE scaling".to_string()));
        }
        let rope_theta = match raw.rope_parameters {
            Some(p) => {
                if p.rope_type.as_deref().is_some_and(|t| t != "default") {
                    return Err(ModelError::Unsupported(format!(
                        "RoPE type `{:?}`",
                        p.rope_type
                    )));
                }
                p.rope_theta
            }
            None => raw.rope_theta.unwrap_or(10_000.0),
        };
        let n_heads = raw.num_attention_heads;
        let n_kv_heads = raw.num_key_value_heads.unwrap_or(n_heads);
        if n_heads == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(ModelError::Config(format!(
                "{n_heads} query heads cannot be shared evenly by {n_kv_heads} key/value heads"
            )));
        }
        let head_dim = raw.head_dim.unwrap_or(raw.hidden_size / n_heads);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(ModelError::Config(format!(
                "head_dim {head_dim} must be even"
            )));
        }
        Ok(Self {
            architecture,
            attention_bias,
            qk_norm: architecture == Architecture::Qwen3,
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            n_layers: raw.num_hidden_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta,
            max_position_embeddings: raw.max_position_embeddings,
            tie_word_embeddings: raw.tie_word_embeddings,
        })
    }

    /// Values per token in one layer's key (or value) cache.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Values per token in the queries (and the attention output).
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SmolLM2-135M's config.json, as on the Hugging Face Hub (transformers 4.x layout).
    const SMOLLM2: &str = r#"{"architectures": ["LlamaForCausalLM"], "attention_bias": false,
        "attention_dropout": 0.0, "bos_token_id": 0, "eos_token_id": 0, "hidden_act": "silu",
        "hidden_size": 576, "initializer_range": 0.041666666666666664, "intermediate_size": 1536,
        "is_llama_config": true, "max_position_embeddings": 8192, "model_type": "llama",
        "num_attention_heads": 9, "num_hidden_layers": 30, "num_key_value_heads": 3,
        "pretraining_tp": 1, "rms_norm_eps": 1e-05, "rope_interleaved": false,
        "rope_scaling": null, "rope_theta": 100000, "tie_word_embeddings": true,
        "torch_dtype": "bfloat16", "transformers_version": "4.40.1", "use_cache": true,
        "vocab_size": 49152}"#;

    #[test]
    fn reads_smollm2() {
        let c = LlamaConfig::from_json(SMOLLM2).unwrap();
        assert_eq!(
            (c.n_layers, c.hidden_size, c.intermediate_size),
            (30, 576, 1536)
        );
        assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (9, 3, 64));
        assert_eq!((c.vocab_size, c.max_position_embeddings), (49152, 8192));
        assert_eq!((c.rope_theta, c.rms_norm_eps), (100_000.0, 1e-5));
        assert!(c.tie_word_embeddings);
        assert_eq!((c.q_dim(), c.kv_dim()), (576, 192));
    }

    #[test]
    fn reads_the_transformers_5_layout() {
        let text = include_str!("../tests/fixtures/tiny_llama/config.json");
        let c = LlamaConfig::from_json(text).unwrap();
        assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (4, 2, 8));
        assert_eq!(c.rope_theta, 10_000.0);
        assert!(c.tie_word_embeddings);
    }

    /// Qwen2.5-0.5B-Instruct's config.json (transformers 4.x layout).
    const QWEN25: &str = r#"{"architectures": ["Qwen2ForCausalLM"], "attention_dropout": 0.0,
        "bos_token_id": 151643, "eos_token_id": 151645, "hidden_act": "silu", "hidden_size": 896,
        "initializer_range": 0.02, "intermediate_size": 4864, "max_position_embeddings": 32768,
        "max_window_layers": 21, "model_type": "qwen2", "num_attention_heads": 14,
        "num_hidden_layers": 24, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0, "sliding_window": 32768, "tie_word_embeddings": true,
        "torch_dtype": "bfloat16", "transformers_version": "4.43.1", "use_cache": true,
        "use_sliding_window": false, "vocab_size": 151936}"#;

    /// Qwen3-0.6B's config.json (transformers 4.x layout).
    const QWEN3: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "attention_bias": false,
        "attention_dropout": 0.0, "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128,
        "hidden_act": "silu", "hidden_size": 1024, "initializer_range": 0.02,
        "intermediate_size": 3072, "max_position_embeddings": 40960, "max_window_layers": 28,
        "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28,
        "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "rope_scaling": null,
        "rope_theta": 1000000, "sliding_window": null, "tie_word_embeddings": true,
        "torch_dtype": "bfloat16", "transformers_version": "4.51.0", "use_cache": true,
        "use_sliding_window": false, "vocab_size": 151936}"#;

    #[test]
    fn reads_qwen2_with_its_biases() {
        let c = LlamaConfig::from_json(QWEN25).unwrap();
        assert_eq!(c.architecture, Architecture::Qwen2);
        assert!(c.attention_bias && !c.qk_norm);
        assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (14, 2, 64));
        assert_eq!((c.rope_theta, c.vocab_size), (1_000_000.0, 151_936));
        let tiny = LlamaConfig::from_json(include_str!("../tests/fixtures/tiny_qwen2/config.json"))
            .unwrap();
        assert!(tiny.attention_bias && !tiny.tie_word_embeddings);
    }

    #[test]
    fn reads_qwen3_with_qk_norm_and_its_own_head_size() {
        let c = LlamaConfig::from_json(QWEN3).unwrap();
        assert_eq!(c.architecture, Architecture::Qwen3);
        assert!(c.qk_norm && !c.attention_bias);
        // 16 heads of 128 make 2048 query values for a hidden size of 1024.
        assert_eq!(
            (c.n_heads, c.head_dim, c.q_dim(), c.kv_dim()),
            (16, 128, 2048, 1024)
        );
        let tiny = LlamaConfig::from_json(include_str!("../tests/fixtures/tiny_qwen3/config.json"))
            .unwrap();
        assert_eq!((tiny.head_dim, tiny.hidden_size), (64, 64));
    }

    #[test]
    fn refuses_sliding_windows_and_stray_biases() {
        let sliding = QWEN25.replace(
            r#""use_sliding_window": false"#,
            r#""use_sliding_window": true"#,
        );
        assert!(matches!(
            LlamaConfig::from_json(&sliding),
            Err(ModelError::Unsupported(_))
        ));
        let types = QWEN3.replace(
            r#""use_cache": true"#,
            r#""use_cache": true, "layer_types": ["full_attention", "sliding_attention"]"#,
        );
        assert!(matches!(
            LlamaConfig::from_json(&types),
            Err(ModelError::Unsupported(_))
        ));
        let llama_bias = SMOLLM2.replace(r#""attention_bias": false"#, r#""attention_bias": true"#);
        assert!(matches!(
            LlamaConfig::from_json(&llama_bias),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn refuses_rope_scaling() {
        let text = SMOLLM2.replace(
            r#""rope_scaling": null"#,
            r#""rope_scaling": {"type": "linear"}"#,
        );
        assert!(matches!(
            LlamaConfig::from_json(&text),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn refuses_another_architecture() {
        let text = SMOLLM2.replace(r#""model_type": "llama""#, r#""model_type": "gpt2""#);
        assert!(matches!(
            LlamaConfig::from_json(&text),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn refuses_heads_that_do_not_group_evenly() {
        let text = SMOLLM2.replace(r#""num_key_value_heads": 3"#, r#""num_key_value_heads": 4"#);
        assert!(matches!(
            LlamaConfig::from_json(&text),
            Err(ModelError::Config(_))
        ));
    }

    #[test]
    fn a_missing_field_is_a_config_error() {
        let text = SMOLLM2.replace(r#""hidden_size": 576,"#, "");
        assert!(matches!(
            LlamaConfig::from_json(&text),
            Err(ModelError::Config(_))
        ));
    }
}
