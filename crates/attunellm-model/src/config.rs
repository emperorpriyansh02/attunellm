//! A Llama model's shape, read from its Hugging Face `config.json`.
//!
//! Two layouts exist: files written by transformers 4.x put RoPE's theta at
//! the top (`"rope_theta"`); transformers 5.x nests it (`"rope_parameters"`).
//! Both are accepted. Anything that would change the arithmetic and is not
//! implemented (biases, RoPE scaling, another activation) is refused.

use serde::Deserialize;

use crate::error::ModelError;

/// The numbers that fix a Llama model's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct LlamaConfig {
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
    #[serde(default)]
    attention_bias: bool,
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
        if raw.model_type != "llama" {
            return Err(ModelError::Unsupported(format!(
                "model_type `{}`",
                raw.model_type
            )));
        }
        if raw.hidden_act != "silu" {
            return Err(ModelError::Unsupported(format!(
                "activation `{}`",
                raw.hidden_act
            )));
        }
        if raw.attention_bias || raw.mlp_bias {
            return Err(ModelError::Unsupported("bias terms".to_string()));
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
