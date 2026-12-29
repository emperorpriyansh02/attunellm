//! EAGLE-3 heads (Li et al. 2025): a decoder layer that drafts a model's next
//! tokens from three of its inner states, for speculative decoding.
//!
//! For a token at position `t` the states that three layers read are stacked
//! and projected to one, `h`. The layer reads it beside the embedding `e` of
//! the token *after* it, which is known by then:
//!
//! ```text
//! x = [input_layernorm(e), hidden_norm(h)]      q, k and v are read off both
//! h = h + attention(x)                          (hidden_norm(h) + ..., some heads)
//! h = h + mlp(post_attention_layernorm(h))
//! guess for position t + 2 = argmax lm_head(norm(h))
//! ```
//!
//! The guess's embedding and this last `h` are the input for the one after
//! it. Most heads choose among 32,000 tokens; `ids` says which those are.

use attunellm_core::{WeightError, WeightSource, load_f32};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::error::ModelError;

/// The shape of a head, from its `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    /// The model's layers whose input states it reads, in the order they are
    /// stacked; the number of layers for the last one's output.
    pub states: Vec<usize>,
    /// The residual starts from the normed state instead of the state.
    pub norm_before_residual: bool,
    /// The tokens it chooses among.
    pub draft_vocab: usize,
    /// The model's own vocabulary, as the head has it.
    pub vocab_size: usize,
}

impl HeadConfig {
    /// Reads a head for a model of `n_layers` layers of `hidden_size` values.
    /// What would change its arithmetic in a way not known here is refused.
    pub fn from_json(text: &str, n_layers: usize, hidden_size: usize) -> Result<Self, ModelError> {
        let top: Value =
            serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        // The speculators library keeps the layer's numbers apart.
        let layer = match &top["transformer_layer_config"] {
            Value::Null => &top,
            inner => inner,
        };
        let either = |name: &str| match &top[name] {
            Value::Null => layer[name].clone(),
            v => v.clone(),
        };
        let number = |name: &str| {
            let n = either(name).as_u64().map(|n| n as usize);
            n.filter(|&n| n > 0)
                .ok_or_else(|| ModelError::Config(format!("an EAGLE-3 head without `{name}`")))
        };
        let eagle = &top["eagle_config"];
        for name in ["norm_before_fc", "fc_norm", "norm_output", "attention_bias"] {
            if either(name) == Value::Bool(true) || eagle[name] == Value::Bool(true) {
                return Err(ModelError::Unsupported(format!(
                    "an EAGLE-3 head with `{name}`"
                )));
            }
        }
        if eagle["use_aux_hidden_state"] == Value::Bool(false) {
            return Err(ModelError::Unsupported(
                "an EAGLE-3 head that reads the last state alone".to_string(),
            ));
        }
        if number("num_hidden_layers")? != 1 {
            return Err(ModelError::Unsupported(
                "an EAGLE-3 head of more than one layer".to_string(),
            ));
        }
        for name in ["target_layer_ids", "rope_scaling"] {
            if !either(name).is_null() {
                return Err(ModelError::Unsupported(format!(
                    "an EAGLE-3 head with `{name}`"
                )));
            }
        }
        if either("logit_scale").as_f64().is_some_and(|s| s <= 0.0) {
            return Err(ModelError::Config(
                "`logit_scale` is not positive".to_string(),
            ));
        }
        let hidden = number("hidden_size")?;
        if hidden != hidden_size {
            return Err(ModelError::Config(format!(
                "the EAGLE-3 head is for a model of {hidden} values a state, this one has {hidden_size}"
            )));
        }
        let given = [
            &eagle["eagle_aux_hidden_state_layer_ids"],
            &top["eagle_aux_hidden_state_layer_ids"],
        ];
        let states = match given.into_iter().find_map(Value::as_array) {
            Some(ids) => ids
                .iter()
                .map(|id| id.as_u64().map(|id| id as usize))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| ModelError::Config("layer ids that are no numbers".to_string()))?,
            // The paper's: an early, the middle and a late layer.
            None => vec![2, n_layers / 2, n_layers.saturating_sub(3)],
        };
        if states.is_empty() || states.iter().any(|&l| l > n_layers) {
            return Err(ModelError::Config(format!(
                "the EAGLE-3 head reads layers {states:?} of a model of {n_layers}"
            )));
        }
        let n_heads = number("num_attention_heads")?;
        let vocab_size = number("vocab_size")?;
        let theta = [
            &layer["rope_theta"],
            &layer["rope_parameters"]["rope_theta"],
        ];
        Ok(Self {
            hidden_size: hidden,
            intermediate_size: number("intermediate_size")?,
            n_heads,
            n_kv_heads: number("num_key_value_heads")?,
            head_dim: number("head_dim").unwrap_or(hidden / n_heads),
            rope_theta: theta.into_iter().find_map(Value::as_f64).unwrap_or(1e4) as f32,
            norm_eps: either("rms_norm_eps").as_f64().unwrap_or(1e-6) as f32,
            states,
            norm_before_residual: either("norm_before_residual") == Value::Bool(true),
            draft_vocab: number("draft_vocab_size").unwrap_or(vocab_size),
            vocab_size,
        })
    }
}

/// A head's weights, on the host: matrices of a row an output.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadWeights {
    /// The states' projection cut into one matrix a state, whose products are
    /// added up: the same as one product with the stacked states.
    pub project: Vec<Vec<f32>>,
    /// Q, K and V stacked, as they read the token's embedding ...
    pub qkv_token: Vec<f32>,
    /// ... and as they read the state, to be added to those.
    pub qkv_state: Vec<f32>,
    pub wo: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub token_norm: Vec<f32>,
    pub state_norm: Vec<f32>,
    pub mlp_norm: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
    /// The model's token for each of the head's choices.
    pub ids: Vec<u32>,
    /// Its own embedding table; the model's where it has none.
    pub embed: Option<Vec<f32>>,
}

impl HeadWeights {
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &HeadConfig,
    ) -> Result<Self, ModelError> {
        let load = |name: &str, shape: &[usize]| -> Result<Vec<f32>, ModelError> {
            let info = source.tensor_info(name)?;
            if info.shape != shape {
                return Err(ModelError::Shape {
                    name: name.to_string(),
                    expected: shape.to_vec(),
                    got: info.shape.clone(),
                });
            }
            Ok(load_f32(source, registry, name)?)
        };
        let has = |name: &str| source.tensor_info(name).is_ok();
        let prefix = if has("midlayer.self_attn.q_proj.weight") {
            "midlayer"
        } else {
            "layers.0"
        };
        let of = |part: &str, shape: &[usize]| load(&format!("{prefix}.{part}.weight"), shape);
        for part in ["q_norm", "k_norm"] {
            if has(&format!("{prefix}.self_attn.{part}.weight")) {
                return Err(ModelError::Unsupported(format!(
                    "an EAGLE-3 head with `{part}`"
                )));
            }
        }
        let (d, f) = (c.hidden_size, c.intermediate_size);
        let (q_dim, kv_dim) = (c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
        let n = c.states.len();
        let project = columns(&load("fc.weight", &[d, n * d])?, n * d, d);
        let mut halves = [Vec::new(), Vec::new()];
        for (part, rows) in [("q_proj", q_dim), ("k_proj", kv_dim), ("v_proj", kv_dim)] {
            let w = of(&format!("self_attn.{part}"), &[rows, 2 * d])?;
            for (half, columns) in halves.iter_mut().zip(columns(&w, 2 * d, d)) {
                half.extend(columns);
            }
        }
        let [qkv_token, qkv_state] = halves;
        Ok(Self {
            project,
            qkv_token,
            qkv_state,
            wo: of("self_attn.o_proj", &[d, q_dim])?,
            gate: of("mlp.gate_proj", &[f, d])?,
            up: of("mlp.up_proj", &[f, d])?,
            down: of("mlp.down_proj", &[d, f])?,
            token_norm: of("input_layernorm", &[d])?,
            state_norm: of("hidden_norm", &[d])?,
            mlp_norm: of("post_attention_layernorm", &[d])?,
            final_norm: load("norm.weight", &[d])?,
            lm_head: load("lm_head.weight", &[c.draft_vocab, d])?,
            ids: draft_ids(source, c)?,
            embed: match has("embed_tokens.weight") {
                true => Some(load("embed_tokens.weight", &[c.vocab_size, d])?),
                false => None,
            },
        })
    }
}

/// A matrix of rows of `width` cut into matrices of `part` columns.
fn columns(w: &[f32], width: usize, part: usize) -> Vec<Vec<f32>> {
    let cut = |k: usize| {
        w.chunks_exact(width)
            .flat_map(move |r| &r[k * part..][..part])
    };
    (0..width / part)
        .map(|k| cut(k).copied().collect())
        .collect()
}

/// The model's token for each choice: `d2t` holds how much further it is.
fn draft_ids(source: &dyn WeightSource, c: &HeadConfig) -> Result<Vec<u32>, ModelError> {
    let further = match source.int_tensor("d2t") {
        Ok(further) => further,
        Err(WeightError::NotFound(_)) if c.draft_vocab == c.vocab_size => {
            return Ok((0..c.vocab_size as u32).collect());
        }
        Err(e) => return Err(e.into()),
    };
    if further.len() != c.draft_vocab {
        return Err(ModelError::Shape {
            name: "d2t".to_string(),
            expected: vec![c.draft_vocab],
            got: vec![further.len()],
        });
    }
    let ids = further.iter().enumerate().map(|(i, more)| {
        let id = i as i64 + more;
        u32::try_from(id)
            .ok()
            .filter(|&id| (id as usize) < c.vocab_size)
            .ok_or_else(|| {
                ModelError::Config(format!("the EAGLE-3 head's choice {i} is token {id}"))
            })
    });
    ids.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: &str = r#"{"architectures": ["LlamaForCausalLMEagle3"], "draft_vocab_size": 32000,
        "head_dim": 128, "hidden_size": 2560, "intermediate_size": 9728, "num_attention_heads": 32,
        "num_hidden_layers": 1, "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "rope_scaling": null,
        "rope_theta": 1000000, "attention_bias": false, "vocab_size": 151936}"#;

    fn with(change: &str) -> Result<HeadConfig, ModelError> {
        let text = PLAIN.replacen('{', &format!("{{{change}, "), 1);
        HeadConfig::from_json(&text, 36, 2560)
    }

    #[test]
    fn reads_the_plain_form() {
        let c = HeadConfig::from_json(PLAIN, 36, 2560).unwrap();
        assert_eq!(c.states, [2, 18, 33]);
        assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (32, 8, 128));
        assert_eq!((c.draft_vocab, c.vocab_size), (32000, 151936));
        assert_eq!((c.rope_theta, c.norm_eps), (1e6, 1e-6));
        assert!(!c.norm_before_residual);
        let given = r#""eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 5, 36]}"#;
        assert_eq!(with(given).unwrap().states, [1, 5, 36]);
    }

    #[test]
    fn reads_the_speculators_form() {
        let text = format!(
            r#"{{"draft_vocab_size": 16000, "norm_before_residual": true,
                "speculators_model_type": "eagle3", "target_hidden_size": null,
                "transformer_layer_config": {PLAIN}}}"#
        );
        let c = HeadConfig::from_json(&text, 36, 2560).unwrap();
        assert!(c.norm_before_residual);
        assert_eq!((c.draft_vocab, c.intermediate_size), (16000, 9728));
    }

    #[test]
    fn refuses_what_it_does_not_know() {
        for change in [
            r#""norm_before_fc": true"#,
            r#""fc_norm": true"#,
            r#""norm_output": true"#,
            r#""eagle_config": {"use_aux_hidden_state": false}"#,
            r#""target_layer_ids": [1, 9, 17, 25, 33]"#,
        ] {
            let refused = with(change);
            assert!(
                matches!(refused, Err(ModelError::Unsupported(_))),
                "{change}: {refused:?}"
            );
        }
        let past = r#""eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 5, 37]}"#;
        assert!(matches!(with(past), Err(ModelError::Config(_))));
        // Another model's head.
        assert!(HeadConfig::from_json(PLAIN, 36, 4096).is_err());
    }

    #[test]
    fn cuts_a_matrix_by_columns() {
        let w: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let parts = columns(&w, 6, 2);
        assert_eq!(
            parts,
            [[0., 1., 6., 7.], [2., 3., 8., 9.], [4., 5., 10., 11.]]
        );
    }
}
