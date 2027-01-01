//! Gemma 4's assistants: small models that draft for one of the large ones,
//! for speculative decoding (Google calls it multi-token prediction).
//!
//! An assistant has a few of Gemma 4's layers, whose attention reads the keys
//! and values that two of the model's own layers left in the cache: its last
//! one that slides, and its last one that does not. So it never reads a text
//! itself. Its input is the last token's embedding in the model's table beside
//! the model's last hidden state, both through one matrix; after its layers,
//! another matrix makes the state that goes beside its own guess for the next:
//!
//! ```text
//! h = token · embedding(t) + state · last hidden state
//! h = norm(layers(h))                 every query at the place after the text
//! guess = argmax table · h            (or among the tokens of a few clusters)
//! h = token · embedding(guess) + state · back · h
//! ```

use attunellm_core::WeightSource;
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::config::{Architecture, LlamaConfig};
use crate::error::ModelError;
use crate::matrix::Matrix;
use crate::weights::{LayerWeights, LazyLlamaWeights, LlamaWeightSet, tensor};

/// The shape of an assistant, from its `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct AssistantConfig {
    /// Its layers', as of a Gemma 4; `kv_shared_from` names the model's layers
    /// whose keys and values they read.
    pub text: LlamaConfig,
    /// Values of the model's states.
    pub model_width: usize,
    /// It scores clusters of tokens first: how many there are, and the best
    /// of them whose tokens it then chooses among.
    pub clusters: Option<(usize, usize)>,
}

impl AssistantConfig {
    /// Whether a `config.json` is an assistant's.
    pub fn is_one(text: &str) -> bool {
        let v: Value = serde_json::from_str(text).unwrap_or_default();
        let kind = v["model_type"].as_str().unwrap_or_default();
        kind.starts_with("gemma4") && kind.ends_with("_assistant")
    }

    /// The assistant of a model that is `model`.
    pub fn from_json(text: &str, model: &LlamaConfig) -> Result<Self, ModelError> {
        let wrong = |e: String| ModelError::Config(format!("the assistant: {e}"));
        let mut v: Value = serde_json::from_str(text).map_err(|e| wrong(e.to_string()))?;
        if model.architecture != Architecture::Gemma4 {
            return Err(ModelError::Unsupported(format!(
                "a Gemma 4 assistant for a {} model",
                model.architecture.name()
            )));
        }
        let number = |key: &str, default: u64| v[key].as_u64().unwrap_or(default) as usize;
        let width = number("backbone_hidden_size", 1536);
        let clusters = (v["use_ordered_embeddings"] == true).then(|| {
            (
                number("num_centroids", 2048),
                number("centroid_intermediate_top_k", 32),
            )
        });
        // Every layer shares; with whom, the model says.
        v["text_config"]["num_kv_shared_layers"] = 0.into();
        let mut text = LlamaConfig::from_json(&v.to_string())?;
        if width != model.hidden_size || text.vocab_size != model.vocab_size {
            return Err(wrong(format!(
                "it is for a model of {width} values a state and {} tokens, this one has {} and {}",
                text.vocab_size, model.hidden_size, model.vocab_size
            )));
        }
        for l in 0..text.n_layers {
            let slides = text.slides(l);
            let own = |i: &usize| model.slides(*i) == slides && model.kv_shared_from[*i].is_none();
            let from = (0..model.n_layers).rev().find(own);
            let from = from.ok_or_else(|| wrong(format!("no layer for its layer {l} to read")))?;
            let heads = |c: &LlamaConfig, l| (c.kv_heads_of(l), c.head_dim_of(l));
            if heads(&text, l) != heads(model, from) {
                return Err(wrong(format!(
                    "its layer {l} reads {:?} key heads and values a head, the model's has {:?}",
                    heads(&text, l),
                    heads(model, from)
                )));
            }
            text.kv_shared_from[l] = Some(from);
        }
        if let Some((all, chosen)) = clusters
            && (all == 0 || chosen == 0 || chosen > all || !text.vocab_size.is_multiple_of(all))
        {
            return Err(wrong(format!("the best {chosen} of {all} clusters")));
        }
        if text.hidden_size > model.hidden_size || text.moe.is_some() {
            return Err(ModelError::Unsupported(
                "an assistant wider than its model".to_string(),
            ));
        }
        Ok(Self {
            text,
            model_width: width,
            clusters,
        })
    }
}

/// An assistant's weights on the host.
#[derive(Clone)]
pub struct AssistantWeights {
    pub layers: Vec<LayerWeights<Vec<f32>, Matrix>>,
    pub final_norm: Vec<f32>,
    /// The token table, cluster after cluster where there are any.
    pub table: Vec<f32>,
    /// What it takes of the token's embedding and of the model's state,
    /// [hidden][model_width] each; and what makes such a state of its own, for
    /// the next guess, [model_width][hidden].
    pub token: Vec<f32>,
    pub state: Vec<f32>,
    pub back: Vec<f32>,
    /// A row a cluster, and the token of each row of the table.
    pub clusters: Option<(Vec<f32>, Vec<u32>)>,
}

impl AssistantWeights {
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &AssistantConfig,
    ) -> Result<Self, ModelError> {
        let (d, wide, vocab) = (c.text.hidden_size, c.model_width, c.text.vocab_size);
        let get = |name: &str, shape: &[usize]| tensor(source, registry, name, shape);
        let both = get("pre_projection.weight", &[d, 2 * wide])?;
        let half = |k: usize| -> Vec<f32> {
            let rows = both.chunks_exact(2 * wide);
            rows.flat_map(|r| &r[k * wide..][..wide]).copied().collect()
        };
        let own = LazyLlamaWeights::new(source, registry, &c.text);
        let mut table = own.embed()?.to_vec();
        let clusters = match c.clusters {
            Some((all, _)) => {
                let ids = source.int_tensor("masked_embedding.token_ordering")?;
                let ids: Vec<u32> = ids.iter().filter_map(|&i| u32::try_from(i).ok()).collect();
                let mut seen = vec![false; vocab];
                let known = |i: &u32| {
                    seen.get_mut(*i as usize)
                        .is_some_and(|s| !std::mem::replace(s, true))
                };
                if ids.len() != vocab || !ids.iter().all(known) {
                    return Err(ModelError::Config(
                        "the assistant's clusters do not hold every token once".to_string(),
                    ));
                }
                let rows = ids.iter().map(|&i| &table[i as usize * d..][..d]);
                table = rows.collect::<Vec<_>>().concat();
                let centroids = get("masked_embedding.centroids.weight", &[all, d])?;
                Some((centroids, ids))
            }
            None => None,
        };
        Ok(Self {
            layers: (0..c.text.n_layers)
                .map(|l| own.layer(l))
                .collect::<Result<_, _>>()?,
            final_norm: own.final_norm()?.to_vec(),
            table,
            token: half(0),
            state: half(1),
            back: get("post_projection.weight", &[wide, d])?,
            clusters,
        })
    }
}
