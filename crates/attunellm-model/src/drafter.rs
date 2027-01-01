//! What drafts for a model from the model's own states, for speculative
//! decoding: an EAGLE-3 head, or a Gemma 4 assistant.

use attunellm_core::WeightSource;
use attunellm_quant::DequantRegistry;

use crate::assistant::{AssistantConfig, AssistantWeights};
use crate::config::LlamaConfig;
use crate::eagle::{HeadConfig, HeadWeights};
use crate::error::ModelError;

/// A drafter's shape and weights.
#[derive(Clone)]
pub enum Drafter {
    Eagle(HeadConfig, Box<HeadWeights>),
    Assistant(Box<(AssistantConfig, AssistantWeights)>),
}

impl Drafter {
    /// The one with this `config.json`, whose weights `source` has, for
    /// `model`.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        config: &str,
        model: &LlamaConfig,
    ) -> Result<Self, ModelError> {
        if AssistantConfig::is_one(config) {
            let c = AssistantConfig::from_json(config, model)?;
            let w = AssistantWeights::load(source, registry, &c)?;
            return Ok(Self::Assistant(Box::new((c, w))));
        }
        let c = HeadConfig::from_json(config, model.n_layers, model.hidden_size)?;
        let w = HeadWeights::load(source, registry, &c)?;
        Ok(Self::Eagle(c, Box::new(w)))
    }

    /// What it is, for people.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Eagle(..) => "an EAGLE-3 head",
            Self::Assistant(_) => "an assistant",
        }
    }
}
