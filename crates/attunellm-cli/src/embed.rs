//! Embedding models behind one door: `Embedder::open` reads a model folder
//! and builds an encoder (BERT, XLM-RoBERTa, NomicBERT) or a decoder that
//! embeds with its hidden states (Qwen3-Embedding, gte-Qwen2), with the
//! pooling and normalization sentence-transformers records beside the
//! weights:
//!
//! - `modules.json`: the module list; a `Normalize` module scales vectors to
//!   unit length, a `Dense` one (a projection AttuneLLM does not run) is
//!   refused;
//! - the Pooling module's `config.json`: CLS, mean or last token;
//! - `sentence_bert_config.json`: `max_seq_length`, where inputs are cut.
//!
//! Without those files an encoder takes CLS and a decoder its last token,
//! both normalized.

use std::path::Path;

use attunellm_core::{
    Backend, Dtype, EmbedSpec, EmbeddingModel, Pooling, Precision, TextTokenizer, embed_all,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::open_model_weights;
use attunellm_model::{
    Encoder, EncoderConfig, EncoderWeights, KvLayout, Llama, LlamaConfig, LlamaWeights, ModelError,
};
use attunellm_quant::DequantRegistry;
use attunellm_tokenizer::HfTokenizer;
use serde_json::Value;

use crate::{Device, EngineError, PrecisionChoice, read};

/// The longest input an embedding call takes by default.
const MAX_SEQ: usize = 8192;

/// What sentence-transformers' files say about a model folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SentenceConfig {
    pub spec: EmbedSpec,
    /// `max_seq_length`, if given.
    pub max_seq_length: Option<usize>,
}

fn json(dir: &Path, name: &str) -> Option<Value> {
    std::fs::read_to_string(dir.join(name))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
}

/// Reads the sentence-transformers files of `dir`, with `default` pooling
/// when there are none.
pub fn sentence_config(dir: &Path, default: Pooling) -> Result<SentenceConfig, EngineError> {
    let max_seq_length = json(dir, "sentence_bert_config.json")
        .and_then(|v| v["max_seq_length"].as_u64())
        .map(|n| n as usize);
    let Some(modules) = json(dir, "modules.json") else {
        return Ok(SentenceConfig {
            spec: EmbedSpec {
                pooling: default,
                normalize: true,
            },
            max_seq_length,
        });
    };
    let unsupported = |what: String| Err(EngineError::Model(ModelError::Unsupported(what)));
    let mut pooling = None;
    let mut normalize = false;
    for m in modules.as_array().into_iter().flatten() {
        let kind = m["type"].as_str().unwrap_or_default();
        let path = m["path"].as_str().unwrap_or_default();
        match kind.rsplit('.').next().unwrap_or_default() {
            "Transformer" => {}
            "Normalize" => normalize = true,
            "Pooling" => {
                let c = json(dir, &format!("{path}/config.json")).unwrap_or_default();
                let on = |key: &str| c[key].as_bool() == Some(true);
                for key in [
                    "pooling_mode_max_tokens",
                    "pooling_mode_mean_sqrt_len_tokens",
                    "pooling_mode_weightedmean_tokens",
                ] {
                    if on(key) {
                        return unsupported(format!("sentence-transformers pooling `{key}`"));
                    }
                }
                let chosen: Vec<Pooling> = [
                    ("pooling_mode_cls_token", Pooling::Cls),
                    ("pooling_mode_mean_tokens", Pooling::Mean),
                    ("pooling_mode_lasttoken", Pooling::LastToken),
                ]
                .into_iter()
                .filter(|(key, _)| on(key))
                .map(|(_, p)| p)
                .collect();
                match chosen.as_slice() {
                    [one] => pooling = Some(*one),
                    _ => return unsupported(format!("pooling {chosen:?} in {path}")),
                }
            }
            other => return unsupported(format!("sentence-transformers module `{other}`")),
        }
    }
    Ok(SentenceConfig {
        spec: EmbedSpec {
            pooling: pooling.unwrap_or(default),
            normalize,
        },
        max_seq_length,
    })
}

/// Whether `dir` holds an embedding model: an encoder, or any model that
/// sentence-transformers' files describe.
pub fn is_embedding_model(dir: &Path) -> bool {
    let encoder = std::fs::read_to_string(dir.join("config.json"))
        .is_ok_and(|t| EncoderConfig::is_encoder(&t));
    encoder || dir.join("modules.json").exists()
}

/// An embedding model with its tokenizer.
pub struct Embedder {
    model: Box<dyn EmbeddingModel>,
    tokenizer: HfTokenizer,
    pub spec: EmbedSpec,
    /// One line for the log.
    pub description: String,
}

#[allow(clippy::too_many_arguments)]
fn build_encoder<B: Backend + 'static>(
    backend: B,
    config: EncoderConfig,
    weights: &EncoderWeights,
    spec: EmbedSpec,
    precision: Precision,
    max_batch: usize,
    max_tokens: usize,
    max_context: usize,
) -> Result<(Box<dyn EmbeddingModel>, String), EngineError> {
    let name = backend.name();
    let model = Encoder::new(
        backend,
        config,
        weights,
        spec,
        precision,
        max_batch,
        max_tokens,
        max_context,
    )?;
    let note = format!("{name}, attention {}", model.attention_kernel().name());
    Ok((Box::new(model), note))
}

fn build_decoder<B: Backend + 'static>(
    backend: B,
    config: LlamaConfig,
    weights: &LlamaWeights,
    spec: EmbedSpec,
    precision: Precision,
    layout: KvLayout,
) -> Result<(Box<dyn EmbeddingModel>, String), EngineError> {
    let name = backend.name();
    let mut model = Llama::with_precision(backend, config, weights, layout, precision)?;
    model.set_embed_spec(spec);
    Ok((Box::new(model), name))
}

impl Embedder {
    /// Opens `dir` on `device`. `max_batch` inputs and `max_tokens` tokens
    /// per call (at least one whole input of the model's longest).
    pub fn open(
        dir: impl AsRef<Path>,
        device: Device,
        precision: PrecisionChoice,
        max_batch: usize,
        max_tokens: usize,
    ) -> Result<Self, EngineError> {
        let dir = dir.as_ref();
        let text = read(&dir.join("config.json"))?;
        let tokenizer = HfTokenizer::from_file(crate::tokenizer_dir(dir).join("tokenizer.json"))?;
        let file = open_model_weights(dir)?;
        let registry = DequantRegistry::with_defaults();
        // f16 weights on a GPU; the CPU computes in f32 anyway.
        let precision = match (precision, device) {
            (PrecisionChoice::Fixed(p), _) => p,
            (PrecisionChoice::Auto, Device::Cuda) => Precision::all(Dtype::F16),
            (PrecisionChoice::Auto, Device::Cpu) => Precision::default(),
        };
        if device == Device::Cuda && !cfg!(feature = "cuda") {
            return Err(EngineError::NoCuda);
        }
        let (model, note, kind, spec, max_context) = if EncoderConfig::is_encoder(&text) {
            let config = EncoderConfig::from_json(&text)?;
            let st = sentence_config(dir, Pooling::Cls)?;
            let max_context = st
                .max_seq_length
                .unwrap_or(config.max_positions)
                .min(config.max_positions)
                .min(MAX_SEQ);
            let tokens = max_tokens.max(max_context);
            let weights = EncoderWeights::load(file.as_ref(), &registry, &config)?;
            let kind = format!("{:?} encoder", config.kind);
            let (model, note) = match device {
                Device::Cpu => build_encoder(
                    CpuBackend,
                    config,
                    &weights,
                    st.spec,
                    precision,
                    max_batch,
                    tokens,
                    max_context,
                )?,
                Device::Cuda => cuda_encoder(
                    config,
                    &weights,
                    st.spec,
                    precision,
                    max_batch,
                    tokens,
                    max_context,
                )?,
            };
            (model, note, kind, st.spec, max_context)
        } else {
            let config = LlamaConfig::from_json(&text)?;
            let st = sentence_config(dir, Pooling::LastToken)?;
            let max_context = st
                .max_seq_length
                .unwrap_or(config.max_position_embeddings)
                .min(config.max_position_embeddings)
                .min(MAX_SEQ);
            let layout = KvLayout {
                max_tokens: max_tokens.max(max_context).max(max_batch),
                ..KvLayout::for_batch(max_batch, max_context, 16)
            };
            let weights = LlamaWeights::load(file.as_ref(), &registry, &config)?;
            let kind = format!("{} decoder", config.architecture.name());
            let (model, note) = match device {
                Device::Cpu => {
                    build_decoder(CpuBackend, config, &weights, st.spec, precision, layout)?
                }
                Device::Cuda => cuda_decoder(config, &weights, st.spec, precision, layout)?,
            };
            (model, note, kind, st.spec, max_context)
        };
        let description = format!(
            "{kind} on {note}, {}, {} pooling{}, {} dims, up to {} inputs and {} tokens a call, {} tokens an input",
            precision.weights.name(),
            spec.pooling.name(),
            if spec.normalize { ", normalized" } else { "" },
            model.dim(),
            model.max_batch(),
            model.max_tokens(),
            max_context.min(model.max_context()),
        );
        Ok(Self {
            model,
            tokenizer,
            spec,
            description,
        })
    }

    pub fn dim(&self) -> usize {
        self.model.dim()
    }

    /// The tokens of `text`, as the model's tokenizer makes them (with its
    /// special tokens).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        Ok(self.tokenizer.encode(text)?)
    }

    /// One vector per input, in order.
    pub fn embed_ids(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, EngineError> {
        Ok(embed_all(self.model.as_mut(), inputs)?)
    }

    /// One vector per text, in order.
    pub fn embed_texts(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, EngineError> {
        let ids = texts
            .iter()
            .map(|t| self.encode(t))
            .collect::<Result<Vec<_>, _>>()?;
        self.embed_ids(&ids)
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_encoder(
    config: EncoderConfig,
    weights: &EncoderWeights,
    spec: EmbedSpec,
    precision: Precision,
    max_batch: usize,
    max_tokens: usize,
    max_context: usize,
) -> Result<(Box<dyn EmbeddingModel>, String), EngineError> {
    let backend = attunellm_cuda::CudaBackend::new()?;
    build_encoder(
        backend,
        config,
        weights,
        spec,
        precision,
        max_batch,
        max_tokens,
        max_context,
    )
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn cuda_encoder(
    _: EncoderConfig,
    _: &EncoderWeights,
    _: EmbedSpec,
    _: Precision,
    _: usize,
    _: usize,
    _: usize,
) -> Result<(Box<dyn EmbeddingModel>, String), EngineError> {
    Err(EngineError::NoCuda)
}

#[cfg(feature = "cuda")]
fn cuda_decoder(
    config: LlamaConfig,
    weights: &LlamaWeights,
    spec: EmbedSpec,
    precision: Precision,
    layout: KvLayout,
) -> Result<(Box<dyn EmbeddingModel>, String), EngineError> {
    let backend = attunellm_cuda::CudaBackend::new()?;
    build_decoder(backend, config, weights, spec, precision, layout)
}

#[cfg(not(feature = "cuda"))]
fn cuda_decoder(
    _: LlamaConfig,
    _: &LlamaWeights,
    _: EmbedSpec,
    _: Precision,
    _: KvLayout,
) -> Result<(Box<dyn EmbeddingModel>, String), EngineError> {
    Err(EngineError::NoCuda)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(files: &[(&str, &str)]) -> tempdir_lite::Dir {
        let d = tempdir_lite::Dir::new();
        for (name, text) in files {
            let path = d.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        d
    }

    /// A temporary folder, removed when dropped (no extra dependency).
    mod tempdir_lite {
        use std::path::{Path, PathBuf};
        use std::sync::atomic::{AtomicUsize, Ordering};

        static NEXT: AtomicUsize = AtomicUsize::new(0);

        pub struct Dir(PathBuf);

        impl Dir {
            pub fn new() -> Self {
                let n = NEXT.fetch_add(1, Ordering::Relaxed);
                let p = std::env::temp_dir()
                    .join(format!("attunellm-embed-{}-{n}", std::process::id()));
                std::fs::create_dir_all(&p).unwrap();
                Self(p)
            }
            pub fn path(&self) -> &Path {
                &self.0
            }
        }

        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    const MODULES: &str = r#"[{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}]"#;

    #[test]
    fn reads_pooling_normalize_and_length_from_sentence_transformers() {
        let d = dir(&[
            ("modules.json", MODULES),
            (
                "1_Pooling/config.json",
                r#"{"word_embedding_dimension": 384, "pooling_mode_cls_token": false, "pooling_mode_mean_tokens": true, "pooling_mode_max_tokens": false}"#,
            ),
            (
                "sentence_bert_config.json",
                r#"{"max_seq_length": 256, "do_lower_case": false}"#,
            ),
        ]);
        let c = sentence_config(d.path(), Pooling::Cls).unwrap();
        assert_eq!(
            c.spec,
            EmbedSpec {
                pooling: Pooling::Mean,
                normalize: true
            }
        );
        assert_eq!(c.max_seq_length, Some(256));
        assert!(is_embedding_model(d.path()));
    }

    #[test]
    fn without_the_files_the_default_pooling_is_normalized() {
        let d = dir(&[]);
        let c = sentence_config(d.path(), Pooling::LastToken).unwrap();
        assert_eq!(
            c.spec,
            EmbedSpec {
                pooling: Pooling::LastToken,
                normalize: true
            }
        );
        assert!(!is_embedding_model(d.path()));
    }

    #[test]
    fn a_dense_module_or_max_pooling_is_refused() {
        let dense = MODULES.replace("Normalize", "Dense");
        let d = dir(&[
            ("modules.json", &dense),
            (
                "1_Pooling/config.json",
                r#"{"pooling_mode_cls_token": true}"#,
            ),
        ]);
        assert!(sentence_config(d.path(), Pooling::Cls).is_err());
        let d = dir(&[
            ("modules.json", MODULES),
            (
                "1_Pooling/config.json",
                r#"{"pooling_mode_max_tokens": true}"#,
            ),
        ]);
        assert!(sentence_config(d.path(), Pooling::Cls).is_err());
    }
}
