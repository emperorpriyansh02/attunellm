//! Embedding models behind one door: `Embedder::open` reads a model folder
//! and builds an encoder (BERT, XLM-RoBERTa, NomicBERT) or a decoder that
//! embeds with its hidden states (Qwen3-Embedding, gte-Qwen2, and
//! EmbeddingGemma 1 and 2, whose tokens see later ones too), with the pooling, the
//! layers after it and the normalization sentence-transformers records beside
//! the weights:
//!
//! - `modules.json`: the module list; a `Normalize` module scales vectors to
//!   unit length, a `Dense` one has weights and a `config.json` of its own;
//! - the Pooling module's `config.json`: CLS, mean or last token;
//! - `sentence_bert_config.json`: `max_seq_length`, where inputs are cut;
//! - `config_sentence_transformers.json`: what to put before a text for a
//!   task (`prompts`), which a request asks for by name.
//!
//! Without those files an encoder takes CLS and a decoder its last token,
//! both normalized.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use attunellm_core::{
    Backend, Dense, DenseActivation, Dtype, EmbedSpec, EmbeddingModel, Pooling, Precision,
    Projected, TextTokenizer, embed_all, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::open_model_weights;
use attunellm_model::{
    Encoder, EncoderConfig, EncoderWeights, KvLayout, Llama, LlamaConfig, LlamaWeights, ModelError,
    embedding_projection,
};
use attunellm_quant::DequantRegistry;
use attunellm_tokenizer::HfTokenizer;
use serde_json::Value;

use crate::{Device, EngineError, PrecisionChoice, read};

/// The longest input an embedding call takes by default.
const MAX_SEQ: usize = 8192;

/// What sentence-transformers' files say about a model folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SentenceConfig {
    pub spec: EmbedSpec,
    /// `max_seq_length`, if given.
    pub max_seq_length: Option<usize>,
    /// The folders of the layers after the pooling, in order.
    pub dense: Vec<(PathBuf, DenseActivation)>,
    pub prompts: Prompts,
}

/// What a model's texts begin with, by the name of the task.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Prompts {
    named: BTreeMap<String, String>,
    /// The name for a text that comes without one.
    default: Option<String>,
}

impl Prompts {
    fn read(dir: &Path) -> Self {
        let config = json(dir, "config_sentence_transformers.json").unwrap_or_default();
        let named = config["prompts"].as_object().into_iter().flatten();
        Self {
            named: named
                .filter_map(|(name, p)| Some((name.clone(), p.as_str()?.to_string())))
                .collect(),
            default: config["default_prompt_name"].as_str().map(str::to_string),
        }
    }

    /// The text to put before an input for `name`, or why there is none.
    pub fn get(&self, name: Option<&str>) -> Result<&str, String> {
        let Some(name) = name.or(self.default.as_deref()) else {
            return Ok("");
        };
        self.named.get(name).map(String::as_str).ok_or_else(|| {
            let names: Vec<&str> = self.named.keys().map(String::as_str).collect();
            match names.is_empty() {
                true => format!("prompt_name `{name}`: this model names no prompts"),
                false => format!("prompt_name `{name}`: use one of {}", names.join(", ")),
            }
        })
    }
}

/// The weights of the `Dense` layer in `dir`.
fn dense(dir: &Path, activation: DenseActivation) -> Result<Dense, EngineError> {
    let file = open_model_weights(dir)?;
    let registry = DequantRegistry::with_defaults();
    let weight = load_f32(file.as_ref(), &registry, "linear.weight")?;
    let ins = file.tensor_info("linear.weight")?.shape.last().copied();
    let bias = match file.tensor_info("linear.bias") {
        Ok(_) => Some(load_f32(file.as_ref(), &registry, "linear.bias")?),
        Err(_) => None,
    };
    Dense::new(weight, bias, ins.unwrap_or(0), activation).ok_or_else(|| {
        let what = format!("the layer in {} has no whole rows", dir.display());
        EngineError::Model(ModelError::Config(what))
    })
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
            dense: Vec::new(),
            prompts: Prompts::read(dir),
        });
    };
    let unsupported = |what: String| Err(EngineError::Model(ModelError::Unsupported(what)));
    let mut pooling = None;
    let mut normalize = false;
    let mut dense = Vec::new();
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
                // sentence-transformers 6 names the one; before it, each had
                // a switch.
                let chosen: Vec<Pooling> = [
                    ("pooling_mode_cls_token", "cls", Pooling::Cls),
                    ("pooling_mode_mean_tokens", "mean", Pooling::Mean),
                    ("pooling_mode_lasttoken", "lasttoken", Pooling::LastToken),
                ]
                .into_iter()
                .filter(|(key, name, _)| on(key) || c["pooling_mode"] == *name)
                .map(|(_, _, p)| p)
                .collect();
                match chosen.as_slice() {
                    [one] => pooling = Some(*one),
                    _ => return unsupported(format!("the pooling in {path}")),
                }
            }
            "Dense" if normalize => {
                return unsupported("a layer after the vectors are normalized".to_string());
            }
            "Dense" => {
                let c = json(dir, &format!("{path}/config.json")).unwrap_or_default();
                let name = c["activation_function"].as_str().unwrap_or("Identity");
                let activation = match name.rsplit('.').next().unwrap_or_default() {
                    "Identity" => DenseActivation::Identity,
                    "Tanh" => DenseActivation::Tanh,
                    "ReLU" => DenseActivation::Relu,
                    other => return unsupported(format!("activation `{other}` in {path}")),
                };
                dense.push((dir.join(path), activation));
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
        dense,
        prompts: Prompts::read(dir),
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
    pub prompts: Prompts,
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
        let encoder = EncoderConfig::is_encoder(&text);
        let st = sentence_config(
            dir,
            match encoder {
                true => Pooling::Cls,
                false => Pooling::LastToken,
            },
        )?;
        // Layers of its own come between a model's pooling and normalizing.
        // EmbeddingGemma 2 has its one among its weights, as if for each
        // token, which is the same after a mean.
        let mut layers = Vec::new();
        if !encoder {
            let config = LlamaConfig::from_json(&text)?;
            let weight = embedding_projection(file.as_ref(), &registry, &config)?;
            let identity = DenseActivation::Identity;
            layers.extend(weight.and_then(|w| Dense::new(w, None, config.hidden_size, identity)));
        }
        for (dir, activation) in &st.dense {
            layers.push(dense(dir, *activation)?);
        }
        let pooled = EmbedSpec {
            normalize: st.spec.normalize && layers.is_empty(),
            ..st.spec
        };
        let (model, note, kind, max_context) = if encoder {
            let config = EncoderConfig::from_json(&text)?;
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
                    pooled,
                    precision,
                    max_batch,
                    tokens,
                    max_context,
                )?,
                Device::Cuda => cuda_encoder(
                    config,
                    &weights,
                    pooled,
                    precision,
                    max_batch,
                    tokens,
                    max_context,
                )?,
            };
            (model, note, kind, max_context)
        } else {
            let config = LlamaConfig::from_json(&text)?;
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
                    build_decoder(CpuBackend, config, &weights, pooled, precision, layout)?
                }
                Device::Cuda => cuda_decoder(config, &weights, pooled, precision, layout)?,
            };
            (model, note, kind, max_context)
        };
        let spec = st.spec;
        let model = if layers.is_empty() {
            model
        } else {
            let projected = Projected::new(model, layers, spec.normalize).ok_or_else(|| {
                let what = "a layer after the pooling takes vectors of another length";
                EngineError::Model(ModelError::Config(what.to_string()))
            })?;
            Box::new(projected)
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
            prompts: st.prompts,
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
    fn layers_after_the_pooling_and_prompts_are_read() {
        // google/embeddinggemma-300m's list.
        let modules = MODULES.replace(
            r#"{"idx": 2, "name": "2", "path": "2_Normalize""#,
            r#"{"idx": 2, "path": "2_Dense", "type": "sentence_transformers.models.Dense"},
               {"idx": 3, "path": "3_Dense", "type": "sentence_transformers.models.Dense"},
               {"idx": 4, "path": "4_Normalize""#,
        );
        let identity = r#"{"activation_function": "torch.nn.modules.linear.Identity"}"#;
        let tanh = r#"{"activation_function": "torch.nn.modules.activation.Tanh"}"#;
        let named = r#"{"prompts": {"query": "task: search result | query: ", "document": "title: none | text: "},
            "default_prompt_name": null}"#;
        let files = [
            ("modules.json", modules.as_str()),
            ("1_Pooling/config.json", r#"{"pooling_mode": "mean"}"#),
            ("2_Dense/config.json", identity),
            ("3_Dense/config.json", tanh),
            ("config_sentence_transformers.json", named),
        ];
        let d = dir(&files);
        let c = sentence_config(d.path(), Pooling::Cls).unwrap();
        assert_eq!((c.spec.pooling, c.spec.normalize), (Pooling::Mean, true));
        let of = |name: &str| d.path().join(name);
        assert_eq!(
            c.dense,
            [
                (of("2_Dense"), DenseActivation::Identity),
                (of("3_Dense"), DenseActivation::Tanh)
            ]
        );
        assert_eq!(c.prompts.get(None), Ok(""));
        assert_eq!(c.prompts.get(Some("document")), Ok("title: none | text: "));
        let why = c.prompts.get(Some("code")).unwrap_err();
        assert!(why.ends_with("use one of document, query"), "{why}");

        let by_default = named.replace("null", r#""query""#);
        let d = dir(&[
            files[0],
            files[1],
            files[2],
            files[3],
            (files[4].0, &by_default),
        ]);
        let c = sentence_config(d.path(), Pooling::Cls).unwrap();
        assert!(c.prompts.get(None).unwrap().starts_with("task: search"));
    }

    #[test]
    fn what_no_layer_here_does_is_refused() {
        let refused = |modules: &str, pooling: &str| {
            let d = dir(&[
                ("modules.json", modules),
                ("1_Pooling/config.json", pooling),
            ]);
            sentence_config(d.path(), Pooling::Cls).is_err()
        };
        let cls = r#"{"pooling_mode_cls_token": true}"#;
        assert!(!refused(MODULES, cls));
        assert!(refused(MODULES, r#"{"pooling_mode_max_tokens": true}"#));
        assert!(refused(MODULES, r#"{"pooling_mode": "max"}"#));
        assert!(refused(&MODULES.replace("Normalize", "LSTM"), cls));
        // A layer after the normalizing.
        let late = MODULES.replace(
            "]",
            r#", {"idx": 3, "path": "3_Dense", "type": "sentence_transformers.models.Dense"}]"#,
        );
        assert!(refused(&late, cls));
    }
}
