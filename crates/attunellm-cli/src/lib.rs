//! The `Engine`: one object that opens a model folder (config, weights,
//! tokenizer) and turns prompts into text on a chosen device, one at a time
//! or many at once: continuous batching with chunked prefill over a paged KV
//! cache, greedy or sampled, all at once or arriving over time (a load
//! test). It also measures the device's step time against the batch size and
//! can choose the batch size from it. It wires the adapters to the core's
//! use cases; the `attunellm` command and the tests drive it.

use std::path::Path;
use std::time::Instant;

use attunellm_core::{
    Arrival, AttentionKernel, AttentionPlan, Backend, BackendError, BatchLanguageModel,
    GenerateError, LanguageModel, LineFit, LoadReport, Policy, Request, RequestStats,
    SamplingParams, SchedulerConfig, StepModel, SystemClock, TextTokenizer, TokenizerError,
    TuneReport, TuneSpec, WeightError, fit_line, generate, measure_steps, poisson_arrivals, serve,
    tune_attention,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, ModelError};
use attunellm_quant::DequantRegistry;
use attunellm_tokenizer::HfTokenizer;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("cannot read {path}: {source}")]
    Read {
        path: String,
        source: std::io::Error,
    },
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Weights(#[from] WeightError),
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    #[error(transparent)]
    Generate(#[from] GenerateError),
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error("unknown device `{0}`: use cpu or cuda")]
    UnknownDevice(String),
    #[error("this build has no CUDA support: rebuild with `--features cuda`")]
    NoCuda,
}

/// Where the model runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda,
}

impl std::str::FromStr for Device {
    type Err = EngineError;

    fn from_str(s: &str) -> Result<Self, EngineError> {
        match s {
            "cpu" => Ok(Device::Cpu),
            "cuda" => Ok(Device::Cuda),
            other => Err(EngineError::UnknownDevice(other.to_string())),
        }
    }
}

/// How much the engine holds. The KV cache is in pages of `page_size`
/// tokens: `kv_pages` of them, or by default enough for `max_batch`
/// sequences of `max_context` tokens each. A step feeds at most `max_tokens`
/// tokens (at least one per sequence). Pages are kept for reuse when
/// `prefix_cache` is on, and waiting requests join in `policy` order.
/// `attention` picks the attention kernels: measured at startup, or fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_context: usize,
    pub max_batch: usize,
    pub max_tokens: usize,
    pub page_size: usize,
    pub kv_pages: Option<usize>,
    pub prefix_cache: bool,
    pub policy: Policy,
    pub attention: AttentionChoice,
}

/// How the attention kernels are chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttentionChoice {
    /// The startup tuner checks and times every kernel the device offers.
    #[default]
    Auto,
    /// One kernel for every step, unchecked.
    Fixed(AttentionKernel),
}

impl std::str::FromStr for AttentionChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        if s == "auto" {
            return Ok(AttentionChoice::Auto);
        }
        AttentionKernel::from_name(s)
            .map(AttentionChoice::Fixed)
            .ok_or_else(|| {
                format!("unknown attention `{s}`: use auto, reference, grouped, split-kv or tiled")
            })
    }
}

impl Default for Limits {
    /// One sequence of 2,048 tokens, in pages of 16, steps of 256 tokens,
    /// with the prefix cache on and the longest cached prefix first.
    fn default() -> Self {
        Self {
            max_context: 2048,
            max_batch: 1,
            max_tokens: 256,
            page_size: 16,
            kv_pages: None,
            prefix_cache: true,
            policy: Policy::LongestPrefix,
            attention: AttentionChoice::Auto,
        }
    }
}

impl Limits {
    fn layout(&self) -> KvLayout {
        let full = KvLayout::for_batch(self.max_batch, self.max_context, self.page_size);
        KvLayout {
            pages: self.kv_pages.unwrap_or(full.pages),
            max_tokens: self.max_tokens.max(self.max_batch),
            ..full
        }
    }
}

/// How to generate: the most new tokens, whether to stop at end-of-sequence,
/// and how to pick each token.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenOptions {
    pub max_new: usize,
    /// Always generate `max_new` tokens (for benchmarks).
    pub ignore_eos: bool,
    /// Request `i` samples with seed `sampling.seed + i`.
    pub sampling: SamplingParams,
}

/// A load test: `requests` requests arriving at `rate` per second on average
/// (Poisson; 0 means all at once), their times drawn from `seed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadSpec {
    pub requests: usize,
    pub rate: f64,
    pub seed: u64,
}

/// The result of one prompt.
pub struct Completion {
    pub prompt_ids: Vec<u32>,
    pub ids: Vec<u32>,
    pub text: String,
    pub seconds: f64,
}

/// The result of many requests served together.
pub struct BatchCompletion {
    /// One per request, in order. `seconds` is each request's latency.
    pub completions: Vec<Completion>,
    /// How each request was served: arrival, first token, finish.
    pub stats: Vec<RequestStats>,
    pub report: LoadReport,
}

impl BatchCompletion {
    /// New tokens across every request.
    pub fn tokens(&self) -> usize {
        self.report.tokens
    }

    /// From the first arrival to the last finish.
    pub fn seconds(&self) -> f64 {
        self.report.seconds
    }
}

/// The step time measured at each batch size, and the line `T(B) = T0 + a·B`
/// fitted through it.
pub struct Calibration {
    /// (batch size, seconds per step)
    pub points: Vec<(usize, f64)>,
    pub fit: Option<LineFit>,
}

impl Calibration {
    pub fn model(&self) -> Option<StepModel> {
        self.fit.as_ref().map(StepModel::from_fit)
    }
}

/// A model the engine can run one sequence at a time or in batches.
trait ServingModel: LanguageModel + BatchLanguageModel {}

impl<T: LanguageModel + BatchLanguageModel> ServingModel for T {}

pub struct Engine {
    tokenizer: HfTokenizer,
    model: Box<dyn ServingModel>,
    device: String,
    stop: Vec<u32>,
    limits: Limits,
    /// The most sequences the scheduler runs at once: `limits.max_batch`, or
    /// fewer when chosen from the step-time line.
    batch: usize,
    /// What the attention tuner found, if it ran.
    tuned: Option<TuneReport>,
}

/// Loads the weights onto `backend`. Generic over the backend, boxed behind
/// the model ports so the engine holds any of them.
fn load_on<B: Backend + 'static>(
    backend: B,
    file: &WeightFile,
    config: LlamaConfig,
    layout: KvLayout,
) -> Result<(Box<dyn ServingModel>, String), EngineError> {
    let name = backend.name();
    let registry = DequantRegistry::with_defaults();
    let model = Llama::load(backend, file, &registry, config, layout)?;
    Ok((Box::new(model), name))
}

#[cfg(feature = "cuda")]
fn load_on_cuda(
    file: &WeightFile,
    config: LlamaConfig,
    layout: KvLayout,
) -> Result<(Box<dyn ServingModel>, String), EngineError> {
    load_on(attunellm_cuda::CudaBackend::new()?, file, config, layout)
}

#[cfg(not(feature = "cuda"))]
fn load_on_cuda(
    _: &WeightFile,
    _: LlamaConfig,
    _: KvLayout,
) -> Result<(Box<dyn ServingModel>, String), EngineError> {
    Err(EngineError::NoCuda)
}

/// The end-of-sequence ids in a config: a single number or a list.
fn stop_tokens(config: &serde_json::Value) -> Vec<u32> {
    match &config["eos_token_id"] {
        serde_json::Value::Number(n) => n.as_u64().map(|v| vec![v as u32]).unwrap_or_default(),
        serde_json::Value::Array(list) => list
            .iter()
            .filter_map(|v| v.as_u64())
            .map(|v| v as u32)
            .collect(),
        _ => Vec::new(),
    }
}

fn read(path: &Path) -> Result<String, EngineError> {
    std::fs::read_to_string(path).map_err(|source| EngineError::Read {
        path: path.display().to_string(),
        source,
    })
}

impl Engine {
    /// Opens a Hugging Face model folder: `config.json`, `model.safetensors`
    /// and `tokenizer.json`, on `device`, with room for `limits`.
    pub fn open(
        dir: impl AsRef<Path>,
        limits: Limits,
        device: Device,
    ) -> Result<Self, EngineError> {
        let dir = dir.as_ref();
        let config_text = read(&dir.join("config.json"))?;
        let config = LlamaConfig::from_json(&config_text)?;
        let raw: serde_json::Value =
            serde_json::from_str(&config_text).map_err(|e| ModelError::Config(e.to_string()))?;
        let file = WeightFile::open(dir.join("model.safetensors"))?;
        let (model, device) = match device {
            Device::Cpu => load_on(CpuBackend, &file, config, limits.layout())?,
            Device::Cuda => load_on_cuda(&file, config, limits.layout())?,
        };
        let tokenizer = HfTokenizer::from_file(dir.join("tokenizer.json"))?;
        Ok(Self {
            tokenizer,
            model,
            device,
            stop: stop_tokens(&raw),
            batch: limits.max_batch,
            limits,
            tuned: None,
        })
        .and_then(|mut engine| {
            match limits.attention {
                AttentionChoice::Auto => {
                    engine.tune(&engine.tune_spec())?;
                }
                AttentionChoice::Fixed(kernel) => {
                    engine.model.set_attention_plan(AttentionPlan::only(kernel));
                }
            }
            Ok(engine)
        })
    }

    /// The tuner's shapes for these limits: the batch (at most 32) at a
    /// context of 512 or half the limit, and a full step of prompt tokens.
    pub fn tune_spec(&self) -> TuneSpec {
        let l = &self.limits;
        TuneSpec {
            decode_batch: l.max_batch.min(32),
            context: (l.max_context / 2).min(512),
            prefill_tokens: l.max_tokens.min(256),
            ..TuneSpec::default()
        }
    }

    /// Checks and times every attention kernel, and uses the fastest correct
    /// ones from now on.
    pub fn tune(&mut self, spec: &TuneSpec) -> Result<&TuneReport, EngineError> {
        let report = tune_attention(self.model.as_mut(), spec)?;
        Ok(self.tuned.insert(report))
    }

    /// The attention tuner's last report, if it ran.
    pub fn tune_report(&self) -> Option<&TuneReport> {
        self.tuned.as_ref()
    }

    /// The attention kernels in use.
    pub fn attention_plan(&self) -> AttentionPlan {
        self.model.attention_plan()
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// The most sequences served at once.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// The device the model runs on, as its backend names it.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// Encodes the prompt, generates up to `max_new` tokens greedily and decodes them.
    pub fn complete(&mut self, prompt: &str, max_new: usize) -> Result<Completion, EngineError> {
        let prompt_ids = self.tokenizer.encode(prompt)?;
        let start = Instant::now();
        let ids = generate(self.model.as_mut(), &prompt_ids, max_new, &self.stop)?;
        let seconds = start.elapsed().as_secs_f64();
        let text = self.tokenizer.decode(&ids)?;
        Ok(Completion {
            prompt_ids,
            ids,
            text,
            seconds,
        })
    }

    /// Serves every prompt at once: up to `batch()` at a time, each waiting
    /// one taking the place of one that finishes.
    pub fn complete_batch(
        &mut self,
        prompts: &[String],
        options: &GenOptions,
    ) -> Result<BatchCompletion, EngineError> {
        let load = LoadSpec {
            requests: prompts.len(),
            rate: 0.0,
            seed: 0,
        };
        self.serve_load(prompts, &load, options)
    }

    /// A load test: `load.requests` requests, cycling through `prompts`,
    /// arriving over time as `load` says, served as they come.
    pub fn serve_load(
        &mut self,
        prompts: &[String],
        load: &LoadSpec,
        options: &GenOptions,
    ) -> Result<BatchCompletion, EngineError> {
        let encoded = prompts
            .iter()
            .map(|p| self.tokenizer.encode(p))
            .collect::<Result<Vec<_>, _>>()?;
        let stop = if options.ignore_eos {
            Vec::new()
        } else {
            self.stop.clone()
        };
        let times = poisson_arrivals(load.requests, load.rate, load.seed);
        let arrivals: Vec<Arrival> = times
            .into_iter()
            .enumerate()
            .map(|(id, at)| Arrival {
                at,
                request: Request {
                    id,
                    prompt: encoded[id % encoded.len()].clone(),
                    max_new: options.max_new,
                    stop: stop.clone(),
                    sampling: SamplingParams {
                        seed: options.sampling.seed.wrapping_add(id as u64),
                        ..options.sampling
                    },
                },
            })
            .collect();
        let config = SchedulerConfig {
            max_batch: self.batch,
            prefix_cache: self.limits.prefix_cache,
            policy: self.limits.policy,
            ..SchedulerConfig::for_model(self.model.as_ref())
        };
        let stats = serve(
            self.model.as_mut(),
            config,
            arrivals,
            &mut SystemClock::start(),
        )?;
        let completions = stats
            .iter()
            .map(|s| {
                Ok(Completion {
                    prompt_ids: encoded[s.id % encoded.len()].clone(),
                    ids: s.tokens.clone(),
                    text: self.tokenizer.decode(&s.tokens)?,
                    seconds: s.latency(),
                })
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        Ok(BatchCompletion {
            completions,
            report: LoadReport::from_stats(&stats),
            stats,
        })
    }

    /// Times one decoding step at each batch size, with every sequence
    /// `context` tokens long, averaged over `steps` steps, and fits
    /// `T(B) = T0 + a·B` through the points.
    pub fn calibrate(
        &mut self,
        batch_sizes: &[usize],
        context: usize,
        steps: usize,
    ) -> Result<Calibration, EngineError> {
        let points = measure_steps(self.model.as_mut(), batch_sizes, context, steps)?;
        let xy: Vec<(f64, f64)> = points.iter().map(|&(b, t)| (b as f64, t)).collect();
        Ok(Calibration {
            fit: fit_line(&xy),
            points,
        })
    }

    /// Chooses the batch size: calibrates up to `limits.max_batch` sequences
    /// of `context` tokens, then takes the largest batch whose step stays
    /// within `step_seconds`, so every user gets a token at least that often.
    pub fn auto_batch(
        &mut self,
        step_seconds: f64,
        context: usize,
    ) -> Result<Calibration, EngineError> {
        let max = self.limits.max_batch;
        let mut sizes: Vec<usize> = std::iter::successors(Some(1), |&b| Some(b * 2))
            .take_while(|&b| b < max)
            .collect();
        sizes.push(max);
        let calibration = self.calibrate(&sizes, context, 8)?;
        if let Some(m) = calibration.model() {
            self.batch = m.batch_for_step_time(step_seconds).min(max);
        }
        Ok(calibration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_one_or_many_stop_tokens() {
        assert_eq!(
            stop_tokens(&serde_json::json!({"eos_token_id": 0})),
            vec![0]
        );
        assert_eq!(
            stop_tokens(&serde_json::json!({"eos_token_id": [2, 7]})),
            vec![2, 7]
        );
        assert!(stop_tokens(&serde_json::json!({})).is_empty());
    }

    #[test]
    fn limits_give_the_kv_pages_and_at_least_one_token_per_sequence() {
        let limits = Limits {
            max_context: 100,
            max_batch: 300,
            max_tokens: 64,
            page_size: 16,
            kv_pages: None,
            ..Limits::default()
        };
        let layout = limits.layout();
        assert_eq!((layout.pages, layout.max_tokens), (300 * 7, 300));
        let fewer = Limits {
            kv_pages: Some(50),
            ..limits
        };
        assert_eq!(fewer.layout().pages, 50);
    }

    #[test]
    fn reads_a_device_name() {
        assert_eq!("cpu".parse::<Device>().unwrap(), Device::Cpu);
        assert_eq!("cuda".parse::<Device>().unwrap(), Device::Cuda);
        assert!(matches!(
            "tpu".parse::<Device>(),
            Err(EngineError::UnknownDevice(d)) if d == "tpu"
        ));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_without_the_feature_is_a_clear_error() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../attunellm-model/tests/fixtures/tiny_llama"
        );
        let config_and_weights_only = Engine::open(dir, Limits::default(), Device::Cuda);
        assert!(matches!(config_and_weights_only, Err(EngineError::NoCuda)));
    }

    #[test]
    fn a_missing_folder_is_a_read_error() {
        assert!(matches!(
            Engine::open("no/such/model", Limits::default(), Device::Cpu),
            Err(EngineError::Read { .. })
        ));
    }
}
