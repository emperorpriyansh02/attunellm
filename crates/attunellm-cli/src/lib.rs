//! The `Engine`: one object that opens a model folder (config, weights,
//! tokenizer) and turns prompts into text on a chosen device, one at a time
//! or many at once: continuous batching with chunked prefill over a paged KV
//! cache, greedy or sampled, all at once or arriving over time (a load
//! test). It also measures the device's step time against the batch size and
//! can choose the batch size from it. It wires the adapters to the core's
//! use cases; the `attunellm` command and the tests drive it.
//!
//! On a GPU the engine stores the model in `f16` when that is safe: by
//! default it checks the `f16` model's logits against the `f32` model's on a
//! few probe texts first, and keeps `f32` if they disagree.

pub mod embed;
#[cfg(feature = "cuda")]
pub mod profile;
pub mod server;
pub mod sight;
pub mod speech;

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use attunellm_core::{
    Arrival, AttentionKernel, AttentionPlan, Backend, BackendError, BatchLanguageModel, Drafts,
    Dtype, GenerateError, LanguageModel, LineFit, LiveIo, LoadReport, Media, Policy, Precision,
    PrecisionCheck, Request, RequestStats, SamplingParams, SchedulerConfig, StepModel, SystemClock,
    TextTokenizer, TokenizerError, TuneReport, TuneSpec, WeightError, WeightSource, argmax,
    compare_logits, fit_line, generate, logits_along, measure_steps, poisson_arrivals, serve,
    serve_live, tune_attention,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::open_model_weights;
use attunellm_model::{
    Drafter, Fit, KvLayout, LazyLlamaWeights, Llama, LlamaConfig, LlamaWeightSet, ModelError,
    TowerWeights, WithHead,
};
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
    #[error("server: {0}")]
    Server(String),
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
/// `precision` says how the model is stored, and `graphs` whether decode
/// steps are replayed from device graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_context: usize,
    pub max_batch: usize,
    pub max_tokens: usize,
    pub page_size: usize,
    pub kv_pages: Option<usize>,
    pub prefix_cache: bool,
    /// Speculative decoding with drafts from the text itself.
    pub drafts: Option<Drafts>,
    pub policy: Policy,
    pub attention: AttentionChoice,
    pub precision: PrecisionChoice,
    /// How the KV cache is stored, if not as `precision` has it.
    pub kv_cache: Option<Dtype>,
    /// Bytes of the host's memory for KV pages the cache has no room for.
    pub kv_host_bytes: usize,
    pub graphs: bool,
    /// Load what reads the pictures in a chat, if the model has it.
    pub pictures: bool,
    /// For each of `max_batch` sequences the longest context the model reads,
    /// or that fits on the GPU, in place of `max_context` and `kv_pages`, and
    /// what may change to make room for it.
    pub fit: Option<Fit>,
}

/// How the model is stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrecisionChoice {
    /// On a GPU, `f16` weights and KV cache if they pass the check against
    /// `f32`, else `f32`. On the CPU, `f32` (`f16` saves nothing there).
    #[default]
    Auto,
    /// This precision, unchecked.
    Fixed(Precision),
}

impl PrecisionChoice {
    /// Auto is `f32` on the CPU: `f16` storage only adds rounding there.
    pub fn on_cpu(self) -> Self {
        match self {
            PrecisionChoice::Auto => PrecisionChoice::Fixed(Precision::default()),
            fixed => fixed,
        }
    }
}

impl std::str::FromStr for PrecisionChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        if s == "auto" {
            return Ok(PrecisionChoice::Auto);
        }
        match Dtype::from_name(s) {
            // int8 weights; their cache is f16 unless --kv-cache says.
            Some(Dtype::I8) => Ok(PrecisionChoice::Fixed(Precision::int8())),
            Some(d @ (Dtype::F32 | Dtype::F16)) => Ok(PrecisionChoice::Fixed(Precision::all(d))),
            Some(Dtype::I4) | None => Err(format!(
                "unknown precision `{s}`: use auto, f32, f16 or int8"
            )),
        }
    }
}

/// Texts the `f16` model is checked on, each continued greedily by the
/// `f32` model before both read it.
pub const PROBE_TEXTS: [&str; 4] = [
    "The capital of France is",
    "def fibonacci(n):\n",
    "Once upon a time, in a small village by the sea,",
    "Water boils at 100 degrees Celsius because",
];

/// New tokens the `f32` model adds to each probe text.
pub const PROBE_TOKENS: usize = 32;

/// The attention tuner's tolerance with f16 in the model. Prompt chunks round
/// their activations to half before the tensor cores multiply them, so two
/// attention kernels whose outputs differ in the 7th digit can round to
/// neighbouring halves, about 1e-3 apart, and the layers after carry that
/// on: on a T4 every kernel landed within 9e-3 of the reference on SmolLM2.
/// A wrong kernel differs by about 1.
pub const F16_TUNE_TOLERANCE: f32 = 5e-2;

/// The attention tuner's tolerance for a model stored as `precision`: the
/// f16 one unless weights and cache are both f32. Int8 weights come with an
/// f16 cache and tensor-core kernels that round to half; held to the f32
/// tolerance, every int8 model was left with the reference kernel, the
/// slowest, for all its steps.
pub fn tune_tolerance(precision: Precision) -> f32 {
    if precision == Precision::all(Dtype::F32) {
        TuneSpec::default().tolerance
    } else {
        F16_TUNE_TOLERANCE
    }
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
            drafts: None,
            policy: Policy::LongestPrefix,
            attention: AttentionChoice::Auto,
            precision: PrecisionChoice::Auto,
            kv_cache: None,
            kv_host_bytes: 0,
            graphs: true,
            pictures: true,
            fit: None,
        }
    }
}

impl Limits {
    pub(crate) fn layout(&self) -> KvLayout {
        let full = KvLayout::for_batch(self.max_batch, self.max_context, self.page_size);
        KvLayout {
            pages: self.kv_pages.unwrap_or(full.pages),
            max_tokens: self.max_tokens.max(self.max_batch),
            // Without the prefix cache no page is kept to go there.
            host_bytes: if self.prefix_cache {
                self.kv_host_bytes
            } else {
                0
            },
            fit: self.fit,
            ..full
        }
    }
}

/// How to generate: the most new tokens, whether to stop at end-of-sequence,
/// and how to pick each token.
#[derive(Clone, Debug, Default, PartialEq)]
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
    /// How `f16` compared with `f32`, if the check ran.
    precision_check: Option<PrecisionCheck>,
    /// Why auto chose a precision without checking it, if it did.
    precision_note: Option<String>,
    /// Whether it reads pictures.
    sees: bool,
}

/// A model built, how `f16` fared against `f32` if that was checked, and why
/// it was not checked if auto chose without checking.
type Built = (
    Box<dyn ServingModel>,
    String,
    Option<PrecisionCheck>,
    Option<String>,
);

/// Builds the model on `backend` as `choice` says. For auto, the `f32` model
/// continues each probe and records its logits; it is then dropped, so the
/// two never share the device's memory, and the `f16` model reads the same
/// tokens. `f16` is kept if it passes, else the `f32` model is built again.
/// The model that stays gets `tower`, for pictures.
#[allow(clippy::too_many_arguments)]
fn build_on<B: Backend + Clone + 'static>(
    backend: B,
    weights: &dyn LlamaWeightSet,
    tower: Option<&TowerWeights>,
    config: LlamaConfig,
    layout: KvLayout,
    choice: PrecisionChoice,
    kv_cache: Option<Dtype>,
    probes: &[Vec<u32>],
) -> Result<Built, EngineError> {
    let name = backend.name();
    if layout.fit.is_some() && backend.free_memory().is_none() {
        return Err(EngineError::Model(ModelError::Unsupported(format!(
            "a context by the memory that is free: the {name} backend does not say how much is"
        ))));
    }
    let build_as = |layout: KvLayout, precision, tower: Option<&TowerWeights>| {
        // The tower first: the KV cache takes what memory is left.
        let tower = tower
            .map(|t| t.build(&backend, precision, layout.max_tokens))
            .transpose()?;
        let mut model =
            Llama::with_precision(backend.clone(), config.clone(), weights, layout, precision)?;
        if let Some(tower) = tower {
            model.set_tower(tower)?;
        }
        if let Some((kept, all)) = model.expert_slots().filter(|(kept, all)| kept < all) {
            eprintln!(
                "experts: {kept} of a layer's {all} on the GPU at a time, the rest in the host's memory"
            );
        }
        Ok::<_, ModelError>(model)
    };
    let build = |precision| build_as(layout, precision, tower);
    // The cache as asked for, whatever the weights; only the model to check
    // against is all f32.
    let with_cache = |p: Precision| Precision {
        kv_cache: kv_cache.unwrap_or(p.kv_cache),
        ..p
    };
    let half = with_cache(Precision::all(Dtype::F16));
    let full = Precision::all(Dtype::F32);
    let fixed = match choice {
        PrecisionChoice::Fixed(p) => Some(with_cache(p)),
        PrecisionChoice::Auto if !backend.dtypes().contains(&Dtype::F16) => Some(with_cache(full)),
        PrecisionChoice::Auto => None,
    };
    if let Some(precision) = fixed {
        return Ok((Box::new(build(precision)?), name, None, None));
    }
    // A quantized checkpoint's matrices stay as it stores them; the rest is
    // f16 (on a backend that reads none of its codes, the matrices too).
    if config.quant.is_quantized() {
        let note = format!(
            "{} matrices as the checkpoint stores them, the rest f16",
            config.quant.name()
        );
        return Ok((Box::new(build(half)?), name, None, Some(note)));
    }
    // Nor can one be read a token at a time whose encoder reads its prompts.
    if config.source.is_some() {
        let note = "f16 unchecked: an encoder reads its prompts whole".to_string();
        return Ok((Box::new(build(half)?), name, None, Some(note)));
    }
    // A model whose f16 weights take most of the device (7B and more on a
    // 15 GB GPU) gets int8 weights and an f16 cache, unchecked: neither
    // f32 nor f16 fits to check against.
    let f16_bytes = weights.values() * 2;
    let tower_bytes = tower.map_or(0, TowerWeights::values) * 2;
    let free_memory = || (backend.free_memory()).map(|free| free.saturating_sub(tower_bytes));
    if let Some(free) = free_memory()
        && backend.dtypes().contains(&Dtype::I8)
        && f16_bytes > free / 10 * 7
    {
        let note = format!(
            "int8 unchecked: the f16 model ({:.1} GB) leaves too little of {:.1} GB free for its cache",
            f16_bytes as f64 / 1e9,
            free as f64 / 1e9
        );
        return Ok((
            Box::new(build(with_cache(Precision::int8()))?),
            name,
            None,
            Some(note),
        ));
    }
    // The check needs the f32 model on the device; a bigger model than fits
    // (a 4B model on a 15 GB GPU) gets f16 unchecked, and says so.
    let f32_bytes = weights.values() * 4;
    if let Some(free) = backend.free_memory()
        && f32_bytes > free / 10 * 8
    {
        let note = format!(
            "f16 unchecked: the f32 model ({:.1} GB) does not fit in {:.1} GB free to check against",
            f32_bytes as f64 / 1e9,
            free as f64 / 1e9
        );
        return Ok((Box::new(build(half)?), name, None, Some(note)));
    }
    let to_check = KvLayout {
        fit: None,
        ..layout
    };
    let mut model = build_as(to_check, full, None)?;
    let vocab = config.vocab_size;
    let max = LanguageModel::max_context(&model);
    let mut sequences = Vec::with_capacity(probes.len());
    let mut reference = Vec::new();
    for prompt in probes.iter().filter(|p| !p.is_empty()) {
        let prompt = &prompt[..prompt.len().min(max - 1)];
        let room = (max - prompt.len()).min(PROBE_TOKENS);
        let mut tokens = prompt.to_vec();
        tokens.extend(generate(&mut model, prompt, room, &[])?);
        tokens.truncate(max);
        reference.extend(logits_along(&mut model, &tokens)?);
        sequences.push(tokens);
    }
    drop(model);
    let mut model = build(half)?;
    let mut candidate = Vec::with_capacity(reference.len());
    for tokens in &sequences {
        candidate.extend(logits_along(&mut model, tokens)?);
    }
    let check = compare_logits(&reference, &candidate, vocab);
    if check.passes() {
        Ok((Box::new(model), name, Some(check), None))
    } else {
        drop(model);
        Ok((Box::new(build(with_cache(full))?), name, Some(check), None))
    }
}

#[cfg(feature = "cuda")]
fn build_on_cuda(
    weights: &dyn LlamaWeightSet,
    tower: Option<&TowerWeights>,
    config: LlamaConfig,
    layout: KvLayout,
    choice: PrecisionChoice,
    kv_cache: Option<Dtype>,
    probes: &[Vec<u32>],
) -> Result<Built, EngineError> {
    let backend = attunellm_cuda::CudaBackend::new()?;
    build_on(
        backend, weights, tower, config, layout, choice, kv_cache, probes,
    )
}

#[cfg(not(feature = "cuda"))]
fn build_on_cuda(
    _: &dyn LlamaWeightSet,
    _: Option<&TowerWeights>,
    _: LlamaConfig,
    _: KvLayout,
    _: PrecisionChoice,
    _: Option<Dtype>,
    _: &[Vec<u32>],
) -> Result<Built, EngineError> {
    Err(EngineError::NoCuda)
}

/// The decoder's config from `config.json`'s text and, for a model that
/// writes its text in blocks, how from `generation_config.json`.
pub(crate) fn read_config(dir: &Path, text: &str) -> Result<LlamaConfig, EngineError> {
    let mut config = LlamaConfig::from_json(text)?;
    let settings = dir.join("generation_config.json");
    if let Some(blocks) = config.diffusion.filter(|_| settings.exists()) {
        config.diffusion = Some(blocks.with_settings(&read(&settings)?)?);
    }
    Ok(config)
}

/// Every id that should end a served request: the config's end-of-sequence
/// ids, `generation_config.json`'s, and the tokenizer's `eos_token` (a chat
/// model's end-of-turn token often appears only there).
pub fn served_stop_tokens(dir: &Path, tokenizer: &HfTokenizer, config_stop: &[u32]) -> Vec<u32> {
    let json = |name: &str| -> serde_json::Value {
        std::fs::read_to_string(dir.join(name))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    };
    let mut stop = config_stop.to_vec();
    stop.extend(stop_tokens(&json("generation_config.json")));
    let eos = &json("tokenizer_config.json")["eos_token"];
    let eos = eos.as_str().or_else(|| eos["content"].as_str());
    stop.extend(eos.and_then(|t| tokenizer.token_id(t)));
    stop.sort_unstable();
    stop.dedup();
    stop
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

/// A GGUF model as a model folder: given a `.gguf` file (or a folder that
/// holds one and no `config.json`), a folder under the system's temporary
/// one with `config.json`, `tokenizer.json`, `tokenizer_config.json` and
/// `generation_config.json` built from the file's metadata and `model.gguf`
/// linking to it (of a model in several files, any of which will do, a
/// link to each); any other path as it is. A `tokenizer.json` (and
/// `tokenizer_config.json`) beside the `.gguf` is used in place of the one
/// built from its metadata: needed when that one cannot be built (an
/// unknown pre-tokenizer).
///
/// A folder in Mistral's own format (`params.json`) becomes one likewise.
pub fn gguf_folder(path: &Path) -> Result<std::path::PathBuf, EngineError> {
    if attunellm_loader::is_native(path) {
        return native_folder(path);
    }
    let file = if path.is_file() && path.extension().is_some_and(|e| e == "gguf") {
        path.to_path_buf()
    } else if path.is_dir() && !path.join("config.json").exists() {
        let ggufs: Vec<_> = std::fs::read_dir(path)
            .map_err(|source| EngineError::Read {
                path: path.display().to_string(),
                source,
            })?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
            .filter(|p| !attunellm_loader::is_mmproj(p))
            .collect();
        // One model: a file, or all the files of one.
        match ggufs.first().map(|one| attunellm_loader::gguf_parts(one)) {
            Some(Ok(parts)) if parts.len() == ggufs.len() => parts[0].clone(),
            Some(Err(e)) if ggufs.len() == 1 => return Err(e.into()),
            _ => return Ok(path.to_path_buf()),
        }
    } else {
        return Ok(path.to_path_buf());
    };
    // The names of a split model's files say which they are, and Hugging
    // Face's cache has links of those names to files of others.
    let parts = attunellm_loader::gguf_parts(&file)?;
    let named = parts[0].clone();
    let beside_link = &named.parent().unwrap_or(Path::new(".")).to_path_buf();
    let real = |file: &Path| {
        file.canonicalize().map_err(|source| EngineError::Read {
            path: file.display().to_string(),
            source,
        })
    };
    let parts: Vec<_> = parts.iter().map(|p| real(p)).collect::<Result<_, _>>()?;
    let file = match parts.len() {
        1 => parts[0].clone(),
        _ => named,
    };
    let weights = attunellm_loader::GgufWeights::open(&file)?;
    let files = attunellm_loader::hf_files(&weights)?;
    let stem = file
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let size: u64 = (parts.iter())
        .map(|p| std::fs::metadata(p).map_or(0, |m| m.len()))
        .sum();
    let dir = std::env::temp_dir().join(format!("attunellm-gguf-{stem}-{size}"));
    let io = |path: &Path| {
        let path = path.display().to_string();
        move |source| EngineError::Read { path, source }
    };
    // Each file is written under a name of this call's, then renamed: two
    // engines preparing one GGUF at once never read a file half written.
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temporary = |name: &str| dir.join(format!(".{name}.{}.{call}", std::process::id()));
    let write = |name: &str, value: &serde_json::Value| -> Result<(), EngineError> {
        std::fs::write(temporary(name), value.to_string()).map_err(io(&temporary(name)))?;
        std::fs::rename(temporary(name), dir.join(name)).map_err(io(&dir.join(name)))
    };
    std::fs::create_dir_all(&dir).map_err(|source| EngineError::Read {
        path: dir.display().to_string(),
        source,
    })?;
    write("config.json", &files.config)?;
    write("generation_config.json", &files.generation_config)?;
    let beside = file.parent().unwrap_or(Path::new("."));
    match (beside.join("tokenizer.json").exists(), &files.tokenizer) {
        (true, _) => {
            for name in [
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            ] {
                if beside.join(name).exists() {
                    std::fs::copy(beside.join(name), temporary(name))
                        .map_err(io(&beside.join(name)))?;
                    std::fs::rename(temporary(name), dir.join(name))
                        .map_err(io(&dir.join(name)))?;
                }
            }
            if !beside.join("tokenizer_config.json").exists() {
                write("tokenizer_config.json", &files.tokenizer_config)?;
            }
        }
        (false, Some(tokenizer)) => {
            write("tokenizer.json", tokenizer)?;
            write("tokenizer_config.json", &files.tokenizer_config)?;
        }
        (false, None) => {
            return Err(EngineError::Model(ModelError::Unsupported(format!(
                "the tokenizer of {} (`{}`, pre-tokenizer `{}`): put the model's \
                 tokenizer.json beside the .gguf",
                file.display(),
                weights.metadata()["tokenizer.ggml.model"]
                    .as_str()
                    .unwrap_or("?"),
                weights.metadata()["tokenizer.ggml.pre"]
                    .as_str()
                    .unwrap_or("?"),
            ))));
        }
    }
    for (i, part) in parts.iter().enumerate() {
        let name = match parts.len() {
            1 => "model.gguf".to_string(),
            n => format!("model-{:05}-of-{n:05}.gguf", i + 1),
        };
        let link = temporary(&name);
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(part, &link).map_err(io(&link))?;
        std::fs::rename(&link, dir.join(&name)).map_err(io(&dir.join(&name)))?;
    }
    // The towers' file beside it, if there is one (in Hugging Face's cache
    // the links are together, the files are not).
    let _ = std::fs::remove_file(dir.join(MMPROJ));
    if let Some(towers) = attunellm_loader::find_mmproj(beside_link) {
        match attunellm_loader::MmprojWeights::open(&towers) {
            Ok(w) => {
                let mut config = w.config().clone();
                // The Gemma 4s without per-layer inputs, the larger ones, have
                // a picture's tokens see each other, which no GGUF file says.
                let small = files.config["hidden_size_per_layer_input"].as_u64();
                if config["model_type"] != "gemma3" && small.unwrap_or(0) == 0 {
                    config["text_config"]["use_bidirectional_attention"] = "vision".into();
                }
                write(SIGHT_CONFIG, &config)?;
                if !w.preprocessor().is_null() {
                    write("preprocessor_config.json", w.preprocessor())?;
                }
                let link = temporary(MMPROJ);
                let _ = std::fs::remove_file(&link);
                std::os::unix::fs::symlink(real(&towers)?, &link).map_err(io(&link))?;
                std::fs::rename(&link, dir.join(MMPROJ)).map_err(io(&dir.join(MMPROJ)))?;
            }
            Err(e) => eprintln!("{}: {e}; the model reads text only", towers.display()),
        }
    }
    Ok(dir)
}

/// A folder under the system's temporary one for what is made of `source`,
/// a file of a model in Mistral's format: named by where that is and when it
/// was written, so that another model never finds these files.
fn made_folder(source: &Path) -> Result<std::path::PathBuf, EngineError> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let io = |e| EngineError::Read {
        path: source.display().to_string(),
        source: e,
    };
    let real = source.canonicalize().map_err(io)?;
    let written = std::fs::metadata(&real).and_then(|m| m.modified());
    let mut hash = DefaultHasher::new();
    (&real, written.map_err(io)?, env!("CARGO_PKG_VERSION")).hash(&mut hash);
    Ok(std::env::temp_dir().join(format!("attunellm-mistral-{:016x}", hash.finish())))
}

/// Writes `name` in `dir` at once: another engine at the same work never
/// reads a file half written.
fn write_whole(dir: &Path, name: &str, text: &str) -> Result<(), EngineError> {
    let io = |path: &Path| {
        let path = path.display().to_string();
        move |source| EngineError::Read { path, source }
    };
    let own = dir.join(format!(".{name}.{}", std::process::id()));
    std::fs::write(&own, text).map_err(io(&own))?;
    std::fs::rename(&own, dir.join(name)).map_err(io(&dir.join(name)))
}

/// A folder for a model in Mistral's own format, with the files of Hugging
/// Face's made of its own, those it has of them, and a link to it.
fn native_folder(path: &Path) -> Result<std::path::PathBuf, EngineError> {
    let io = |path: &Path| {
        let path = path.display().to_string();
        move |source| EngineError::Read { path, source }
    };
    let dir = made_folder(&path.join(attunellm_loader::mistral_model::PARAMS))?;
    let link = dir.join(attunellm_loader::sharded::NATIVE);
    // The link goes in last: with it the folder is whole.
    if link.exists() {
        return Ok(dir);
    }
    let real = path.canonicalize().map_err(io(path))?;
    let files = attunellm_loader::native_files(&real)?;
    std::fs::create_dir_all(&dir).map_err(io(&dir))?;
    write_whole(&dir, "config.json", &files.config.to_string())?;
    let generation = files.generation_config.to_string();
    write_whole(&dir, "generation_config.json", &generation)?;
    if let Some(settings) = &files.preprocessor {
        write_whole(&dir, "preprocessor_config.json", &settings.to_string())?;
    }
    write_words(&real, &files.words, &dir)?;
    let own = dir.join(format!(".link.{}", std::process::id()));
    let _ = std::fs::remove_file(&own);
    std::os::unix::fs::symlink(&real, &own).map_err(io(&own))?;
    std::fs::rename(&own, &link).map_err(io(&link))?;
    Ok(dir)
}

/// The tokenizer's files of the model in `from`, those it has and those made
/// of its `tekken.json`, `tokenizer.json` last.
fn write_words(
    from: &Path,
    made: &attunellm_loader::TekkenFiles,
    dir: &Path,
) -> Result<(), EngineError> {
    const TOKENIZER: &str = "tokenizer.json";
    const SETTINGS: &str = "tokenizer_config.json";
    for name in [
        "processor_config.json",
        "chat_template.jinja",
        "chat_template.json",
        SETTINGS,
        TOKENIZER,
    ] {
        if from.join(name).exists() {
            write_whole(dir, name, &read(&from.join(name))?)?;
        }
    }
    if !from.join(SETTINGS).exists() {
        write_whole(dir, SETTINGS, &made.tokenizer_config.to_string())?;
    }
    if let Some(template) = made.chat_template {
        write_whole(dir, "chat_template.jinja", template)?;
    }
    match &made.tokenizer {
        Some(tokenizer) => write_whole(dir, TOKENIZER, &tokenizer.to_string()),
        None => Ok(()),
    }
}

/// The folder of a tokenizer made of the `tekken.json` in `dir`, which has no
/// other (Mistral's Voxtrals).
fn tekken_folder(dir: &Path) -> Result<std::path::PathBuf, EngineError> {
    let made = made_folder(&dir.join(attunellm_loader::mistral_model::TEKKEN))?;
    if !made.join("tokenizer.json").exists() {
        let files = attunellm_loader::tekken_files(dir)?;
        std::fs::create_dir_all(&made).map_err(|source| EngineError::Read {
            path: made.display().to_string(),
            source,
        })?;
        write_words(dir, &files, &made)?;
    }
    Ok(made)
}

/// In the folder made for a GGUF model: its towers' file, and the
/// `config.json` of those.
const MMPROJ: &str = "mmproj.gguf";
const SIGHT_CONFIG: &str = "mmproj.json";

/// The `config.json` that describes what reads pictures for the model in
/// `dir`: the model's own, or that of its `mmproj` file.
pub fn sight_config(dir: &Path) -> Result<String, EngineError> {
    match dir.join(MMPROJ).exists() {
        true => read(&dir.join(SIGHT_CONFIG)),
        false => read(&dir.join("config.json")),
    }
}

/// What reads the pictures of the model in `dir`, whose weights are `file`'s.
fn open_tower(
    dir: &Path,
    file: &dyn WeightSource,
    registry: &DequantRegistry,
) -> Result<Option<TowerWeights>, EngineError> {
    let config = sight_config(dir)?;
    Ok(match dir.join(MMPROJ).exists() {
        true => {
            let towers = attunellm_loader::MmprojWeights::open(dir.join(MMPROJ))?;
            TowerWeights::load(&towers, registry, &config)?
        }
        false => TowerWeights::load(file, registry, &config)?,
    })
}

/// The folder of a model's `tokenizer.json`, `tokenizer_config.json` and chat
/// template: the model's own, the `tokenizer-compat` in it, where Qwen4 keeps
/// them beside a tokenizer that is a Python program, or one made of Mistral's
/// `tekken.json`.
pub fn tokenizer_dir(dir: &Path) -> std::path::PathBuf {
    let beside = dir.join("tokenizer-compat");
    let has = |dir: &Path| dir.join("tokenizer.json").exists();
    if has(dir) {
        return dir.to_path_buf();
    }
    if has(&beside) {
        return beside;
    }
    if dir.join(attunellm_loader::mistral_model::TEKKEN).exists() {
        match tekken_folder(dir) {
            Ok(made) => return made,
            Err(e) => eprintln!("{}: {e}", dir.display()),
        }
    }
    dir.to_path_buf()
}

pub(crate) fn read(path: &Path) -> Result<String, EngineError> {
    std::fs::read_to_string(path).map_err(|source| EngineError::Read {
        path: path.display().to_string(),
        source,
    })
}

/// What drafts for a model (an EAGLE-3 head, or a Gemma 4's assistant), in the
/// folder `dir`, beside the weights of its `model`.
fn read_head<'a>(
    dir: &Path,
    registry: &DequantRegistry,
    config: &LlamaConfig,
    model: &'a dyn LlamaWeightSet,
) -> Result<WithHead<'a>, EngineError> {
    let text = read(&dir.join("config.json"))?;
    if !dir.join("model.safetensors").exists() && dir.join("pytorch_model.bin").exists() {
        return Err(EngineError::Model(ModelError::Unsupported(format!(
            "{}: a pytorch_model.bin (tools/convert_head.py makes a model.safetensors of it)",
            dir.display()
        ))));
    }
    let file = open_model_weights(dir)?;
    let head = Drafter::load(file.as_ref(), registry, &text, config)?;
    Ok(WithHead { model, head })
}

impl Engine {
    /// Opens a Hugging Face model folder: `config.json`, `model.safetensors`
    /// (or shards with `model.safetensors.index.json`)
    /// and `tokenizer.json`, on `device`, with room for `limits`.
    pub fn open(
        dir: impl AsRef<Path>,
        limits: Limits,
        device: Device,
    ) -> Result<Self, EngineError> {
        Self::open_with_head(dir, None, limits, device)
    }

    /// `open`, with what drafts for the model from the folder `head`: an
    /// EAGLE-3 head or a Gemma 4's assistant (`config.json` and
    /// `model.safetensors`).
    pub fn open_with_head(
        dir: impl AsRef<Path>,
        head: Option<&Path>,
        limits: Limits,
        device: Device,
    ) -> Result<Self, EngineError> {
        let dir = &gguf_folder(dir.as_ref())?;
        let config_text = read(&dir.join("config.json"))?;
        let config = read_config(dir, &config_text)?;
        let raw: serde_json::Value =
            serde_json::from_str(&config_text).map_err(|e| ModelError::Config(e.to_string()))?;
        if device == Device::Cuda && !cfg!(feature = "cuda") {
            return Err(EngineError::NoCuda);
        }
        let file = open_model_weights(dir)?;
        let tokenizer = HfTokenizer::from_file(tokenizer_dir(dir).join("tokenizer.json"))?;
        // Read a layer at a time while the model uploads it: an 8B model is
        // 33 GB in f32, more than the host may have.
        let registry = DequantRegistry::with_defaults();
        let own = LazyLlamaWeights::new(file.as_ref(), &registry, &config);
        let with_head = match head {
            Some(dir) => Some(read_head(dir, &registry, &config, &own)?),
            None => None,
        };
        let weights: &dyn LlamaWeightSet = match &with_head {
            Some(both) => both,
            None => &own,
        };
        let tower = match limits.pictures {
            true => open_tower(dir, file.as_ref(), &registry)?,
            false => None,
        };
        let layout = limits.layout();
        let (choice, kv) = (limits.precision, limits.kv_cache);
        let (mut model, device, precision_check, precision_note) = match device {
            Device::Cpu => build_on(
                CpuBackend,
                weights,
                tower.as_ref(),
                config.clone(),
                layout,
                choice.on_cpu(),
                kv,
                &[],
            )?,
            Device::Cuda => {
                let probes = PROBE_TEXTS
                    .iter()
                    .map(|t| tokenizer.encode(t))
                    .collect::<Result<Vec<_>, _>>()?;
                build_on_cuda(
                    weights,
                    tower.as_ref(),
                    config.clone(),
                    layout,
                    choice,
                    kv,
                    &probes,
                )?
            }
        };
        drop(with_head);
        drop(own);
        model.set_graphs(limits.graphs);
        // A recurrent model may hold state for fewer sequences than asked.
        let batch = limits.max_batch.min(model.max_batch());
        Ok(Self {
            tokenizer,
            model,
            device,
            stop: stop_tokens(&raw),
            batch,
            limits,
            tuned: None,
            precision_check,
            precision_note,
            sees: tower.is_some(),
        })
        .and_then(|mut engine| {
            match limits.attention {
                // One with an encoder has no steps of any length to time.
                AttentionChoice::Auto if engine.model.starts_answer().is_some() => {}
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
    /// context of 512 or half the limit, and a prompt of 1,024 tokens or a
    /// full step.
    /// The tolerance is `tune_tolerance`'s.
    pub fn tune_spec(&self) -> TuneSpec {
        let l = &self.limits;
        TuneSpec {
            decode_batch: l.max_batch.min(32),
            context: (l.max_context / 2).min(512),
            // The model's own: `Limits::fit` may have made its steps shorter.
            prefill_tokens: self.step_tokens().min(1024),
            tolerance: tune_tolerance(self.precision()),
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

    /// How the model is stored.
    pub fn precision(&self) -> Precision {
        self.model.precision()
    }

    /// How `f16` compared with `f32` when auto chose the precision.
    pub fn precision_check(&self) -> Option<&PrecisionCheck> {
        self.precision_check.as_ref()
    }

    /// Why auto chose the precision without checking it, if it did.
    pub fn precision_note(&self) -> Option<&str> {
        self.precision_note.as_deref()
    }

    /// Whether decode steps are replayed from device graphs.
    pub fn graphs_enabled(&self) -> bool {
        self.model.graphs_enabled()
    }

    /// The most sequences served at once.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// The device the model runs on, as its backend names it.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// The most likely next token after each of `tokens`, read one at a
    /// time from position 0 (teacher forcing): how a model is compared with
    /// a reference sequence without one early difference spoiling the rest.
    pub fn next_tokens_along(&mut self, tokens: &[u32]) -> Result<Vec<u32>, EngineError> {
        let vocab = LanguageModel::vocab_size(self.model.as_ref());
        let rows = logits_along(self.model.as_mut(), tokens)?;
        Ok(rows.chunks(vocab).map(argmax).collect())
    }

    /// Token ids for `text`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        Ok(self.tokenizer.encode(text)?)
    }

    /// Token ids for a prompt a chat template wrote: no special tokens
    /// added, as the server's chat completions.
    pub fn encode_rendered(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        Ok(self.tokenizer.encode_rendered(text)?)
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

    /// `complete_batch` for prompts already tokenized, some with pictures.
    pub fn complete_seen(
        &mut self,
        prompts: &[(Vec<u32>, Option<Arc<Media>>)],
        options: &GenOptions,
    ) -> Result<BatchCompletion, EngineError> {
        let load = LoadSpec {
            requests: prompts.len(),
            rate: 0.0,
            seed: 0,
        };
        let (ids, media): (Vec<_>, Vec<_>) = prompts.iter().cloned().unzip();
        self.serve_all(&ids, &media, &load, options)
    }

    /// `complete_batch` for prompts already tokenized.
    pub fn complete_batch_ids(
        &mut self,
        prompts: &[Vec<u32>],
        options: &GenOptions,
    ) -> Result<BatchCompletion, EngineError> {
        let load = LoadSpec {
            requests: prompts.len(),
            rate: 0.0,
            seed: 0,
        };
        self.serve_load_ids(prompts, &load, options)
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
        self.serve_load_ids(&encoded, load, options)
    }

    /// `serve_load` with prompts already tokenized (chat prompts, say).
    pub fn serve_load_ids(
        &mut self,
        encoded: &[Vec<u32>],
        load: &LoadSpec,
        options: &GenOptions,
    ) -> Result<BatchCompletion, EngineError> {
        self.serve_all(encoded, &[], load, options)
    }

    /// `serve_load_ids`, where prompt `i` has the media `media[i]`.
    fn serve_all(
        &mut self,
        encoded: &[Vec<u32>],
        media: &[Option<Arc<Media>>],
        load: &LoadSpec,
        options: &GenOptions,
    ) -> Result<BatchCompletion, EngineError> {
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
                        ..options.sampling.clone()
                    },
                    media: media.get(id % encoded.len()).cloned().flatten(),
                },
            })
            .collect();
        let config = self.scheduler_config();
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

    /// The scheduler's limits: the model's, with this engine's batch size,
    /// prefix cache and policy.
    fn scheduler_config(&self) -> SchedulerConfig {
        let model = SchedulerConfig::for_model(self.model.as_ref());
        SchedulerConfig {
            max_batch: self.batch,
            prefix_cache: self.limits.prefix_cache && model.prefix_cache,
            policy: self.limits.policy,
            drafts: self.limits.drafts,
            ..model
        }
    }

    /// The most tokens of a request, prompt and answer together.
    pub fn max_context(&self) -> usize {
        BatchLanguageModel::max_context(self.model.as_ref())
    }

    /// The most tokens in one step.
    pub fn step_tokens(&self) -> usize {
        self.model.max_tokens()
    }

    /// The end-of-sequence ids from the model's config.
    pub fn stop_tokens(&self) -> &[u32] {
        &self.stop
    }

    /// Whether it reads the pictures in a prompt.
    pub fn sees(&self) -> bool {
        self.sees
    }

    /// One line on how the model runs: device, precision, graphs, batch,
    /// attention.
    pub fn description(&self) -> String {
        format!(
            "{}, {}, cuda graphs {}, up to {} sequences, KV cache of {} tokens{}, attention: {}{}{}",
            self.device,
            self.precision().name(),
            if self.graphs_enabled() { "on" } else { "off" },
            self.batch,
            self.model.total_pages() * self.model.page_size(),
            match self.model.near_pages() {
                Some(n) => format!(
                    " ({} in the layers with a window of {})",
                    n.pages * self.model.page_size(),
                    n.window
                ),
                None => String::new(),
            },
            self.attention_plan().describe(),
            match (self.model.has_head(), self.limits.drafts) {
                (true, Some(_)) => ", drafts from a model of its own and from the text",
                (false, Some(_)) => ", drafts from the text",
                (_, None) => "",
            },
            if self.sees { ", reads pictures" } else { "" },
        )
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

impl server::LiveEngine for Engine {
    fn facts(&self) -> server::EngineFacts {
        server::EngineFacts {
            max_context: BatchLanguageModel::max_context(self.model.as_ref()),
            vocab_size: BatchLanguageModel::vocab_size(self.model.as_ref()),
            stop: self.stop.clone(),
            description: self.description(),
            sees: self.sees,
        }
    }

    fn serve(&mut self, io: &mut dyn LiveIo) {
        let config = self.scheduler_config();
        serve_live(self.model.as_mut(), config, io);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use attunellm_loader::WeightFile;

    #[test]
    fn every_precision_with_f16_in_it_gets_the_f16_tolerance() {
        let f32_only = TuneSpec::default().tolerance;
        assert_eq!(tune_tolerance(Precision::all(Dtype::F32)), f32_only);
        for precision in [
            Precision::all(Dtype::F16),
            Precision::int8(),
            Precision {
                weights: Dtype::F32,
                kv_cache: Dtype::F16,
            },
        ] {
            assert_eq!(
                tune_tolerance(precision),
                F16_TUNE_TOLERANCE,
                "{}",
                precision.name()
            );
        }
    }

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
    fn reads_a_precision_choice() {
        assert_eq!("auto".parse(), Ok(PrecisionChoice::Auto));
        assert_eq!(
            "f16".parse(),
            Ok(PrecisionChoice::Fixed(Precision::all(Dtype::F16)))
        );
        assert_eq!(
            "f32".parse(),
            Ok(PrecisionChoice::Fixed(Precision::default()))
        );
        assert!("bf16".parse::<PrecisionChoice>().is_err());
    }

    fn tiny_dir() -> &'static str {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../attunellm-model/tests/fixtures/tiny_llama"
        )
    }

    #[test]
    fn auto_precision_on_the_cpu_is_f32() {
        let f16 = PrecisionChoice::Fixed(Precision::all(Dtype::F16));
        assert_eq!(
            PrecisionChoice::Auto.on_cpu(),
            PrecisionChoice::Fixed(Precision::default())
        );
        assert_eq!(f16.on_cpu(), f16);
    }

    #[test]
    fn auto_precision_keeps_f16_when_it_agrees_with_f32() {
        let weights_file = format!("{}/model.safetensors", tiny_dir());
        let config = LlamaConfig::from_json(
            &std::fs::read_to_string(format!("{}/config.json", tiny_dir())).unwrap(),
        )
        .unwrap();
        let file = WeightFile::open(weights_file).unwrap();
        let weights =
            attunellm_model::LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config)
                .unwrap();
        let layout = KvLayout::for_batch(1, 64, 4);
        let probes = vec![vec![1, 5, 9, 13], vec![2, 4, 6]];
        let (model, _, check, _) = build_on(
            CpuBackend,
            &weights,
            None,
            config.clone(),
            layout,
            PrecisionChoice::Auto,
            None,
            &probes,
        )
        .unwrap();
        let check = check.unwrap();
        assert_eq!(check.positions, 4 + PROBE_TOKENS + 3 + PROBE_TOKENS);
        assert!(check.passes(), "{check:?}");
        assert_eq!(model.precision(), Precision::all(Dtype::F16));
        let (model, _, check, _) = build_on(
            CpuBackend,
            &weights,
            None,
            config.clone(),
            layout,
            PrecisionChoice::Fixed(Precision::default()),
            None,
            &probes,
        )
        .unwrap();
        assert!(check.is_none());
        assert_eq!(model.precision(), Precision::default());
        // An int8 cache goes with any choice, and is what the check reads.
        for choice in [PrecisionChoice::Auto, "f16".parse().unwrap()] {
            let int8 = Some(Dtype::I8);
            let (model, _, check, _) = build_on(
                CpuBackend,
                &weights,
                None,
                config.clone(),
                layout,
                choice,
                int8,
                &probes,
            )
            .unwrap();
            assert_eq!(model.precision().name(), "w:f16 kv:int8");
            assert_eq!(check.is_some(), choice == PrecisionChoice::Auto);
            assert!(check.is_none_or(|c| c.passes()), "{check:?}");
        }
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
