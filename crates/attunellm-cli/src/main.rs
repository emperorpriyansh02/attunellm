//! The `attunellm` command.
//!
//! ```text
//! attunellm --model-dir DIR --prompt TEXT [--prompt TEXT ...] [options]
//! attunellm bench --model-dir DIR --prompt TEXT [...] --rate R --requests N [options]
//! attunellm calibrate --model-dir DIR [options]
//! attunellm serve --model-dir DIR [--host H] [--port P] [options]
//! attunellm embed --model-dir DIR --prompt TEXT [...]
//! attunellm transcribe --model-dir DIR --audio FILE [...]
//! ```
//!
//! Generates text from a Hugging Face model folder on the CPU or a CUDA GPU,
//! for one prompt or many served together; runs a load test with requests
//! arriving over time (`bench`); or measures the device's step time against
//! the batch size (`calibrate`); or serves the OpenAI API over HTTP (`serve`):
//! text, embeddings (`embed`) or speech (`transcribe`), by the model.

use std::process::ExitCode;

use attunellm_cli::{
    AttentionChoice, BatchCompletion, Device, Engine, EngineError, GenOptions, Limits, LoadSpec,
    PrecisionChoice,
};
use std::path::Path;
use std::sync::Arc;

use attunellm_cli::server::tools::Effort;
use attunellm_cli::sight::{Medium, Sight};
use attunellm_core::{
    Drafts, Dtype, KernelCheck, Media, Percentiles, Policy, SamplingParams, TextTokenizer,
};
use attunellm_model::{Fit, Task, WhisperLayout};

const USAGE: &str = "\
usage: attunellm --model-dir DIR --prompt TEXT [--prompt TEXT ...] [options]
       attunellm bench --model-dir DIR --prompt TEXT [...] [options]
       attunellm calibrate --model-dir DIR [options]
       attunellm tune --model-dir DIR [options]
       attunellm serve --model-dir DIR [--host H] [--port P] [options]
       attunellm profile --model-dir DIR --device cuda [--max-batch B] [--context C] [--steps N]
                         [--prefill]   times reading prompts of C tokens in, not decoding;
                         with --after N, N tokens into them; --text FILE: of that file's text;
                         --capture DIR: writes the largest kernels' inputs for tools/kernel_lab
                         [--feed N]    each sequence feeds N tokens a step, as with drafts
                         [--short N]   chunks up to N tokens take the decode attention kernel
       attunellm embed --model-dir DIR --prompt TEXT [--prompt TEXT ...] [--requests N] [--json]
       attunellm transcribe --model-dir DIR --audio FILE [--audio FILE ...] [--language L]
                            [--task transcribe|translate] [--requests N] [--json]

An embedding model (BERT, XLM-RoBERTa such as bge-m3, NomicBERT, or any folder
with sentence-transformers' modules.json such as Qwen3-Embedding) is served
on /v1/embeddings by `serve`; `embed` prints its vectors' cosine similarities,
and with --requests N times N inputs (the prompts, cycled).

A speech model (Whisper: any size, .en, large-v3, turbo, distil-whisper) is
served on /v1/audio/transcriptions and /v1/audio/translations by `serve`;
`transcribe` prints each file's text (WAV, FLAC, MP3 or Ogg; longer than 30 s
is cut into 30 s windows), and with --requests N times N files (cycled).

options:
  --device cpu|cuda      where the model runs (default cpu)
  --max-new-tokens N     new tokens per request (default 32)
  --users N              serve N requests at once, cycling through the prompts
                         (default: one per prompt)
  --max-batch N|auto     most sequences in one step (default: the requests;
                         256 for serve and bench, 64 for calibrate). auto: the largest batch
                         whose step stays within --target-ms, from calibration
  --target-ms T          the step time auto aims for (default 10)
  --max-tokens N         most tokens in one step, prompt chunks included (default 2048)
  --max-context N|auto   most tokens per sequence, prompt and answer (default 2048). auto: the
                         most the model reads, or that fits on the GPU for --max-batch
                         sequences at once (serve: 1 unless given); it stores the KV cache as
                         int8 and takes shorter steps where that makes the room, unless
                         --kv-cache, --precision or --max-tokens say how
  --page-size N          tokens per KV cache page (default 16)
  --kv-pages N           KV cache pages (default: max-batch full sequences)
  --kv-ram-gb N          keep KV pages the GPU has no room for in N GB of the computer's
                         memory, and bring them back when a prompt starts with them
                         (default 0: they are dropped)
  --no-prefix-cache      compute every prompt in full, keeping no pages for reuse
  --draft-tokens N       speculative decoding: when the last words stood in the text before,
                         or in an earlier answer, check up to N of those that followed
                         them there in one step, as many as are likely to be worth it
                         (default 0: off). Answers stay as they are; not for models with
                         recurrent layers
  --draft-model DIR      what drafts new text for the model where none is repeated: an
                         EAGLE-3 head trained for it, or a Gemma 4's assistant; turns
                         speculative decoding on by itself
  --draft-match N        how many last tokens must have stood in the text (default 2)
  --draft-own-text       draft from each request's own text alone, not from earlier answers
  --policy lpm|fcfs      waiting requests join longest cached prefix first (lpm,
                         the default) or first come, first served
  --shared-prefix TEXT   put TEXT before every prompt (a system prompt)
  --attention NAME       auto (check and time every kernel at startup, the
                         default), or one of reference, grouped, split-kv, tiled
  --precision P          auto (f16 on a GPU if it agrees with f32 on probe texts,
                         the default), f32 or f16: how weights and KV cache are stored
  --kv-cache T           the KV cache alone: f32, f16, int8 (half of f16's memory,
                         so twice the tokens) or int4 (int8 keys and 4-bit values:
                         2.5 times f16's tokens; default: as --precision has it)
  --no-pictures          leave out what reads pictures, and the memory it takes, for a
                         model that could see
  --image FILE           generate: a picture before each prompt (repeatable), which then is a
                         user's message in the model's chat template
  --sound FILE           generate: the same with a clip of sound (WAV, FLAC, MP3, Ogg Vorbis)
  --fetch-media       serve: fetch files that a chat links to (http and https); without
                         it they come as data: links only, and no client can have the server
                         call other machines
  --no-cuda-graphs       launch every kernel of a decode step separately
  --temperature T        0 is greedy (default 0)
  --top-k N              keep the N most likely tokens (default: all)
  --top-p P              keep the most likely tokens up to probability P (default 1)
  --repetition-penalty R above 1 discourages repeats (default 1)
  --seed N               random seed of request 0; request i uses seed + i
  --ignore-eos           always generate --max-new-tokens tokens
  --json                 print one JSON line per request, then a summary
  --requests N           bench: requests in the run (default 64)
  --rate R               bench: requests per second, Poisson (default 0: all at once)
  --context N            calibrate and tune: tokens already in each sequence (default 128)
  --steps N              calibrate: steps timed per batch size (default 16)
  --host H               serve: the address to listen on (default 127.0.0.1)
  --port P               serve: the port (default 8000)
  --served-model-name M  serve: the name clients use as `model` (default: the folder's name)
  --separate-reasoning   serve: a chat model's thinking in `reasoning_content`, apart from
                         its answer (a request's `separate_reasoning` wins)
  --thinking LEVEL       serve: how much a model may think where a request does not say:
                         off, low (1,024 tokens), medium (4,096), high (no limit, the
                         default) or a number of tokens; at the limit it must answer
  --audio FILE           transcribe: an audio file (repeatable)
  --language L           speech: the language spoken, as a code such as en or hi (default en)
  --task T               speech: transcribe (the default) or translate (into English)
  --max-media N          speech: audio windows the encoder reads in one step (default 4)
  --print-prompt         transcribe: print each window's prompt ids and stop";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Generate,
    Bench,
    Calibrate,
    Tune,
    Serve,
    Profile,
    Embed,
    Transcribe,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BatchChoice {
    Fixed(usize),
    Auto,
}

#[derive(Clone, Debug)]
struct Args {
    command: Command,
    dir: Option<String>,
    prompts: Vec<String>,
    device: Device,
    max_new: usize,
    users: Option<usize>,
    max_batch: Option<BatchChoice>,
    target_ms: f64,
    max_tokens: usize,
    max_context: usize,
    /// `--max-context auto`, and what it may change.
    fit: Option<Fit>,
    page_size: usize,
    kv_pages: Option<usize>,
    prefix_cache: bool,
    drafts: Option<Drafts>,
    /// The folder of an EAGLE-3 head or an assistant.
    draft_model: Option<String>,
    policy: Policy,
    shared_prefix: String,
    attention: AttentionChoice,
    precision: PrecisionChoice,
    kv_cache: Option<Dtype>,
    kv_ram_gb: f64,
    graphs: bool,
    pictures: bool,
    fetch_media: bool,
    sampling: SamplingParams,
    ignore_eos: bool,
    json: bool,
    requests: usize,
    /// Whether `--requests` was on the command line.
    requests_given: bool,
    rate: f64,
    context: usize,
    steps: usize,
    prefill: bool,
    /// profile --prefill: `profile::Reading`.
    after: usize,
    text: Option<String>,
    capture: Option<String>,
    /// profile: tokens each sequence feeds, and `Llama::set_short_chunk`.
    feed: usize,
    short: Option<usize>,
    host: String,
    port: u16,
    served_name: Option<String>,
    separate_reasoning: bool,
    thinking: Effort,
    audio: Vec<String>,
    images: Vec<String>,
    sounds: Vec<String>,
    language: Option<String>,
    task: Task,
    max_media: usize,
    print_prompt: bool,
}

/// Sequences in one step for serve and bench when `--max-batch` is not given:
/// enough that the step, not the cap, limits throughput.
const DEFAULT_BATCH: usize = 256;

fn number(flag: &str, value: Option<String>) -> Result<usize, String> {
    value
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("{flag} needs a positive number"))
}

fn whole(flag: &str, value: Option<String>) -> Result<usize, String> {
    value
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("{flag} needs a whole number"))
}

fn real(flag: &str, value: Option<String>) -> Result<f64, String> {
    value
        .and_then(|v| v.parse().ok())
        .filter(|v: &f64| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| format!("{flag} needs a number of at least 0"))
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args {
        command: Command::Generate,
        dir: None,
        prompts: Vec::new(),
        device: Device::Cpu,
        max_new: 32,
        users: None,
        max_batch: None,
        target_ms: 10.0,
        max_tokens: 2048,
        max_context: 2048,
        fit: None,
        page_size: 16,
        kv_pages: None,
        prefix_cache: true,
        drafts: None,
        draft_model: None,
        policy: Policy::LongestPrefix,
        shared_prefix: String::new(),
        attention: AttentionChoice::Auto,
        precision: PrecisionChoice::Auto,
        kv_cache: None,
        kv_ram_gb: 0.0,
        graphs: true,
        pictures: true,
        fetch_media: false,
        sampling: SamplingParams::default(),
        ignore_eos: false,
        json: false,
        requests: 64,
        requests_given: false,
        rate: 0.0,
        context: 128,
        steps: 16,
        prefill: false,
        after: 0,
        text: None,
        capture: None,
        feed: 1,
        short: None,
        host: "127.0.0.1".to_string(),
        port: 8000,
        served_name: None,
        separate_reasoning: false,
        thinking: Effort::Free,
        audio: Vec::new(),
        images: Vec::new(),
        sounds: Vec::new(),
        language: None,
        task: Task::Transcribe,
        max_media: 4,
        print_prompt: false,
    };
    let (mut draft_tokens, mut draft_match) = (None, Drafts::default().min_match);
    let mut draft_shared = Drafts::default().shared;
    let (mut auto_context, mut step_given) = (false, false);
    let mut first = true;
    while let Some(arg) = args.next() {
        let s = &mut a.sampling;
        match arg.as_str() {
            "calibrate" if first => a.command = Command::Calibrate,
            "bench" if first => a.command = Command::Bench,
            "tune" if first => a.command = Command::Tune,
            "serve" if first => a.command = Command::Serve,
            "profile" if first => a.command = Command::Profile,
            "embed" if first => a.command = Command::Embed,
            "transcribe" if first => a.command = Command::Transcribe,
            "--audio" => a.audio.push(args.next().ok_or("--audio needs a file")?),
            "--language" => a.language = Some(args.next().ok_or("--language needs a code")?),
            "--task" => {
                a.task = match args.next().as_deref() {
                    Some("transcribe") => Task::Transcribe,
                    Some("translate") => Task::Translate,
                    _ => return Err("--task needs transcribe or translate".to_string()),
                }
            }
            "--max-media" => a.max_media = number(&arg, args.next())?,
            "--print-prompt" => a.print_prompt = true,
            "--host" => a.host = args.next().ok_or("--host needs an address")?,
            "--port" => {
                a.port = args
                    .next()
                    .and_then(|p| p.parse().ok())
                    .ok_or("--port needs a port number")?;
            }
            "--served-model-name" => {
                a.served_name = Some(args.next().ok_or("--served-model-name needs a name")?);
            }
            "--separate-reasoning" => a.separate_reasoning = true,
            "--thinking" => {
                let level = args.next().and_then(|v| Effort::from_name(&v));
                a.thinking =
                    level.ok_or("--thinking needs off, low, medium, high or a number of tokens")?;
            }
            "--model-dir" => a.dir = Some(args.next().ok_or("--model-dir needs a folder")?),
            "--prompt" => a.prompts.push(args.next().ok_or("--prompt needs text")?),
            "--device" => {
                let name = args.next().ok_or("--device needs cpu or cuda")?;
                a.device = name.parse().map_err(|e: EngineError| e.to_string())?;
            }
            "--max-new-tokens" => a.max_new = number(&arg, args.next())?,
            "--users" => a.users = Some(number(&arg, args.next())?),
            "--max-batch" => {
                let value = args.next();
                a.max_batch = Some(if value.as_deref() == Some("auto") {
                    BatchChoice::Auto
                } else {
                    BatchChoice::Fixed(number(&arg, value)?)
                });
            }
            "--target-ms" => a.target_ms = real(&arg, args.next())?,
            "--max-tokens" => {
                a.max_tokens = number(&arg, args.next())?;
                step_given = true;
            }
            "--max-context" => match args.next() {
                Some(v) if v == "auto" => auto_context = true,
                value => {
                    a.max_context = number(&arg, value)?;
                    auto_context = false;
                }
            },
            "--page-size" => a.page_size = number(&arg, args.next())?,
            "--kv-pages" => a.kv_pages = Some(number(&arg, args.next())?),
            "--no-prefix-cache" => a.prefix_cache = false,
            "--draft-tokens" => draft_tokens = Some(whole(&arg, args.next())?),
            "--draft-match" => draft_match = number(&arg, args.next())?,
            "--draft-own-text" => draft_shared = 0,
            "--draft-model" => {
                a.draft_model = Some(args.next().ok_or("--draft-model needs a folder")?);
            }
            "--policy" => {
                a.policy = match args.next().as_deref() {
                    Some("lpm") => Policy::LongestPrefix,
                    Some("fcfs") => Policy::Fcfs,
                    _ => return Err("--policy needs lpm or fcfs".to_string()),
                }
            }
            "--attention" => {
                a.attention = args
                    .next()
                    .ok_or("--attention needs a kernel name")?
                    .parse()?;
            }
            "--precision" => {
                a.precision = args
                    .next()
                    .ok_or("--precision needs auto, f32 or f16")?
                    .parse()?;
            }
            "--kv-cache" => {
                let name = args
                    .next()
                    .ok_or("--kv-cache needs f32, f16, int8 or int4")?;
                a.kv_cache = Some(Dtype::from_name(&name).ok_or_else(|| {
                    format!("unknown KV cache `{name}`: use f32, f16, int8 or int4")
                })?);
            }
            "--kv-ram-gb" => a.kv_ram_gb = real(&arg, args.next())?,
            "--no-cuda-graphs" => a.graphs = false,
            "--no-pictures" => a.pictures = false,
            "--image" => a.images.push(args.next().ok_or("--image needs a file")?),
            "--sound" => a.sounds.push(args.next().ok_or("--sound needs a file")?),
            "--fetch-media" => a.fetch_media = true,
            "--prefill" => a.prefill = true,
            "--after" => a.after = number(&arg, args.next())?,
            "--text" => a.text = Some(args.next().ok_or("--text needs a file")?),
            "--capture" => a.capture = Some(args.next().ok_or("--capture needs a folder")?),
            "--feed" => a.feed = number(&arg, args.next())?,
            "--short" => a.short = Some(number(&arg, args.next())?),
            "--shared-prefix" => {
                a.shared_prefix = args.next().ok_or("--shared-prefix needs text")?;
            }
            "--temperature" => s.temperature = real(&arg, args.next())? as f32,
            "--top-k" => s.top_k = number(&arg, args.next())?,
            "--top-p" => s.top_p = real(&arg, args.next())? as f32,
            "--repetition-penalty" => s.repetition_penalty = real(&arg, args.next())? as f32,
            "--seed" => s.seed = real(&arg, args.next())? as u64,
            "--requests" => {
                a.requests = number(&arg, args.next())?;
                a.requests_given = true;
            }
            "--rate" => a.rate = real(&arg, args.next())?,
            "--context" => a.context = number(&arg, args.next())?,
            "--steps" => a.steps = number(&arg, args.next())?,
            "--ignore-eos" => a.ignore_eos = true,
            "--json" => a.json = true,
            _ => return Err(format!("unknown argument `{arg}`")),
        }
        first = false;
    }
    let by_itself = a.draft_model.as_ref().map_or(0, |_| Drafts::default().max);
    let draft_tokens = draft_tokens.unwrap_or(by_itself);
    a.drafts = (draft_tokens > 0).then_some(Drafts {
        min_match: draft_match,
        max: draft_tokens,
        shared: draft_shared,
        ..Drafts::default()
    });
    if auto_context {
        if a.device == Device::Cpu {
            return Err("--max-context auto goes by the GPU's memory: use --device cuda".into());
        }
        if a.kv_pages.is_some() || a.max_batch == Some(BatchChoice::Auto) {
            return Err("--max-context auto needs --max-batch N, and no --kv-pages".into());
        }
        a.fit = Some(Fit {
            cache: a.kv_cache.is_none() && a.precision == PrecisionChoice::Auto,
            steps: !step_given,
            most: None,
        });
    } else if a.device == Device::Cuda
        && a.command == Command::Serve
        && a.kv_pages.is_none()
        && a.max_batch != Some(BatchChoice::Auto)
    {
        a.fit = Some(Fit {
            cache: a.kv_cache.is_none() && a.precision == PrecisionChoice::Auto,
            steps: !step_given,
            most: Some(a.max_context),
        });
    }
    let Some(dir) = &a.dir else {
        return Err("--model-dir is required".to_string());
    };
    // A .gguf file (or a folder of one) becomes a model folder.
    let folder =
        attunellm_cli::gguf_folder(std::path::Path::new(dir)).map_err(|e| e.to_string())?;
    a.dir = Some(folder.display().to_string());
    let needs_prompts = matches!(
        a.command,
        Command::Generate | Command::Bench | Command::Embed
    );
    // serve and profile need none: prompts come over HTTP, or are made up.
    if needs_prompts && a.prompts.is_empty() {
        return Err("give at least one --prompt".to_string());
    }
    if a.command == Command::Transcribe && a.audio.is_empty() {
        return Err("give at least one --audio file".to_string());
    }
    Ok(a)
}

/// `users` requests, cycling through the prompts.
fn requests(prompts: &[String], users: usize) -> Vec<String> {
    prompts.iter().cycle().take(users).cloned().collect()
}

/// The prompts with the shared prefix in front.
fn prompts(a: &Args) -> Vec<String> {
    a.prompts
        .iter()
        .map(|p| format!("{}{p}", a.shared_prefix))
        .collect()
}

/// Batch sizes 1, 2, 4, … up to and including `max`.
fn batch_sizes(max: usize) -> Vec<usize> {
    let mut sizes: Vec<usize> = std::iter::successors(Some(1), |&b| Some(b * 2))
        .take_while(|&b| b < max)
        .collect();
    sizes.push(max);
    sizes
}

/// Opens the engine with `batch` as the batch size, or, for auto, with 64
/// and then the batch the step-time line allows within `--target-ms`.
fn open(a: &Args, batch: usize) -> Result<Engine, EngineError> {
    let longest = a.fit.is_some_and(|f| f.most.is_none());
    let max_batch = match a.max_batch {
        Some(BatchChoice::Fixed(n)) => n,
        Some(BatchChoice::Auto) => 64,
        // One chat as long as can be, unless more are asked for.
        None if longest && a.command == Command::Serve => 1,
        None => batch,
    };
    let limits = Limits {
        max_context: a.max_context,
        max_batch,
        max_tokens: a.max_tokens,
        page_size: a.page_size,
        kv_pages: a.kv_pages,
        prefix_cache: a.prefix_cache,
        drafts: a.drafts,
        policy: a.policy,
        attention: a.attention,
        precision: a.precision,
        kv_cache: a.kv_cache,
        kv_host_bytes: (a.kv_ram_gb * 1e9) as usize,
        graphs: a.graphs,
        pictures: a.pictures,
        fit: a.fit,
    };
    let mut engine = Engine::open_with_head(
        a.dir.as_deref().unwrap_or_default(),
        a.draft_model.as_deref().map(Path::new),
        limits,
        a.device,
    )?;
    let codes = a.kv_cache.is_none() && engine.precision().kv_cache.has_codes();
    if a.fit.is_some() && !longest && (codes || engine.step_tokens() < a.max_tokens) {
        eprintln!(
            "context: {} tokens fit with the KV cache as {} and steps of up to {} tokens",
            engine.max_context(),
            engine.precision().kv_cache.name(),
            engine.step_tokens()
        );
    }
    if longest {
        eprintln!(
            "context: up to {} tokens for each of {} at once, KV cache as {}, steps of up to {} tokens",
            engine.max_context(),
            engine.batch(),
            engine.precision().kv_cache.name(),
            engine.step_tokens()
        );
    }
    if !longest && engine.max_context() < a.max_context && a.command == Command::Serve {
        eprintln!(
            "context: {} of the {} tokens asked for: the model reads no more, or no more fits",
            engine.max_context(),
            a.max_context
        );
    }
    // Slower than it should be, then: worth knowing.
    for r in engine.tune_report().iter().flat_map(|r| &r.results) {
        for (steps, check) in [("decoding", &r.decode), ("prompts", &r.prefill)] {
            if !check.passed() {
                let why = match (&check.error, check.diff) {
                    (Some(e), _) => e.clone(),
                    (None, d) => format!("off by {:.1e}", d.unwrap_or(f32::NAN)),
                };
                eprintln!("attention: {} not used for {steps}: {why}", r.kernel.name());
            }
        }
    }
    if a.max_batch == Some(BatchChoice::Auto) {
        let context = (a.max_context / 2).min(128);
        let c = engine.auto_batch(a.target_ms / 1e3, context)?;
        if let Some(m) = c.model() {
            eprintln!(
                "auto: T(B) = {:.3} ms + {:.4} ms × B, so {} sequences keep a step within {} ms",
                m.t0 * 1e3,
                m.a * 1e3,
                engine.batch(),
                a.target_ms
            );
        }
    }
    Ok(engine)
}

fn options(a: &Args) -> GenOptions {
    GenOptions {
        max_new: a.max_new,
        ignore_eos: a.ignore_eos,
        sampling: a.sampling.clone(),
    }
}

/// Each of `texts` after the files of `--image` and `--sound`, as a user's message in the
/// model's chat template.
#[allow(clippy::type_complexity)]
fn seen(
    a: &Args,
    engine: &Engine,
    texts: &[String],
) -> Result<Vec<(Vec<u32>, Option<Arc<Media>>)>, EngineError> {
    use attunellm_cli::server::chat::{ChatTemplate, Message};
    let fail = |e: String| EngineError::Server(e);
    let dir = Path::new(a.dir.as_deref().unwrap_or_default());
    let sight = match engine.sees() {
        true => Sight::open(dir, |t| engine.encode(t).ok()).map_err(fail)?,
        false => None,
    };
    let sight =
        sight.ok_or_else(|| fail("this model reads no pictures and no sound".to_string()))?;
    let chat = ChatTemplate::from_dir(dir).map_err(fail)?;
    let images = a.images.iter().map(|path| (Medium::Picture, path));
    let sounds = a.sounds.iter().map(|path| (Medium::Sound, path));
    let files: Vec<_> = images.chain(sounds).collect();
    let mut pictures = Vec::with_capacity(files.len());
    for &(medium, path) in &files {
        let file = std::fs::read(path).map_err(|source| EngineError::Read {
            path: path.clone(),
            source,
        })?;
        let shown = sight
            .read(medium, &file)
            .map_err(|e| fail(format!("{path}: {e}")))?;
        pictures.push(Arc::new(shown));
    }
    let marks = files.iter().enumerate();
    let marks = marks.map(|(k, (medium, _))| attunellm_cli::sight::mark(*medium, k));
    let marks: String = marks.collect();
    let prompt = |text: &String| {
        let said = Message::text("user", format!("{marks}{text}"));
        let text = chat.render(&[said]).map_err(fail)?;
        let encode = |text: &str| engine.encode_rendered(text);
        let (ids, media) = sight.prompt(&text, &pictures, encode).map_err(fail)?;
        Ok((ids, media.map(Arc::new)))
    };
    texts.iter().map(prompt).collect()
}

fn generate(a: &Args) -> Result<(), EngineError> {
    let requests = requests(&prompts(a), a.users.unwrap_or(a.prompts.len()));
    let mut engine = open(a, requests.len())?;
    if !a.images.is_empty() || !a.sounds.is_empty() {
        let prompts = seen(a, &engine, &requests)?;
        let done = engine.complete_seen(&prompts, &options(a))?;
        report(a, &engine, &requests, &done);
        return Ok(());
    }
    let done = engine.complete_batch(&requests, &options(a))?;
    report(a, &engine, &requests, &done);
    Ok(())
}

fn bench(a: &Args) -> Result<(), EngineError> {
    let mut engine = open(a, DEFAULT_BATCH)?;
    let load = LoadSpec {
        requests: a.requests,
        rate: a.rate,
        seed: a.sampling.seed,
    };
    let prompts = prompts(a);
    let done = engine.serve_load(&prompts, &load, &options(a))?;
    let requests = requests(&prompts, a.requests);
    report(a, &engine, &requests, &done);
    Ok(())
}

fn ms(p: &Percentiles) -> serde_json::Value {
    serde_json::json!({"mean": p.mean * 1e3, "p50": p.p50 * 1e3, "p90": p.p90 * 1e3, "p99": p.p99 * 1e3})
}

fn report(a: &Args, engine: &Engine, requests: &[String], done: &BatchCompletion) {
    let r = &done.report;
    if a.json {
        for ((prompt, c), s) in requests.iter().zip(&done.completions).zip(&done.stats) {
            let line = serde_json::json!({
                "prompt": prompt, "ids": c.ids, "text": c.text,
                "arrival": s.arrival, "ttft": s.ttft(), "tpot": s.tpot(), "latency": s.latency(),
                "preemptions": s.preemptions, "cached_tokens": s.cached_tokens,
            });
            println!("{line}");
        }
        let summary = serde_json::json!({
            "device": engine.device(),
            "requests": r.requests,
            "rate": a.rate,
            "max_batch": engine.batch(),
            "tokens": r.tokens,
            "seconds": r.seconds,
            "tokens_per_second": r.tokens_per_second,
            "ttft_ms": ms(&r.ttft),
            "tpot_ms": ms(&r.tpot),
            "latency_ms": ms(&r.latency),
            "preemptions": r.preemptions,
            "prompt_tokens": r.prompt_tokens,
            "cached_tokens": r.cached_tokens,
            "cache_hit_rate": r.cache_hit_rate(),
            "prefix_cache": a.prefix_cache,
            "policy": format!("{:?}", a.policy),
            "attention": {
                "decode": engine.attention_plan().decode.name(),
                "decode_one": engine.attention_plan().decode_one.name(),
                "prefill": engine.attention_plan().prefill.name(),
            },
            "precision": engine.precision().name(),
            "precision_check": engine.precision_check().map(|c| serde_json::json!({
                "positions": c.positions,
                "agreement": c.agreement(),
                "worst_relative": c.worst_relative,
            })),
            "cuda_graphs": engine.graphs_enabled(),
        });
        println!("{summary}");
    } else if a.command == Command::Generate {
        for (prompt, c) in requests.iter().zip(&done.completions) {
            println!("{prompt}{}", c.text);
        }
    }
    eprintln!(
        "{} tokens for {} requests in {:.2} s ({:.1} tokens/s) on {}, at most {} at a time",
        r.tokens,
        r.requests,
        r.seconds,
        r.tokens_per_second,
        engine.device(),
        engine.batch(),
    );
    eprintln!(
        "TTFT p50 {:.1} ms, p99 {:.1} ms; TPOT p50 {:.2} ms, p99 {:.2} ms; {} preemptions",
        r.ttft.p50 * 1e3,
        r.ttft.p99 * 1e3,
        r.tpot.p50 * 1e3,
        r.tpot.p99 * 1e3,
        r.preemptions
    );
    eprintln!("attention: {}", engine.attention_plan().describe());
    eprintln!("{}", storage(engine));
    eprintln!(
        "prefix cache: {} of {} prompt tokens reused ({:.1}%)",
        r.cached_tokens,
        r.prompt_tokens,
        r.cache_hit_rate() * 100.0
    );
}

/// How the model is stored and run: the precision, how it was chosen, and
/// whether decode steps replay graphs.
fn storage(engine: &Engine) -> String {
    let checked = match engine.precision_check() {
        Some(c) => format!(
            " (f16 vs f32 on {} probe positions: {:.1}% same token, worst logit off by {:.2}%)",
            c.positions,
            c.agreement() * 100.0,
            c.worst_relative * 100.0
        ),
        None => engine
            .precision_note()
            .map(|n| format!(" ({n})"))
            .unwrap_or_default(),
    };
    format!(
        "precision: {}{checked}; cuda graphs: {}",
        engine.precision().name(),
        if engine.graphs_enabled() { "on" } else { "off" }
    )
}

fn calibrate(a: &Args) -> Result<(), EngineError> {
    let max_batch = match a.max_batch {
        Some(BatchChoice::Fixed(n)) => n,
        _ => 64,
    };
    let limits = Limits {
        max_context: a.context + a.steps,
        max_batch,
        max_tokens: a.max_tokens,
        page_size: a.page_size,
        kv_pages: None,
        attention: a.attention,
        precision: a.precision,
        kv_cache: a.kv_cache,
        graphs: a.graphs,
        pictures: a.pictures,
        ..Limits::default()
    };
    let mut engine = Engine::open_with_head(
        a.dir.as_deref().unwrap_or_default(),
        a.draft_model.as_deref().map(Path::new),
        limits,
        a.device,
    )?;
    let c = engine.calibrate(&batch_sizes(max_batch), a.context, a.steps)?;
    println!("on {}, {} tokens of context:", engine.device(), a.context);
    println!("{}", storage(&engine));
    println!("{:>6} {:>12} {:>14}", "batch", "ms/step", "tokens/s");
    for &(b, t) in &c.points {
        println!("{b:>6} {:>12.3} {:>14.1}", t * 1e3, b as f64 / t);
    }
    match (c.fit, c.model()) {
        (Some(fit), Some(m)) => {
            println!(
                "T(B) = {:.3} ms + {:.4} ms × B   (r² = {:.4})",
                m.t0 * 1e3,
                m.a * 1e3,
                fit.r2
            );
            println!(
                "ceiling 1/a = {:.0} tokens/s; balanced batch T0/a = {:.1}; within {} ms a step: {}",
                m.max_throughput(),
                m.balanced_batch(),
                a.target_ms,
                m.batch_for_step_time(a.target_ms / 1e3)
            );
        }
        _ => println!("too few batch sizes to fit a line"),
    }
    Ok(())
}

/// Checks and times every attention kernel on this device and prints the table.
fn tune(a: &Args) -> Result<(), EngineError> {
    let max_batch = match a.max_batch {
        Some(BatchChoice::Fixed(n)) => n,
        _ => 32,
    };
    let limits = Limits {
        max_context: a.max_context.max(2 * a.context),
        max_batch,
        max_tokens: a.max_tokens,
        page_size: a.page_size,
        attention: AttentionChoice::Fixed(attunellm_core::AttentionKernel::Reference),
        precision: a.precision,
        kv_cache: a.kv_cache,
        graphs: a.graphs,
        pictures: a.pictures,
        ..Limits::default()
    };
    let mut engine = Engine::open_with_head(
        a.dir.as_deref().unwrap_or_default(),
        a.draft_model.as_deref().map(Path::new),
        limits,
        a.device,
    )?;
    let spec = attunellm_core::TuneSpec {
        context: a.context,
        steps: a.steps,
        ..engine.tune_spec()
    };
    let r = engine.tune(&spec)?.clone();
    println!("{}", storage(&engine));
    println!(
        "on {}: decode {} sequences at {} tokens of context, prefill {} tokens",
        engine.device(),
        r.decode_batch,
        r.context,
        r.prefill_tokens
    );
    println!(
        "{:>14} {:>12} {:>12} {:>12} {:>12} {:>12}  status",
        "kernel", "decode diff", "prompt diff", "decode ms", "decode 1 ms", "prefill ms"
    );
    let ms = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.3}"));
    let diff = |c: &KernelCheck| c.diff.map_or("-".to_string(), |d| format!("{d:.2e}"));
    for k in &r.results {
        println!(
            "{:>14} {:>12} {:>12} {:>12} {:>12} {:>12}  {}",
            k.kernel.name(),
            diff(&k.decode),
            diff(&k.prefill),
            ms(k.decode_ms),
            ms(k.decode_one_ms),
            ms(k.prefill_ms),
            match (&k.decode.error, &k.prefill.error) {
                (None, None) => "ok".to_string(),
                (Some(e), None) => format!("not for decoding: {e}"),
                (None, Some(e)) => format!("not for prompts: {e}"),
                (Some(e), Some(_)) => e.clone(),
            }
        );
    }
    println!("chosen: {}", r.plan.describe());
    Ok(())
}

/// Times every op of a decode step on the GPU and prints where the time goes.
#[cfg(feature = "cuda")]
fn profile(a: &Args) -> Result<(), EngineError> {
    let batch = match a.max_batch {
        Some(BatchChoice::Fixed(n)) => n,
        _ => 1,
    };
    let limits = Limits {
        max_context: a.max_context,
        max_tokens: a.max_tokens,
        page_size: a.page_size,
        precision: a.precision,
        kv_cache: a.kv_cache,
        ..Limits::default()
    };
    let dir = std::path::Path::new(a.dir.as_deref().unwrap_or_default());
    let r = attunellm_cli::profile::profile_decode(
        dir,
        limits,
        batch,
        a.context,
        a.steps,
        a.prefill.then(|| attunellm_cli::profile::Reading {
            after: a.after,
            text: a.text.as_deref().map(std::path::Path::new),
            capture: a.capture.as_deref().map(std::path::Path::new),
        }),
        (a.feed, a.short),
    )?;
    let what = if r.prompts {
        "prompt(s) read in at once, each of"
    } else {
        "sequence(s) decoding at a context of"
    };
    println!(
        "on {}, {}: {} {what} {} tokens, {} steps",
        r.device,
        r.precision.name(),
        r.batch,
        r.context,
        r.steps
    );
    println!("attention: {}", r.plan.describe());
    println!(
        "wall per step: {:.3} ms with CUDA graphs, {:.3} ms without, {:.3} ms while timing each op",
        r.step_ms_graphs, r.step_ms_plain, r.step_ms_timed
    );
    println!(
        "device busy per step: {:.3} ms ({:.0}% of the graph step); idle {:.3} ms",
        r.busy_ms,
        100.0 * r.busy_ms / r.step_ms_graphs,
        r.step_ms_graphs - r.busy_ms
    );
    println!(
        "{:>18} {:>22} {:>7} {:>10} {:>7} {:>9}",
        "op", "shape", "calls", "us/step", "share", "GB/s"
    );
    for o in &r.ops {
        println!(
            "{:>18} {:>22} {:>7.1} {:>10.1} {:>6.1}% {:>9.1}",
            o.op,
            format!("{:?}", o.shape),
            o.calls,
            o.ms * 1e3,
            100.0 * o.ms / r.busy_ms,
            o.gb_per_s
        );
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn profile(_: &Args) -> Result<(), EngineError> {
    Err(EngineError::NoCuda)
}

/// Serves the OpenAI API until Ctrl-C: the engine on its own thread, HTTP on
/// tokio.
/// Opens the embedding model of `a` with its batch and step limits.
fn open_embedder(a: &Args) -> Result<attunellm_cli::embed::Embedder, EngineError> {
    let batch = match a.max_batch {
        Some(BatchChoice::Fixed(n)) => n,
        _ => DEFAULT_BATCH,
    };
    let dir = a.dir.as_deref().unwrap_or_default();
    attunellm_cli::embed::Embedder::open(dir, a.device, a.precision, batch, a.max_tokens)
}

/// Embeds the prompts and prints their cosine similarities; with
/// `--requests N`, times N inputs.
fn embed(a: &Args) -> Result<(), EngineError> {
    let mut embedder = open_embedder(a)?;
    eprintln!("embedder: {}", embedder.description);
    let texts = prompts(a);
    let vectors = embedder.embed_texts(&texts)?;
    if a.json {
        for (t, v) in texts.iter().zip(&vectors) {
            println!("{}", serde_json::json!({"input": t, "embedding": v}));
        }
    } else {
        for (i, (t, v)) in texts.iter().zip(&vectors).enumerate() {
            let head: Vec<String> = v.iter().take(4).map(|x| format!("{x:.4}")).collect();
            println!("[{i}] {} values [{}, ...]  {t:?}", v.len(), head.join(", "));
        }
        for i in 0..vectors.len() {
            let row: Vec<String> = (0..vectors.len())
                .map(|j| format!("{:.4}", attunellm_core::cosine(&vectors[i], &vectors[j])))
                .collect();
            println!("cosine [{i}]: {}", row.join("  "));
        }
    }
    if a.requests_given {
        let ids: Vec<Vec<u32>> = texts
            .iter()
            .map(|t| embedder.encode(t))
            .collect::<Result<_, _>>()?;
        let inputs: Vec<Vec<u32>> = ids.iter().cycle().take(a.requests).cloned().collect();
        let tokens: usize = inputs.iter().map(Vec::len).sum();
        embedder.embed_ids(&inputs[..inputs.len().min(8)])?; // warm up
        let start = std::time::Instant::now();
        embedder.embed_ids(&inputs)?;
        let s = start.elapsed().as_secs_f64();
        println!(
            "{} inputs, {tokens} tokens in {s:.3} s: {:.1} inputs/s, {:.0} tokens/s",
            inputs.len(),
            inputs.len() as f64 / s,
            tokens as f64 / s
        );
    }
    Ok(())
}

/// Serves `/v1/embeddings` for an embedding model until Ctrl-C.
fn serve_embeddings(a: &Args) -> Result<(), EngineError> {
    use attunellm_cli::server::{self, embeddings::EmbedThread};
    let dir = std::path::PathBuf::from(a.dir.as_deref().unwrap_or_default());
    let fail = |e: String| EngineError::Server(e);
    let args = a.clone();
    let thread = EmbedThread::start(move || open_embedder(&args).map_err(|e| e.to_string()))
        .map_err(fail)?;
    let tokenizer = attunellm_tokenizer::HfTokenizer::from_file(
        attunellm_cli::tokenizer_dir(&dir).join("tokenizer.json"),
    )?;
    let name = a.served_name.clone().unwrap_or_else(|| {
        dir.file_name()
            .map_or("model".to_string(), |n| n.to_string_lossy().into_owned())
    });
    eprintln!("embedder: {}", thread.description);
    eprintln!("serving `{name}` on /v1/embeddings");
    let router = server::embeddings::router(name, std::sync::Arc::new(tokenizer), &thread);
    let runtime = tokio::runtime::Runtime::new().map_err(|e| fail(e.to_string()))?;
    let result = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind((a.host.as_str(), a.port)).await?;
        eprintln!("listening on http://{}", listener.local_addr()?);
        server::run(listener, router, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
    });
    thread.stop();
    result.map_err(|e| fail(e.to_string()))
}

/// A speech model's sizes from the options: `--max-batch` sequences (256
/// unless given; fewer if the device has no room), `--max-tokens` decoder
/// tokens and `--max-media` windows a step.
fn speech_layout(a: &Args) -> WhisperLayout {
    let max_batch = match a.max_batch {
        Some(BatchChoice::Fixed(n)) => n,
        _ => DEFAULT_BATCH,
    };
    WhisperLayout {
        page_size: a.page_size,
        max_batch,
        max_tokens: a.max_tokens.max(max_batch),
        max_media: a.max_media,
    }
}

/// Transcribes every `--audio` file; with `--requests N`, N files (cycled)
/// at once, timed.
fn transcribe(a: &Args) -> Result<(), EngineError> {
    use attunellm_cli::speech::{SpeechFront, open_model_with_language, transcribe};
    let dir = std::path::PathBuf::from(a.dir.as_deref().unwrap_or_default());
    let front = SpeechFront::open_with_language(&dir, a.language.as_deref())?;
    if a.print_prompt {
        for path in &a.audio {
            let bytes = std::fs::read(path).map_err(|source| EngineError::Read {
                path: path.clone(),
                source,
            })?;
            let samples = front.load_audio(&bytes)?;
            let language = a.language.as_deref();
            for r in front.requests(&samples, language, a.task, a.sampling.clone(), || 0)? {
                println!("{}", serde_json::to_string(&r.prompt).unwrap_or_default());
            }
        }
        return Ok(());
    }
    let (mut model, description) = open_model_with_language(
        &dir,
        a.device,
        a.precision,
        speech_layout(a),
        a.language.as_deref(),
    )?;
    eprintln!("speech model: {description}");
    let mut audios = Vec::new();
    for path in &a.audio {
        let bytes = std::fs::read(path).map_err(|source| EngineError::Read {
            path: path.clone(),
            source,
        })?;
        audios.push(front.load_audio(&bytes)?);
    }
    let names: Vec<&String> = if a.requests_given {
        a.audio.iter().cycle().take(a.requests).collect()
    } else {
        a.audio.iter().collect()
    };
    let inputs: Vec<Vec<f32>> = if a.requests_given {
        audios.iter().cycle().take(a.requests).cloned().collect()
    } else {
        audios
    };
    let language = a.language.as_deref();
    if a.requests_given {
        // Warm up on the first file.
        transcribe(
            &mut model,
            &front,
            &inputs[..1],
            language,
            a.task,
            a.sampling.clone(),
        )?;
    }
    let start = std::time::Instant::now();
    let texts = transcribe(
        &mut model,
        &front,
        &inputs,
        language,
        a.task,
        a.sampling.clone(),
    )?;
    let wall = start.elapsed().as_secs_f64();
    let seconds: f64 = inputs.iter().map(|s| front.seconds(s)).sum();
    for (name, text) in names.iter().zip(&texts) {
        if a.json {
            println!("{}", serde_json::json!({"file": name, "text": text}));
        } else {
            println!("{name}: {text}");
        }
    }
    let summary = format!(
        "{} files, {seconds:.1} s of audio in {wall:.3} s: {:.1}x real time, {:.2} files/s",
        inputs.len(),
        seconds / wall,
        inputs.len() as f64 / wall
    );
    if a.json {
        println!(
            "{}",
            serde_json::json!({"files": inputs.len(), "audio_seconds": seconds,
                "wall_seconds": wall, "real_time_factor": seconds / wall,
                "files_per_second": inputs.len() as f64 / wall})
        );
    } else {
        eprintln!("{summary}");
    }
    Ok(())
}

/// Serves the audio routes for a speech model until Ctrl-C.
fn serve_speech(a: &Args) -> Result<(), EngineError> {
    use attunellm_cli::server::speech::{SpeechEngine, router};
    use attunellm_cli::server::{self, EngineThread, LiveEngine};
    use attunellm_cli::speech::{SpeechFront, open_model_with_language};
    let dir = std::path::PathBuf::from(a.dir.as_deref().unwrap_or_default());
    let fail = |e: String| EngineError::Server(e);
    let front = std::sync::Arc::new(SpeechFront::open_with_language(
        &dir,
        a.language.as_deref(),
    )?);
    let (model_dir, device, precision, layout) =
        (dir.clone(), a.device, a.precision, speech_layout(a));
    let language = a.language.clone();
    let engine = EngineThread::start(move || {
        let (model, description) =
            open_model_with_language(&model_dir, device, precision, layout, language.as_deref())
                .map_err(|e| e.to_string())?;
        Ok(Box::new(SpeechEngine { model, description }) as Box<dyn LiveEngine>)
    })
    .map_err(fail)?;
    let name = a.served_name.clone().unwrap_or_else(|| {
        dir.file_name()
            .map_or("model".to_string(), |n| n.to_string_lossy().into_owned())
    });
    eprintln!("speech model: {}", engine.facts.description);
    eprintln!("serving `{name}` on /v1/audio/transcriptions and /v1/audio/translations");
    let routes = router(name, front, &engine);
    let runtime = tokio::runtime::Runtime::new().map_err(|e| fail(e.to_string()))?;
    let result = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind((a.host.as_str(), a.port)).await?;
        eprintln!("listening on http://{}", listener.local_addr()?);
        server::run(listener, routes, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
    });
    engine.stop();
    result.map_err(|e| fail(e.to_string()))
}

fn serve(a: &Args) -> Result<(), EngineError> {
    use attunellm_cli::server::{self, EngineThread, LiveEngine, Served};
    let dir = std::path::PathBuf::from(a.dir.as_deref().unwrap_or_default());
    if attunellm_cli::embed::is_embedding_model(&dir) {
        return serve_embeddings(a);
    }
    let speaks = attunellm_cli::speech::is_speech_model(&dir);
    let chats = attunellm_cli::speech::chats(&dir);
    if speaks && !chats {
        return serve_speech(a);
    }
    let fail = |e: String| EngineError::Server(e);
    let args = a.clone();
    let engine = EngineThread::start(move || {
        open(&args, DEFAULT_BATCH)
            .map(|e| Box::new(e) as Box<dyn LiveEngine>)
            .map_err(|e| e.to_string())
    })
    .map_err(fail)?;
    let tokenizer = attunellm_tokenizer::HfTokenizer::from_file(
        attunellm_cli::tokenizer_dir(&dir).join("tokenizer.json"),
    )?;
    let stop = attunellm_cli::served_stop_tokens(&dir, &tokenizer, &engine.facts.stop);
    let chat = server::chat::ChatTemplate::from_dir(&dir).map_err(fail)?;
    let sight = match engine.facts.sees {
        true => Sight::open(&dir, |t| tokenizer.encode(t).ok()).map_err(fail)?,
        false => None,
    };
    let sight = sight.map(|s| s.fetching(a.fetch_media));
    let name = a.served_name.clone().unwrap_or_else(|| {
        dir.file_name()
            .map_or("model".to_string(), |n| n.to_string_lossy().into_owned())
    });
    eprintln!("engine: {}", engine.facts.description);
    eprintln!(
        "serving `{name}`: up to {} tokens a request, stop ids {stop:?}, chat template: {}",
        engine.facts.max_context,
        if chat.own {
            "the model's"
        } else {
            "ChatML (the model has none)"
        }
    );
    let audio_name = name.clone();
    let served = Served {
        name,
        tokenizer: std::sync::Arc::new(tokenizer),
        chat,
        stop,
        separate_reasoning: a.separate_reasoning,
        thinking: a.thinking,
        defaults: server::openai::Defaults::of_dir(&dir).map_err(fail)?,
        sight,
    };
    let mut router = server::router(served, &engine);
    if chats {
        // What writes down speech, for the same model.
        let front = std::sync::Arc::new(attunellm_cli::speech::SpeechFront::open(&dir)?);
        router = router.merge(server::speech::beside_chats(audio_name, front, &engine));
    }
    let runtime = tokio::runtime::Runtime::new().map_err(|e| fail(e.to_string()))?;
    let result = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind((a.host.as_str(), a.port)).await?;
        eprintln!("listening on http://{}", listener.local_addr()?);
        server::run(listener, router, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
    });
    engine.stop();
    result.map_err(|e| fail(e.to_string()))
}

fn main() -> ExitCode {
    if std::env::args().skip(1).any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let a = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let result = match a.command {
        Command::Generate => generate(&a),
        Command::Bench => bench(&a),
        Command::Calibrate => calibrate(&a),
        Command::Tune => tune(&a),
        Command::Serve => serve(&a),
        Command::Profile => profile(&a),
        Command::Embed => embed(&a),
        Command::Transcribe => transcribe(&a),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Result<Args, String> {
        parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn reads_repeated_prompts_and_batch_options() {
        let a = args("--model-dir m --prompt a --prompt b --users 5 --max-batch 4 --ignore-eos")
            .unwrap();
        assert_eq!(a.prompts, ["a", "b"]);
        assert_eq!(a.users, Some(5));
        assert_eq!(a.max_batch, Some(BatchChoice::Fixed(4)));
        assert!(a.ignore_eos);
        assert_eq!(requests(&a.prompts, 5), ["a", "b", "a", "b", "a"]);
    }

    #[test]
    fn reads_bench_sampling_and_auto_batch() {
        let a = args(
            "bench --model-dir m --prompt a --rate 2.5 --requests 10 --max-batch auto \
             --target-ms 20 --temperature 0.7 --top-k 40 --top-p 0.9 --seed 3 --max-tokens 64",
        )
        .unwrap();
        assert_eq!(a.command, Command::Bench);
        assert_eq!((a.rate, a.requests, a.target_ms), (2.5, 10, 20.0));
        assert_eq!(a.max_batch, Some(BatchChoice::Auto));
        assert_eq!(a.max_tokens, 64);
        let s = a.sampling;
        assert_eq!((s.temperature, s.top_k, s.top_p, s.seed), (0.7, 40, 0.9, 3));
    }

    #[test]
    fn an_automatic_context_changes_only_what_is_not_given() {
        let fit = |more: &str| {
            let line = format!("serve --model-dir m --device cuda --max-context auto {more}");
            args(&line).unwrap().fit
        };
        let (free, fixed) = (true, false);
        let up_to = |cache, steps, most| Some(Fit { cache, steps, most });
        let of = |cache, steps| up_to(cache, steps, None);
        assert_eq!(fit(""), of(free, free));
        assert_eq!(fit("--max-batch 4 --kv-cache int4"), of(fixed, free));
        assert_eq!(fit("--precision f16"), of(fixed, free));
        assert_eq!(fit("--max-tokens 2048"), of(free, fixed));
        // A context asked for may cost the same, but gets no longer.
        assert_eq!(fit("--max-context 4096"), up_to(free, free, Some(4096)));
        let given = "--max-context 4096 --kv-cache f16 --max-tokens 512";
        assert_eq!(fit(given), up_to(fixed, fixed, Some(4096)));
        assert_eq!(fit("--max-context 4096 --kv-pages 9"), None);
        let none = args("serve --model-dir m --max-context 4096").unwrap();
        assert_eq!((none.fit, none.max_context), (None, 4096));
        for wrong in [
            "--device cpu",
            "--device cuda --kv-pages 9",
            "--device cuda --max-batch auto",
        ] {
            let line = format!("serve --model-dir m --max-context auto {wrong}");
            assert!(args(&line).is_err(), "{wrong}");
        }
    }

    #[test]
    fn reads_the_prefix_cache_options() {
        let a = args("--model-dir m --prompt b --shared-prefix a --no-prefix-cache --policy fcfs")
            .unwrap();
        assert!(!a.prefix_cache);
        assert_eq!(a.policy, Policy::Fcfs);
        assert_eq!(prompts(&a), ["ab"]);
        let d = args("--model-dir m --prompt b").unwrap();
        assert!(d.prefix_cache && d.policy == Policy::LongestPrefix);
        assert!(args("--model-dir m --prompt b --policy random").is_err());
    }

    #[test]
    fn reads_the_draft_options() {
        let drafts = |s: &str| args(&format!("serve --model-dir m {s}")).unwrap().drafts;
        assert_eq!(drafts(""), None);
        assert_eq!(drafts("--draft-tokens 0 --draft-match 3"), None);
        let (max, min_match) = (12, Drafts::default().min_match);
        assert_eq!(
            drafts("--draft-tokens 12"),
            Some(Drafts {
                min_match,
                max,
                ..Drafts::default()
            })
        );
        let want = Some(Drafts {
            min_match: 3,
            max,
            ..Drafts::default()
        });
        assert_eq!(drafts("--draft-match 3 --draft-tokens 12"), want);
        let own = drafts("--draft-tokens 12 --draft-own-text").unwrap();
        assert_eq!((own.max, own.shared), (12, 0));
        let with_head = args("serve --model-dir m --draft-model h").unwrap();
        assert_eq!(with_head.draft_model.as_deref(), Some("h"));
        assert_eq!(with_head.drafts, Some(Drafts::default()));
        assert_eq!(drafts("--draft-model h --draft-tokens 0"), None);
        assert!(args("serve --model-dir m --draft-match 0").is_err());
        assert!(args("serve --model-dir m --draft-tokens x").is_err());
    }

    #[test]
    fn reads_the_attention_choice() {
        use attunellm_core::AttentionKernel;
        assert_eq!(
            args("--model-dir m --prompt b").unwrap().attention,
            AttentionChoice::Auto
        );
        let a = args("tune --model-dir m --attention split-kv").unwrap();
        assert_eq!(a.command, Command::Tune);
        assert_eq!(
            a.attention,
            AttentionChoice::Fixed(AttentionKernel::SplitKv)
        );
        assert!(args("--model-dir m --prompt b --attention flash").is_err());
    }

    #[test]
    fn reads_the_precision_and_graph_options() {
        let d = args("--model-dir m --prompt b").unwrap();
        assert_eq!((d.precision, d.graphs), (PrecisionChoice::Auto, true));
        let a = args("bench --model-dir m --prompt b --precision f16 --no-cuda-graphs").unwrap();
        assert_eq!(a.precision, "f16".parse().unwrap());
        assert!(!a.graphs);
        assert!(args("--model-dir m --prompt b --precision int4").is_err());
        assert_eq!((d.kv_cache, a.kv_cache), (None, None));
        let a = args("--model-dir m --prompt b --kv-cache int8").unwrap();
        assert_eq!(a.kv_cache, Some(Dtype::I8));
        let a = args("--model-dir m --prompt b --kv-cache int4").unwrap();
        assert_eq!(a.kv_cache, Some(Dtype::I4));
        assert!(args("--model-dir m --prompt b --precision int4").is_err());
        assert!(args("--model-dir m --prompt b --kv-cache int2").is_err());
        let a = args("serve --model-dir m --kv-ram-gb 1.5").unwrap();
        assert_eq!((d.kv_ram_gb, a.kv_ram_gb), (0.0, 1.5));
    }

    #[test]
    fn reads_the_server_options() {
        let a = args("serve --model-dir m --host 0.0.0.0 --port 9000 --served-model-name smol")
            .unwrap();
        assert_eq!(a.command, Command::Serve);
        assert_eq!((a.host.as_str(), a.port), ("0.0.0.0", 9000));
        assert_eq!(a.served_name.as_deref(), Some("smol"));
        let d = args("serve --model-dir m").unwrap();
        assert_eq!(
            (d.host.as_str(), d.port, d.served_name),
            ("127.0.0.1", 8000, None)
        );
        assert!(args("serve --model-dir m --port 70000").is_err());
    }

    #[test]
    fn calibrate_needs_no_prompt_but_generation_does() {
        assert_eq!(
            args("calibrate --model-dir m --context 64")
                .unwrap()
                .command,
            Command::Calibrate
        );
        assert!(args("--model-dir m").is_err());
        assert!(args("bench --model-dir m").is_err());
        assert!(args("--prompt a").is_err()); // no folder
        assert!(args("--model-dir m --prompt a calibrate").is_err()); // only first
        assert!(args("--model-dir m --prompt a --users 0").is_err());
        assert!(args("--model-dir m --prompt a --rate -1").is_err());
    }

    #[test]
    fn batch_sizes_double_up_to_the_maximum() {
        assert_eq!(batch_sizes(1), [1]);
        assert_eq!(batch_sizes(64), [1, 2, 4, 8, 16, 32, 64]);
        assert_eq!(batch_sizes(48), [1, 2, 4, 8, 16, 32, 48]);
    }
}
