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
//! | `qwen3_5` | Qwen3.5 (its text model) | three of every four layers are Gated DeltaNet (linear attention with a recurrent state); the others are QK-normed attention with an output gate and rotary over a quarter of each head; every RMSNorm but the DeltaNet's scales by `1 + w` |
//! | `mistral` | Mistral 7B v0.1 to v0.3, Ministral 8B 2410 | `sliding_window`, when set, on every layer (as transformers' Mistral) |
//! | `ministral` | Ministral (transformers' own class) | sliding window on the layers `layer_types` names |
//! | `ministral3` | Ministral 3 (the text model of `mistral3`) | YaRN RoPE (inverse frequencies blended between theta's and theta's interpolated by `factor`); queries scaled by `1 + β·ln(1 + ⌊pos / original⌋)` (Llama 4's attention temperature) |
//! | `gemma` | Gemma 1 (2B, 7B) | embeddings scaled by √hidden; GELU (tanh) gates the feed-forward; every RMSNorm scales by `1 + w`; head of 256 (2B: one KV head) |
//! | `gemma2` | Gemma 2 (2B, 9B) | Gemma 1's, plus a norm after attention and after the feed-forward as well as before each; every other layer attends within a sliding window; attention scores and the final logits soft-capped (`cap · tanh(x / cap)`); queries scaled by `query_pre_attn_scalar^-1/2` |
//! | `gemma3_text` | Gemma 3 (its text model; 270M is Hima's writer; 4B's language model) | Gemma 2's norms, plus QK-norm; five of every six layers slide, with their own RoPE theta; no soft-capping |
//!
//! Sliding windows, soft-capped scores and a query scale of a model's own
//! are `ScoreRules` of the attention kernels (only some kernels have them;
//! the plan picks among those).
//!
//! Qwen3.5's `config.json` nests the text model's numbers in `text_config`
//! (beside a vision tower this engine does not run); `tie_word_embeddings`
//! is read from the top.
//!
//! Two layouts exist: files written by transformers 4.x put RoPE's theta at
//! the top (`"rope_theta"`); transformers 5.x nests it (`"rope_parameters"`).
//! Both are accepted. Anything that would change the arithmetic and is not
//! implemented (RoPE scalings other than YaRN, Qwen2's `use_sliding_window`,
//! biases elsewhere, another activation) is refused.

use attunellm_core::DeltaNet;
use serde::Deserialize;

use crate::error::ModelError;
use crate::matrix::CheckpointQuant;

/// Which variant of the Llama layout a model uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
    Qwen3,
    Qwen35,
    Gemma,
    Gemma2,
    Gemma3,
    Mistral,
    Ministral3,
}

impl Architecture {
    pub fn name(self) -> &'static str {
        match self {
            Architecture::Llama => "llama",
            Architecture::Qwen2 => "qwen2",
            Architecture::Qwen3 => "qwen3",
            Architecture::Qwen35 => "qwen3_5",
            Architecture::Gemma => "gemma",
            Architecture::Gemma2 => "gemma2",
            Architecture::Gemma3 => "gemma3",
            Architecture::Mistral => "mistral",
            Architecture::Ministral3 => "ministral3",
        }
    }
}

/// The activation that gates the feed-forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlpActivation {
    /// SwiGLU: `silu(gate) · up`.
    Silu,
    /// GeGLU: `gelu_tanh(gate) · up` (Gemma).
    GeluTanh,
}

/// YaRN's RoPE (Ministral 3): each pair's inverse frequency blends theta's
/// (extrapolation) with theta's divided by `factor` (interpolation) along a
/// ramp between the dimensions that turn `beta_fast` and `beta_slow` times
/// in `original_max` positions; cos and sin are multiplied by
/// `attention_factor`. As transformers' `_compute_yarn_parameters`.
#[derive(Clone, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max: usize,
    pub attention_factor: f32,
    pub truncate: bool,
}

impl Yarn {
    /// The inverse frequencies of the `rotary / 2` pairs.
    pub fn inv_freq(&self, theta: f32, rotary: usize) -> Vec<f32> {
        let dim = rotary;
        let correction = |rotations: f64| {
            (dim as f64
                * (self.original_max as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * f64::from(theta).ln())
        };
        let (mut low, mut high) = (
            correction(f64::from(self.beta_fast)),
            correction(f64::from(self.beta_slow)),
        );
        if self.truncate {
            low = low.floor();
            high = high.ceil();
        }
        let (low, mut high) = (low.max(0.0) as f32, high.min(dim as f64 - 1.0) as f32);
        if low == high {
            high += 0.001;
        }
        (0..dim / 2)
            .map(|i| {
                let pos_freq = theta.powf((2 * i) as f32 / dim as f32);
                let extrapolation = 1.0 / pos_freq;
                let interpolation = 1.0 / (self.factor * pos_freq);
                let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                let keep = 1.0 - ramp;
                interpolation * (1.0 - keep) + extrapolation * keep
            })
            .collect()
    }
}

/// YaRN's `mscale`: `0.1 · m · ln(scale) + 1`, 1 for a scale up to 1.
fn yarn_mscale(scale: f32, m: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * m * scale.ln() + 1.0
    }
}

/// What mixes tokens in a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention over the paged KV cache.
    Attention,
    /// A Gated DeltaNet: a recurrent state per sequence, no KV cache.
    Linear,
}

/// The numbers that fix a model's shape (Llama and the variants in the
/// table above).
#[derive(Clone, Debug, PartialEq)]
pub struct LlamaConfig {
    pub architecture: Architecture,
    /// How the checkpoint stores its weight matrices.
    pub quant: CheckpointQuant,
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
    /// Each layer's token mixer, `n_layers` of them.
    pub layer_kinds: Vec<LayerKind>,
    /// The leading values of each head that rotary turns (`head_dim` but for
    /// Qwen3.5).
    pub rotary_dim: usize,
    /// The attention output multiplied by `sigmoid(gate)`, the gate a second
    /// half of each query head's projection (Qwen3.5).
    pub attn_output_gate: bool,
    /// The Gated DeltaNet layers' shape, when there are any.
    pub delta_net: Option<DeltaNet>,
    /// RMSNorm weights stored as offsets from 1 (`x̂ · (1 + w)`, Qwen3.5,
    /// Gemma); the loader adds the 1.
    pub zero_centered_norms: bool,
    pub mlp_activation: MlpActivation,
    /// The window of the sliding-window layers (Mistral, Gemma 3).
    pub sliding_window: Option<usize>,
    /// Which layers attend within the window, `n_layers` of them.
    pub sliding_layers: Vec<bool>,
    /// RoPE's theta in the sliding-window layers, when it differs.
    pub rope_theta_local: Option<f32>,
    /// Token embeddings multiplied by this when looked up (√hidden in
    /// Gemma); the tied output layer uses them as stored.
    pub embed_scale: Option<f32>,
    /// A norm on the attention output and on the feed-forward output before
    /// each joins the residual (Gemma's post-attention and post-feedforward
    /// norms), beside the usual ones before them.
    pub sandwich_norms: bool,
    /// YaRN's RoPE, when the model uses it (Ministral 3).
    pub yarn: Option<Yarn>,
    /// Queries scaled by `1 + beta · ln(1 + ⌊pos / original⌋)` (Ministral
    /// 3): `(beta, original)`.
    pub query_scale: Option<(f32, f32)>,
    /// Attention scores soft-capped to `cap · tanh(s / cap)` (Gemma 2).
    pub attn_softcap: Option<f32>,
    /// The final logits soft-capped the same way (Gemma 2).
    pub final_softcap: Option<f32>,
    /// The scale of `q · k` when it is not `head_dim^-1/2`
    /// (`query_pre_attn_scalar^-1/2`).
    pub attn_scale: Option<f32>,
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
    hidden_act: Option<String>,
    hidden_activation: Option<String>,
    #[serde(default)]
    tie_word_embeddings: bool,
    attention_bias: Option<bool>,
    #[serde(default)]
    use_sliding_window: bool,
    layer_types: Option<Vec<String>>,
    /// Gemma 3 without `layer_types` (older configs): every this many'th
    /// layer is global, the others slide (transformers' default is 6).
    sliding_window_pattern: Option<usize>,
    #[serde(rename = "_sliding_window_pattern")]
    sliding_window_pattern_saved: Option<usize>,
    #[serde(default)]
    mlp_bias: bool,
    rope_theta: Option<f32>,
    rope_scaling: Option<serde_json::Value>,
    rope_parameters: Option<serde_json::Value>,
    rope_local_base_freq: Option<f32>,
    sliding_window: Option<usize>,
    query_pre_attn_scalar: Option<f32>,
    final_logit_softcapping: Option<f32>,
    /// A GGUF model's norms, stored with the 1 a zero-centred norm adds.
    #[serde(default)]
    gguf_norms_offset: bool,
    attn_logit_softcapping: Option<f32>,
    linear_conv_kernel_dim: Option<usize>,
    linear_key_head_dim: Option<usize>,
    linear_value_head_dim: Option<usize>,
    linear_num_key_heads: Option<usize>,
    linear_num_value_heads: Option<usize>,
}

#[derive(Deserialize)]
struct RopeParameters {
    rope_theta: Option<f32>,
    rope_type: Option<String>,
    /// transformers 4's name for rope_type.
    #[serde(rename = "type")]
    kind: Option<String>,
    partial_rotary_factor: Option<f32>,
    factor: Option<f32>,
    beta_fast: Option<f32>,
    beta_slow: Option<f32>,
    original_max_position_embeddings: Option<usize>,
    attention_factor: Option<f32>,
    mscale: Option<f32>,
    mscale_all_dim: Option<f32>,
    truncate: Option<bool>,
    llama_4_scaling_beta: Option<f32>,
}

impl RopeParameters {
    fn rope_type(&self) -> &str {
        self.rope_type
            .as_deref()
            .or(self.kind.as_deref())
            .unwrap_or("default")
    }

    /// YaRN's settings, as transformers fills them in.
    fn yarn(&self, max_position_embeddings: usize) -> Result<Yarn, ModelError> {
        let original = self.original_max_position_embeddings.ok_or_else(|| {
            ModelError::Config("YaRN without original_max_position_embeddings".to_string())
        })?;
        let factor = self
            .factor
            .unwrap_or(max_position_embeddings as f32 / original as f32);
        let attention_factor = match (self.attention_factor, self.mscale, self.mscale_all_dim) {
            (Some(a), _, _) => a,
            (None, Some(m), Some(all)) if m != 0.0 && all != 0.0 => {
                yarn_mscale(factor, m) / yarn_mscale(factor, all)
            }
            _ => yarn_mscale(factor, 1.0),
        };
        Ok(Yarn {
            factor,
            beta_fast: self.beta_fast.filter(|&b| b != 0.0).unwrap_or(32.0),
            beta_slow: self.beta_slow.filter(|&b| b != 0.0).unwrap_or(1.0),
            original_max: original,
            attention_factor,
            truncate: self.truncate.unwrap_or(true),
        })
    }
}

impl LlamaConfig {
    /// Parses and checks a `config.json`.
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let config = |e: serde_json::Error| ModelError::Config(e.to_string());
        let mut json: serde_json::Value = serde_json::from_str(text).map_err(config)?;
        // How the checkpoint stores its matrices sits at the top.
        let quant = CheckpointQuant::from_config(&json)?;
        // A model with a vision tower keeps its text model's numbers apart.
        let tie_on_top = json["tie_word_embeddings"].as_bool();
        if let Some(text_config) = json.get_mut("text_config").map(serde_json::Value::take) {
            json = text_config;
        }
        let mut raw: RawConfig = serde_json::from_value(json).map_err(config)?;
        if let Some(tie) = tie_on_top {
            raw.tie_word_embeddings = tie;
        }
        let architecture = match raw.model_type.as_str() {
            "llama" => Architecture::Llama,
            "qwen2" => Architecture::Qwen2,
            "qwen3" => Architecture::Qwen3,
            "qwen3_5" | "qwen3_5_text" => Architecture::Qwen35,
            "gemma" => Architecture::Gemma,
            "gemma2" => Architecture::Gemma2,
            "gemma3_text" => Architecture::Gemma3,
            "mistral" | "ministral" => Architecture::Mistral,
            "ministral3" => Architecture::Ministral3,
            other => {
                return Err(ModelError::Unsupported(format!("model_type `{other}`")));
            }
        };
        let gemma = matches!(
            architecture,
            Architecture::Gemma | Architecture::Gemma2 | Architecture::Gemma3
        );
        let gemma3 = architecture == Architecture::Gemma3;
        let activation = raw
            .hidden_activation
            .clone()
            .or(raw.hidden_act.clone())
            .unwrap_or_else(|| "silu".to_string());
        let mlp_activation = match activation.as_str() {
            "silu" => MlpActivation::Silu,
            "gelu_pytorch_tanh" | "gelu_new" if gemma => MlpActivation::GeluTanh,
            // Gemma 1's configs say "gelu"; transformers runs the tanh form.
            "gelu" if architecture == Architecture::Gemma => MlpActivation::GeluTanh,
            other => {
                return Err(ModelError::Unsupported(format!("activation `{other}`")));
            }
        };
        if !gemma && (raw.final_logit_softcapping.is_some() || raw.attn_logit_softcapping.is_some())
        {
            return Err(ModelError::Unsupported("logit softcapping".to_string()));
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
        let hybrid = architecture == Architecture::Qwen35;
        // transformers' Mistral and Ministral 3 put `sliding_window`, when
        // set, on every layer whatever `layer_types` says (Ministral 8B
        // 2410's config has both); its Ministral class follows the types.
        let window_everywhere = (raw.model_type == "mistral" || raw.model_type == "ministral3")
            && raw.sliding_window.is_some();
        let per_type_windows = gemma || raw.model_type == "ministral";
        let mut sliding_layers = vec![window_everywhere; raw.num_hidden_layers];
        // As transformers fills them in for a Gemma 3 config without them.
        let derived: Vec<String>;
        let sliding_by_default =
            matches!(architecture, Architecture::Gemma2 | Architecture::Gemma3);
        let layer_types = match (&raw.layer_types, sliding_by_default) {
            (None, true) => {
                // Gemma 2: every other layer slides; Gemma 3: five of six.
                let default = if architecture == Architecture::Gemma2 {
                    2
                } else {
                    6
                };
                let pattern = raw
                    .sliding_window_pattern
                    .or(raw.sliding_window_pattern_saved)
                    .unwrap_or(default)
                    .max(1);
                derived = (0..raw.num_hidden_layers)
                    .map(|i| {
                        if (i + 1) % pattern == 0 {
                            "full_attention".to_string()
                        } else {
                            "sliding_attention".to_string()
                        }
                    })
                    .collect();
                Some(&derived)
            }
            (types, _) => types.as_ref(),
        };
        let layer_types = if window_everywhere { None } else { layer_types };
        let layer_kinds = match layer_types {
            None => vec![LayerKind::Attention; raw.num_hidden_layers],
            Some(types) => types
                .iter()
                .enumerate()
                .map(|(i, t)| match t.as_str() {
                    "full_attention" => Ok(LayerKind::Attention),
                    "linear_attention" if hybrid => Ok(LayerKind::Linear),
                    "sliding_attention" if per_type_windows => {
                        if let Some(s) = sliding_layers.get_mut(i) {
                            *s = true;
                        }
                        Ok(LayerKind::Attention)
                    }
                    "sliding_attention" => Err(ModelError::Unsupported(
                        "sliding-window attention".to_string(),
                    )),
                    other => Err(ModelError::Unsupported(format!("layer type `{other}`"))),
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        let sliding_window = if sliding_layers.contains(&true) {
            Some(raw.sliding_window.ok_or_else(|| {
                ModelError::Config("sliding layers without `sliding_window`".to_string())
            })?)
        } else {
            None
        };
        if layer_kinds.len() != raw.num_hidden_layers {
            return Err(ModelError::Config(format!(
                "{} layer types for {} layers",
                layer_kinds.len(),
                raw.num_hidden_layers
            )));
        }
        if raw.use_sliding_window {
            return Err(ModelError::Unsupported(
                "sliding-window attention".to_string(),
            ));
        }
        // transformers 4 keeps scaling apart (`rope_scaling`) from theta at
        // the top; transformers 5 nests both in `rope_parameters`.
        let mut rope_parameters = raw.rope_parameters.clone();
        if let Some(scaling) = raw.rope_scaling.as_ref().filter(|v| !v.is_null()) {
            if rope_parameters.is_some() {
                return Err(ModelError::Config(
                    "both rope_scaling and rope_parameters".to_string(),
                ));
            }
            let mut merged = scaling.clone();
            if let Some(theta) = raw.rope_theta {
                merged["rope_theta"] = theta.into();
            }
            rope_parameters = Some(merged);
        }
        let rope = |v: &serde_json::Value| -> Result<RopeParameters, ModelError> {
            let p: RopeParameters = serde_json::from_value(v.clone()).map_err(config)?;
            match p.rope_type() {
                "default" | "yarn" => Ok(p),
                other => Err(ModelError::Unsupported(format!("RoPE type `{other}`"))),
            }
        };
        let theta_of = |p: &RopeParameters| {
            p.rope_theta
                .or(raw.rope_theta)
                .ok_or_else(|| ModelError::Config("rope_parameters without rope_theta".to_string()))
        };
        let mut yarn = None;
        let mut query_scale = None;
        // transformers 5 nests RoPE per layer type when the types differ
        // (Gemma 3); the sliding layers' theta is its own.
        let (rope_theta, rotary_factor, rope_theta_local) = match &rope_parameters {
            Some(v) if v.get("full_attention").is_some() => {
                let full = rope(&v["full_attention"])?;
                let local = match v.get("sliding_attention") {
                    Some(l) => Some(theta_of(&rope(l)?)?),
                    None => None,
                };
                if full.rope_type() != "default" {
                    return Err(ModelError::Unsupported(
                        "RoPE scaling per layer type".to_string(),
                    ));
                }
                (
                    theta_of(&full)?,
                    full.partial_rotary_factor.unwrap_or(1.0),
                    local,
                )
            }
            // Qwen3.5's mrope sections matter for images only: text has
            // the same position on every axis, which is plain rotary.
            Some(v) => {
                let p = rope(v)?;
                if p.rope_type() == "yarn" {
                    yarn = Some(p.yarn(raw.max_position_embeddings)?);
                }
                if architecture == Architecture::Ministral3 {
                    let beta = p.llama_4_scaling_beta.ok_or_else(|| {
                        ModelError::Config("ministral3 without llama_4_scaling_beta".to_string())
                    })?;
                    let original = p.original_max_position_embeddings.ok_or_else(|| {
                        ModelError::Config(
                            "ministral3 without original_max_position_embeddings".to_string(),
                        )
                    })?;
                    query_scale = Some((beta, original as f32));
                }
                (theta_of(&p)?, p.partial_rotary_factor.unwrap_or(1.0), None)
            }
            // Unset, Gemma 3's bases are transformers' defaults: 1e6 for the
            // global layers, 1e4 for the sliding ones.
            None if gemma3 => (
                raw.rope_theta.unwrap_or(1_000_000.0),
                1.0,
                Some(raw.rope_local_base_freq.unwrap_or(10_000.0)),
            ),
            None => (
                raw.rope_theta.unwrap_or(10_000.0),
                1.0,
                raw.rope_local_base_freq,
            ),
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
        // Gemma scales queries by query_pre_attn_scalar^-1/2: the kernels'
        // own head_dim^-1/2 unless the two differ.
        let attn_scale = match raw.query_pre_attn_scalar {
            Some(q) if q <= 0.0 => {
                return Err(ModelError::Config(format!("query_pre_attn_scalar {q}")));
            }
            Some(q) if q != head_dim as f32 => Some(1.0 / q.sqrt()),
            _ => None,
        };
        let cap = |c: Option<f32>| c.filter(|&v| v > 0.0);
        let rotary_dim = (head_dim as f32 * rotary_factor) as usize;
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
            return Err(ModelError::Config(format!(
                "rotary over {rotary_dim} of a head of {head_dim}"
            )));
        }
        let delta_net = if layer_kinds.contains(&LayerKind::Linear) {
            let need = |v: Option<usize>, name: &str| {
                v.ok_or_else(|| ModelError::Config(format!("`{name}` is missing")))
            };
            let net = DeltaNet {
                n_k_heads: need(raw.linear_num_key_heads, "linear_num_key_heads")?,
                n_v_heads: need(raw.linear_num_value_heads, "linear_num_value_heads")?,
                k_dim: need(raw.linear_key_head_dim, "linear_key_head_dim")?,
                v_dim: need(raw.linear_value_head_dim, "linear_value_head_dim")?,
                conv_kernel: need(raw.linear_conv_kernel_dim, "linear_conv_kernel_dim")?,
            };
            if !net.valid() {
                return Err(ModelError::Unsupported(format!(
                    "Gated DeltaNet shape {net:?}"
                )));
            }
            Some(net)
        } else {
            None
        };
        Ok(Self {
            architecture,
            quant,
            attention_bias,
            qk_norm: matches!(
                architecture,
                Architecture::Qwen3 | Architecture::Qwen35 | Architecture::Gemma3
            ),
            attn_softcap: cap(raw.attn_logit_softcapping),
            final_softcap: cap(raw.final_logit_softcapping),
            attn_scale,
            layer_kinds,
            rotary_dim,
            attn_output_gate: hybrid,
            delta_net,
            zero_centered_norms: (hybrid || gemma) && !raw.gguf_norms_offset,
            mlp_activation,
            sliding_window,
            sliding_layers,
            rope_theta_local: if gemma3 { rope_theta_local } else { None },
            embed_scale: gemma.then(|| (raw.hidden_size as f32).sqrt()),
            sandwich_norms: gemma && architecture != Architecture::Gemma,
            yarn,
            query_scale,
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

    /// The longest sequence this engine runs: the model's positions (the
    /// kernels the plan picks for a model with sliding layers have windows).
    pub fn context_limit(&self) -> usize {
        self.max_position_embeddings
    }

    /// The score rules of every layer together, for choosing kernels: the
    /// sliding window if any layer slides, the soft-cap and the scale.
    pub fn score_rules(&self) -> attunellm_core::ScoreRules {
        attunellm_core::ScoreRules {
            window: self.sliding_window.unwrap_or(0),
            softcap: self.attn_softcap.unwrap_or(0.0),
            scale: self.attn_scale.unwrap_or(0.0),
        }
    }

    /// Layer `l`'s score rules: the window only if it slides.
    pub fn layer_rules(&self, l: usize) -> attunellm_core::ScoreRules {
        let slides = self.sliding_layers.get(l).copied().unwrap_or(false);
        attunellm_core::ScoreRules {
            window: if slides {
                self.sliding_window.unwrap_or(0)
            } else {
                0
            },
            ..self.score_rules()
        }
    }

    /// RoPE's theta in layer `l`.
    pub fn theta(&self, l: usize) -> f32 {
        match (self.sliding_layers.get(l), self.rope_theta_local) {
            (Some(true), Some(local)) => local,
            _ => self.rope_theta,
        }
    }

    /// Values per token in one layer's key (or value) cache.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Values per token in the queries (and the attention output).
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Layers with softmax attention: the ones with a KV cache.
    pub fn attention_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == LayerKind::Attention)
            .count()
    }

    /// Whether any layer keeps a recurrent state per sequence.
    pub fn recurrent(&self) -> bool {
        self.delta_net.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Mistral-shaped text config with `extra` fields added or replaced.
    fn mistral(model_type: &str, extra: serde_json::Value) -> Result<LlamaConfig, ModelError> {
        let mut v = serde_json::json!({
            "model_type": model_type, "vocab_size": 32768, "hidden_size": 4096,
            "intermediate_size": 14336, "num_hidden_layers": 4, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-5,
            "rope_theta": 1e6, "max_position_embeddings": 32768, "tie_word_embeddings": false,
            "hidden_act": "silu", "sliding_window": null
        });
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        LlamaConfig::from_json(&v.to_string())
    }

    #[test]
    fn mistral_puts_its_window_on_every_layer_whatever_the_layer_types() {
        // Mistral 7B v0.1.
        let c = mistral("mistral", serde_json::json!({"sliding_window": 4096})).unwrap();
        assert_eq!(c.architecture, Architecture::Mistral);
        assert_eq!(c.sliding_layers, [true; 4]);
        // v0.2 and v0.3: none.
        let c = mistral("mistral", serde_json::json!({})).unwrap();
        assert_eq!(c.sliding_layers, [false; 4]);
        assert_eq!(c.sliding_window, None);
        // Ministral 8B 2410: model_type mistral with alternating layer types,
        // which transformers' Mistral ignores.
        let types = [
            "full_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
        ];
        let c = mistral(
            "mistral",
            serde_json::json!({"sliding_window": 32768, "layer_types": types}),
        )
        .unwrap();
        assert_eq!(c.sliding_layers, [true; 4]);
        // transformers' Ministral class follows the types.
        let c = mistral(
            "ministral",
            serde_json::json!({"sliding_window": 32768, "layer_types": types}),
        )
        .unwrap();
        assert_eq!(c.sliding_layers, [false, true, false, true]);
    }

    #[test]
    fn ministral3_s_yarn_matches_transformers() {
        let rope = serde_json::json!({
            "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1,
            "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384,
            "rope_theta": 1e6, "rope_type": "yarn", "type": "yarn"
        });
        let text = serde_json::json!({"rope_parameters": rope, "max_position_embeddings": 262144});
        let c = mistral("ministral3", text).unwrap();
        assert_eq!(c.architecture, Architecture::Ministral3);
        assert_eq!(c.query_scale, Some((0.1, 16384.0)));
        let y = c.yarn.clone().unwrap();
        assert_eq!(y.attention_factor, 1.0);
        // transformers 5.27.1's inverse frequencies for Ministral 3 3B.
        let f = y.inv_freq(c.rope_theta, c.rotary_dim);
        assert_eq!(f.len(), 64);
        for (i, want) in [
            (0, 1.0),
            (10, 0.115_478_2),
            (20, 0.013_335_215),
            (30, 6.907_023e-4),
            (40, 1.111_424_6e-5),
            (63, 7.755_861e-8),
        ] {
            assert!((f[i] - want).abs() <= want * 1e-5, "{i}: {} {want}", f[i]);
        }
        // The same in transformers 4's form: rope_scaling beside rope_theta.
        let mut legacy = rope.clone();
        legacy.as_object_mut().unwrap().remove("rope_theta");
        let old = mistral(
            "ministral3",
            serde_json::json!({"rope_scaling": legacy, "max_position_embeddings": 262144}),
        )
        .unwrap();
        assert_eq!((old.yarn, old.query_scale), (c.yarn, c.query_scale));
    }

    #[test]
    fn yarn_s_attention_factor_follows_mscale() {
        let rope = |extra: serde_json::Value| {
            let mut r = serde_json::json!({"rope_type": "yarn", "factor": 4.0, "rope_theta": 1e4,
                                           "original_max_position_embeddings": 4096});
            for (k, x) in extra.as_object().unwrap() {
                r[k] = x.clone();
            }
            mistral("mistral", serde_json::json!({"rope_parameters": r}))
                .unwrap()
                .yarn
                .unwrap()
                .attention_factor
        };
        assert!((rope(serde_json::json!({})) - (0.1 * 4f32.ln() + 1.0)).abs() < 1e-6);
        assert_eq!(rope(serde_json::json!({"attention_factor": 0.5})), 0.5);
        let both = rope(serde_json::json!({"mscale": 2.0, "mscale_all_dim": 1.0}));
        assert!((both - (0.2 * 4f32.ln() + 1.0) / (0.1 * 4f32.ln() + 1.0)).abs() < 1e-6);
    }

    #[test]
    fn other_rope_scalings_are_refused() {
        let linear = serde_json::json!({"rope_scaling": {"type": "linear", "factor": 2.0}});
        assert!(matches!(
            mistral("mistral", linear),
            Err(ModelError::Unsupported(_))
        ));
    }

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

    /// An older Gemma 3 config names no layer types: transformers makes
    /// every sixth layer (or every `sliding_window_pattern`th) global.
    #[test]
    fn gemma3_without_layer_types_takes_its_pattern() {
        let text = include_str!("../tests/fixtures/tiny_gemma3/config.json");
        let full = LlamaConfig::from_json(text).unwrap();
        let mut raw: serde_json::Value = serde_json::from_str(text).unwrap();
        raw.as_object_mut().unwrap().remove("layer_types");
        let derived = LlamaConfig::from_json(&raw.to_string()).unwrap();
        assert_eq!(derived.sliding_layers, full.sliding_layers);
        assert_eq!(full.sliding_layers, [true, true, true, true, true, false]);
        raw.as_object_mut()
            .unwrap()
            .remove("_sliding_window_pattern");
        raw["sliding_window_pattern"] = 2.into();
        let every_other = LlamaConfig::from_json(&raw.to_string()).unwrap();
        assert_eq!(
            every_other.sliding_layers,
            [true, false, true, false, true, false]
        );
        assert_eq!(every_other.theta(0), 10_000.0);
        assert_eq!(every_other.theta(1), 1_000_000.0);
    }

    #[test]
    fn reads_qwen35_from_its_text_config() {
        let c = LlamaConfig::from_json(include_str!("../tests/fixtures/tiny_qwen35/config.json"))
            .unwrap();
        assert_eq!(c.architecture, Architecture::Qwen35);
        assert_eq!(
            c.layer_kinds,
            [
                LayerKind::Linear,
                LayerKind::Linear,
                LayerKind::Linear,
                LayerKind::Attention
            ]
        );
        assert_eq!(c.attention_layers(), 1);
        assert!(c.recurrent() && c.attn_output_gate && c.zero_centered_norms && c.qk_norm);
        assert_eq!((c.head_dim, c.rotary_dim), (32, 8)); // a quarter
        assert!(c.tie_word_embeddings); // from the top, not text_config
        let net = c.delta_net.unwrap();
        assert_eq!(
            (net.n_k_heads, net.n_v_heads, net.k_dim, net.v_dim),
            (2, 4, 16, 16)
        );
        assert_eq!((net.conv_dim(), net.in_width()), (128, 128 + 64 + 8));
        // Plain models: every layer attends, over the whole head.
        let q = LlamaConfig::from_json(QWEN3).unwrap();
        assert_eq!(q.attention_layers(), q.n_layers);
        assert_eq!(q.rotary_dim, q.head_dim);
        assert!(!q.recurrent() && !q.attn_output_gate);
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
