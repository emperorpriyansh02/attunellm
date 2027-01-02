//! Published checkpoints opened by the names, types and shapes of their
//! tensors: `tools/published_headers.py` copies the headers of a model's
//! files from Hugging Face and leaves their weights out (holes in the files,
//! read as zeros), so a model of 400 GB takes some megabytes. Every kind of
//! layer is loaded as the engine loads it, and no tensor of it may be left
//! over: one the engine does not know would change the model's answers.
//!
//! ATTUNELLM_PUBLISHED=<folder> cargo test -p attunellm-model --test published -- --ignored --nocapture

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use attunellm_core::{RawTensor, SharedBytes, TensorInfo, WeightError, WeightSource};
use attunellm_loader::{
    GgufWeights, MmprojWeights, find_mmproj, hf_files, is_mmproj, is_native, native_files,
    open_model_weights,
};
use attunellm_model::{
    AssistantConfig, Drafter, LazyLlamaWeights, LlamaConfig, LlamaWeightSet, LoadedLayer, Matrix,
    Mixer, Mlp, ModelError, TowerWeights,
};
use attunellm_quant::DequantRegistry;

/// A source that notes which tensors were read.
struct Noting {
    of: Box<dyn WeightSource>,
    read: RefCell<BTreeSet<String>>,
}

impl Noting {
    fn note<T>(&self, name: &str, got: Result<T, WeightError>) -> Result<T, WeightError> {
        if got.is_ok() {
            self.read.borrow_mut().insert(name.to_string());
        }
        got
    }
}

impl WeightSource for Noting {
    fn tensors(&self) -> &[TensorInfo] {
        self.of.tensors()
    }
    fn tensor_info(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        self.of.tensor_info(name)
    }
    fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        self.note(name, self.of.tensor_bytes(name))
    }
    fn int_tensor(&self, name: &str) -> Result<Vec<i64>, WeightError> {
        self.note(name, self.of.int_tensor(name))
    }
    fn raw_tensor(&self, name: &str) -> Result<RawTensor<'_>, WeightError> {
        self.note(name, self.of.raw_tensor(name))
    }
    fn shared_bytes(&self, name: &str) -> Result<SharedBytes, WeightError> {
        self.note(name, self.of.shared_bytes(name))
    }
}

/// A model's settings and tensors: a folder of Hugging Face's, or of a GGUF
/// file's parts.
fn open(dir: &Path) -> Result<(LlamaConfig, String, Noting), ModelError> {
    let mut files: Vec<_> = (std::fs::read_dir(dir).unwrap())
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "gguf") && !is_mmproj(p))
        .collect();
    files.sort();
    let (config, of): (String, Box<dyn WeightSource>) = match files.first() {
        Some(first) => {
            let weights = GgufWeights::open(first)?;
            (hf_files(&weights)?.config.to_string(), Box::new(weights))
        }
        None => (
            match is_native(dir) {
                true => native_files(dir)?.config.to_string(),
                false => std::fs::read_to_string(dir.join("config.json")).unwrap(),
            },
            open_model_weights(dir)?,
        ),
    };
    let read = RefCell::default();
    Ok((
        LlamaConfig::from_json(&config)?,
        config,
        Noting { of, read },
    ))
}

/// How a layer's matrices are kept: by code, or as values.
fn kept(layer: LoadedLayer, forms: &mut BTreeMap<String, usize>) {
    let mut count = |m: &Matrix| {
        let name = match m {
            Matrix::Quantized(q) => q.code.name(),
            Matrix::Dense(v) if v.is_empty() => return,
            Matrix::Dense(_) => "values".to_string(),
        };
        *forms.entry(name).or_default() += 1;
    };
    match &layer.mixer {
        Mixer::Attention(a) => [&a.wq, &a.wk, &a.wv, &a.wo]
            .into_iter()
            .for_each(&mut count),
        Mixer::Linear(l) => ([&l.w_qkv, &l.w_z, &l.w_out, &l.w_b].into_iter()).for_each(&mut count),
        Mixer::Recurrence(w) => [&w.w_x, &w.w_y, &w.w_out].into_iter().for_each(&mut count),
    }
    if let Some(m) = &layer.mlp {
        [&m.gate, &m.up, &m.down].into_iter().for_each(count);
    }
}

/// The most values of a layer's experts worth reading as f32 here: 5 GB.
const MOST: usize = 1_300_000_000;

/// An assistant, for the model in the folder of its name without that.
fn check_assistant(dir: &Path) -> Result<String, ModelError> {
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let model = dir.to_str().unwrap().replace("-assistant", "");
    let model = std::fs::read_to_string(Path::new(&model).join("config.json")).unwrap();
    let model = LlamaConfig::from_json(&model)?;
    let source = Noting {
        of: open_model_weights(dir)?,
        read: RefCell::default(),
    };
    let registry = DequantRegistry::with_defaults();
    let Drafter::Assistant(both) = Drafter::load(&source, &registry, &config, &model)? else {
        panic!("another kind of drafter")
    };
    let read = source.read.borrow();
    let names = source.tensors().iter().map(|t| t.name.as_str());
    // The clusters' tokens are integers, which are not noted; the output layer
    // is the table.
    let left: Vec<_> = names
        .filter(|n| !read.contains(*n) && !n.ends_with("token_ordering") && *n != "lm_head.weight")
        .collect();
    assert!(left.is_empty(), "not used: {left:?}");
    Ok(format!(
        "an assistant of {} layers, reading layers {:?}, clusters {:?}",
        both.1.layers.len(),
        both.0.text.kv_shared_from,
        both.0.clusters
    ))
}

fn check(dir: &Path) -> Result<String, ModelError> {
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap_or_default();
    if AssistantConfig::is_one(&text) {
        return check_assistant(dir);
    }
    let (c, config, source) = open(dir)?;
    let registry = DequantRegistry::with_defaults();
    let weights = LazyLlamaWeights::new(&source, &registry, &c);
    // The first layer of each kind, those with n-grams, and the last.
    let mut layers: BTreeSet<usize> = c.ngrams.iter().map(|n| n.layer).collect();
    for i in 0..c.n_layers {
        let same = |j: &usize| {
            c.layer_kinds[*j] == c.layer_kinds[i] && c.moe_of(*j).is_some() == c.moe_of(i).is_some()
        };
        if !(0..i).any(|j| same(&j)) {
            layers.insert(i);
        }
    }
    layers.insert(c.n_layers - 1);
    let mut forms = BTreeMap::new();
    let mut read_experts = true;
    for &i in &layers {
        kept(weights.layer(i)?, &mut forms);
        let Some(m) = c.moe_of(i) else { continue };
        read_experts = 3 * m.route.experts * m.intermediate * c.hidden_size <= MOST;
        if read_experts {
            let experts = weights.experts(i)?;
            assert_eq!(experts.len(), m.route.experts);
            let Mlp { gate, .. } = &experts[0];
            let form = match gate {
                Matrix::Quantized(q) => q.code.name(),
                Matrix::Dense(_) => "values".to_string(),
            };
            *forms.entry(format!("experts {form}")).or_default() += 1;
        }
    }
    // T5Gemma's encoder is read as its decoder is, and each layer's attention
    // to it where that is apart.
    if let Some(source) = &c.source {
        let part = weights.encoder()?.expect("an encoder");
        for i in 0..source.encoder.n_layers {
            kept(part.set().layer(i)?, &mut forms);
        }
        part.set().embed()?;
        part.set().final_norm()?;
        for i in 0..c.n_layers {
            layers.insert(i);
            assert_eq!(weights.cross(i)?.is_some(), !source.merged);
            weights.layer(i)?;
        }
    }
    weights.embed()?;
    weights.final_norm()?;
    weights.lm_head()?;
    weights.stream_mixer()?;
    let blocks = weights.conditioning()?.is_some();
    assert_eq!(blocks, c.diffusion.is_some());
    let mut table = String::new();
    for (t, n) in weights.ngram_tables()?.iter().zip(&c.ngrams) {
        // The last row is in the hole at the end of the last file.
        let mut out = vec![1.0; 2 * n.row_dim()];
        t.read(&[0, n.rows - 1], &mut out)?;
        assert!(out[n.row_dim()..].iter().all(|&v| v == 0.0));
        table = format!(", n-gram table of {:.1} GB", t.bytes() as f64 / 1e9);
    }
    let tower = match find_mmproj(dir) {
        Some(file) => {
            let towers = Noting {
                of: Box::new(MmprojWeights::open(file)?),
                read: RefCell::default(),
            };
            let config = MmprojWeights::open(find_mmproj(dir).unwrap())?;
            let tower = TowerWeights::load(&towers, &registry, &config.config().to_string())?;
            let read = towers.read.borrow();
            let names = towers.tensors().iter().map(|t| &t.name);
            let left: Vec<_> = names.filter(|n| !read.contains(*n)).collect();
            assert!(left.is_empty(), "not used: {left:?}");
            tower
        }
        None => TowerWeights::load(&source, &registry, &config)?,
    };
    let sees = (tower.as_ref()).map_or(String::new(), |t| {
        format!(", a tower of {:.2} billion values", t.values() as f64 / 1e9)
    });
    let read = source.read.borrow();
    let known = |name: &str| {
        let layer = name
            .split("layers.")
            .nth(1)
            .and_then(|r| r.split('.').next()?.parse().ok());
        let own = layer.is_some_and(|l: usize| layers.contains(&l));
        // Keys and values of a layer that reads another's cache.
        let shares = layer.is_some_and(|l| c.kv_shared_from.get(l).copied().flatten().is_some());
        let mut keys = ["k_proj", "v_proj", "k_norm"].iter();
        if shares && keys.any(|k| name.contains(k)) {
            return true;
        }
        // A tower is read whole, but for SigLIP's head, which Gemma leaves out.
        let parts = [
            "visual.",
            "vision_tower",
            "multi_modal_projector",
            "vision_embedder",
            "embed_vision",
            "audio_tower",
            "embed_audio",
        ];
        if tower.is_some() && parts.iter().any(|t| name.contains(t)) {
            return read.contains(name) || name.contains("vision_model.head.");
        }
        let ours = !["visual", "mtp.", "vision", "audio"]
            .iter()
            .any(|t| name.contains(t));
        let left_out = !read_experts && name.contains(".experts");
        // Scales for quantizing activations, which this engine does not, and
        // the KV cache, whose scales it finds itself.
        let aside = [
            ".input_scale",
            ".activation_scale",
            "_activation_scale",
            ".input_global_scale",
            ".k_scale",
            ".v_scale",
            ".inv_freq",
        ];
        let aside = aside.iter().any(|t| name.ends_with(t));
        !(own && ours) || left_out || aside || read.contains(name)
    };
    let unknown: Vec<&str> = (source.tensors().iter())
        .map(|t| t.name.as_str())
        .filter(|n| !known(n))
        .collect();
    assert!(unknown.is_empty(), "not used: {unknown:?}");
    let forms: Vec<String> = forms.iter().map(|(k, n)| format!("{n} {k}")).collect();
    let skipped = if read_experts {
        ""
    } else {
        ", experts not read (too large)"
    };
    Ok(format!(
        "{} layers, {}: {}{table}{sees}{skipped}",
        c.n_layers,
        c.quant.name(),
        forms.join(", ")
    ))
}

#[test]
#[ignore = "needs ATTUNELLM_PUBLISHED: headers of published models (tools/published_headers.py)"]
fn published_checkpoints_open() {
    let folder = std::env::var("ATTUNELLM_PUBLISHED").expect("ATTUNELLM_PUBLISHED");
    let only = std::env::var("ATTUNELLM_ONLY").unwrap_or_default();
    let mut dirs: Vec<_> = (std::fs::read_dir(folder).unwrap())
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir() && p.to_string_lossy().contains(&only))
        .collect();
    dirs.sort();
    let mut failed = Vec::new();
    for dir in &dirs {
        let name = dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .replace("__", "/");
        let from = std::time::Instant::now();
        let ran = std::panic::catch_unwind(|| check(dir));
        let said = match ran {
            Ok(Ok(said)) => format!("ok      {said}"),
            Ok(Err(e)) => format!("FAILED  {e}"),
            Err(p) => {
                let why = p.downcast_ref::<String>().cloned();
                format!("FAILED  {}", why.unwrap_or_default())
            }
        };
        println!("{name}: {said} [{:.1} s]", from.elapsed().as_secs_f32());
        if said.starts_with("FAILED") {
            failed.push(name);
        }
    }
    assert!(failed.is_empty() && !dirs.is_empty(), "{failed:?}");
}
