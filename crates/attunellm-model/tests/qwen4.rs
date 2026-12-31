//! Qwen4's text model against Hugging Face transformers.
//!
//! `tests/fixtures/tiny_qwen4_moe/` and `tiny_qwen4/` are random models saved
//! by transformers (`tests/fixtures/make_qwen4_fixtures.py`): residual
//! streams joined by hyper-connections, Gated DeltaNet layers and one whose
//! attention sees the blocks an indexer picks; the first also has n-gram
//! embeddings and experts. The input is longer than what the indexer may
//! pick, and has ends of texts in it. `tiny_qwen3_next/`, Qwen4's forebear, has
//! the DeltaNet and the experts alone.

use std::path::PathBuf;

use attunellm_core::{
    Dtype, Event, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, SeqChunk,
    generate, generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, KvLayout, LazyLlamaWeights, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const VOCAB: usize = 96;
const MODELS: [&str; 3] = ["tiny_qwen4_moe", "tiny_qwen4", "tiny_qwen3_next"];

/// How far logits may be from transformers'. The tiny Qwen3-Next magnifies
/// what is rounded: transformers' own logits for a whole text and for a token
/// at a time are up to 3.1e-4 apart.
fn tolerance(name: &str) -> f32 {
    if name == "tiny_qwen3_next" {
        1e-3
    } else {
        2e-4
    }
}

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn config(name: &str) -> LlamaConfig {
    let json = std::fs::read_to_string(fixture(name).join("config.json")).unwrap();
    LlamaConfig::from_json(&json).unwrap()
}

fn tiny(name: &str, layout: KvLayout, precision: Precision) -> Llama<CpuBackend> {
    let config = config(name);
    let file = WeightFile::open(fixture(name).join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(CpuBackend, config, &weights, layout, precision).unwrap()
}

/// (input ids, 16 greedy tokens, logits [42 × 96]) from transformers.
fn reference(name: &str) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let json = std::fs::read_to_string(fixture(&format!("{name}_ref.json"))).unwrap();
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    let ids = |key: &str| -> Vec<u32> { serde_json::from_value(json[key].clone()).unwrap() };
    let file = WeightFile::open(fixture(&format!("{name}_ref.safetensors"))).unwrap();
    let logits = load_f32(&file, &DequantRegistry::with_defaults(), "logits").unwrap();
    (ids("input_ids"), ids("greedy_16"), logits)
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn chunk<'a>(tokens: &'a [u32], pos: usize, pages: &'a [u32], slot: usize) -> SeqChunk<'a> {
    SeqChunk {
        tokens,
        pos,
        pages,
        near: None,
        slot,
        media: None,
        prompt_len: 0,
        outs: 1,
    }
}

#[test]
fn the_fixtures_have_every_part_of_the_design() {
    let c = config("tiny_qwen4_moe");
    assert_eq!(c.architecture, Architecture::Qwen4);
    let hyper = c.hyper.unwrap();
    assert_eq!(
        (hyper.streams, hyper.rank, c.streams().values()),
        (4, 8, 128)
    );
    let index = c.index.unwrap();
    assert_eq!((index.heads, index.dim, index.rotary), (2, 16, 8));
    assert_eq!((index.block, index.budget), (4, 12));
    let [ngrams] = &c.ngrams[..] else {
        panic!("one layer has n-grams")
    };
    assert_eq!((ngrams.layer, ngrams.eos, ngrams.sizes.len()), (1, 2, 4));
    assert_eq!(ngrams.sizes, [61, 67, 71, 73]);
    assert!(c.delta_net.unwrap().sigmoid_gate && c.moe.is_some() && c.recurrent());
    let dense = config("tiny_qwen4");
    assert!(dense.moe.is_none() && dense.ngrams.is_empty());
    assert_eq!(dense.hyper.unwrap().streams, 2);
    assert!(!dense.delta_net.unwrap().sigmoid_gate);
    let next = config("tiny_qwen3_next");
    assert_eq!(next.architecture, Architecture::Qwen35);
    assert_eq!((next.layer_kinds, next.rotary_dim), (c.layer_kinds, 8));
    assert!(next.hyper.is_none() && next.index.is_none() && next.moe.is_some());
}

#[test]
fn logits_match_transformers_at_every_position() {
    for name in MODELS {
        let (input, _, logits) = reference(name);
        let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), Precision::default());
        let mut worst = 0.0f32;
        for (pos, &token) in input.iter().enumerate() {
            let got = model.forward(token, pos).unwrap();
            let diff = max_difference(got, &logits[pos * VOCAB..(pos + 1) * VOCAB]);
            assert!(diff < tolerance(name), "{name}, position {pos}: {diff}");
            worst = worst.max(diff);
        }
        println!("{name}: logits within {worst:.1e} of transformers'");
        // Texts too short to be picked from go through plain attention.
        let Some(index) = config(name).index else {
            continue;
        };
        let short = index.budget;
        let mut model = tiny(name, KvLayout::for_batch(1, short, 4), Precision::default());
        for (pos, &token) in input[..short].iter().enumerate() {
            let got = model.forward(token, pos).unwrap();
            let diff = max_difference(got, &logits[pos * VOCAB..(pos + 1) * VOCAB]);
            assert!(
                diff < tolerance(name),
                "{name}, short, position {pos}: {diff}"
            );
        }
    }
}

#[test]
fn greedy_generation_matches_transformers_twice_over() {
    for name in MODELS {
        let (input, greedy, _) = reference(name);
        let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), Precision::default());
        for _ in 0..2 {
            assert_eq!(generate(&mut model, &input, 16, &[]).unwrap(), greedy);
        }
    }
}

/// Weights read a layer at a time from the file, whose n-gram table stays in
/// it, give the same as all in memory.
#[test]
fn a_model_read_from_its_file_as_it_loads_is_the_same() {
    let name = "tiny_qwen4_moe";
    let (input, greedy, _) = reference(name);
    let (config, registry) = (config(name), DequantRegistry::with_defaults());
    let mut model = {
        let file = WeightFile::open(fixture(name).join("model.safetensors")).unwrap();
        let weights = LazyLlamaWeights::new(&file, &registry, &config);
        let layout = KvLayout::for_batch(1, 64, 4);
        Llama::new(CpuBackend, config.clone(), &weights, layout).unwrap()
    };
    assert_eq!(generate(&mut model, &input, 16, &[]).unwrap(), greedy);
}

#[test]
fn a_prompt_read_in_one_chunk_or_several_gives_the_same_logits() {
    for name in MODELS {
        let (input, _, logits) = reference(name);
        let n = input.len();
        let pages: Vec<u32> = (0..11).rev().collect();
        let last = &logits[(n - 1) * VOCAB..n * VOCAB];
        let mut model = tiny(name, KvLayout::for_batch(2, 64, 4), Precision::default());
        let whole = model
            .step_logits(&[chunk(&input, 0, &pages, 1)])
            .unwrap()
            .to_vec();
        assert!(max_difference(&whole, last) < tolerance(name), "{name}");
        // Cuts within a block, an n-gram, and right after an end of text.
        for (start, end) in [(0, 5), (5, 17), (17, 18), (18, 40), (40, n)] {
            let got = model
                .step_logits(&[chunk(&input[start..end], start, &pages, 0)])
                .unwrap();
            let want = &logits[(end - 1) * VOCAB..end * VOCAB];
            let diff = max_difference(got, want);
            assert!(diff < tolerance(name), "{name}, {start}..{end}: {diff}");
        }
    }
}

#[test]
fn sequences_in_one_batch_keep_their_states_apart() {
    for name in MODELS {
        let (input, ..) = reference(name);
        let prompts: Vec<Vec<u32>> = vec![
            input[..30].to_vec(),
            vec![2, 4],
            input[7..29].to_vec(),
            vec![90],
            vec![7, 7, 7, 30, 61],
        ];
        let mut one = tiny(name, KvLayout::for_batch(1, 64, 4), Precision::default());
        let expected: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| generate(&mut one, p, 14, &[]).unwrap())
            .collect();
        let layout = KvLayout {
            max_tokens: 7,
            ..KvLayout::for_batch(4, 64, 4)
        };
        let mut many = tiny(name, layout, Precision::default());
        assert_eq!(
            generate_batch(&mut many, &prompts, 14, &[]).unwrap(),
            expected,
            "{name}"
        );
    }
}

#[test]
fn half_and_int8_storage_stay_close() {
    for name in MODELS {
        let (input, _, logits) = reference(name);
        let halves = Precision::all(Dtype::F16);
        let codes = Precision {
            kv_cache: Dtype::I8,
            ..halves
        };
        for precision in [halves, codes] {
            let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), precision);
            let mut worst = 0.0f32;
            for (pos, &token) in input.iter().enumerate() {
                let got = model.forward(token, pos).unwrap();
                worst = worst.max(max_difference(got, &logits[pos * VOCAB..][..VOCAB]));
            }
            println!("{name}, {:?}: within {worst:.1e}", precision.kv_cache);
            assert!(worst < 0.3, "{name}, {precision:?}: {worst}");
        }
    }
}

/// Prompts with the same start, one after another and then together: each
/// gives the tokens of a model that computes it in full, and most of what
/// they share is not computed again. The start ends within a block and an
/// n-gram.
#[test]
fn prompts_start_from_snapshots_of_the_state() {
    for name in MODELS {
        let (input, ..) = reference(name);
        let start = &input[..27];
        let prompts: Vec<Vec<u32>> = (0..6u32)
            .map(|k| {
                let own = (0..4 + 2 * k).map(|i| (i * 5 + 11 * k) % 96);
                start.iter().copied().chain(own).collect()
            })
            .collect();
        let layout = KvLayout::for_batch(4, 64, 4);
        let mut plain = tiny(name, layout, Precision::default());
        let expected: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| generate(&mut plain, p, 12, &[]).unwrap())
            .collect();
        let mut model = tiny(name, layout, Precision::default());
        let mut config = SchedulerConfig::for_model(&model);
        assert!(config.prefix_cache);
        config.states.as_mut().unwrap().min_tokens = 4;
        let mut scheduler = Scheduler::new(config);
        let mut reused = 0;
        for together in [false, true] {
            for (id, prompt) in prompts.iter().enumerate() {
                scheduler
                    .submit(Request {
                        id,
                        prompt: prompt.clone(),
                        max_new: 12,
                        stop: Vec::new(),
                        sampling: SamplingParams::default(),
                        media: None,
                    })
                    .unwrap();
                while !scheduler.is_idle() && (!together || id + 1 == prompts.len()) {
                    for event in scheduler.step(&mut model).unwrap() {
                        if let Event::Finished {
                            id,
                            tokens,
                            cached_tokens,
                            ..
                        } = event
                        {
                            assert_eq!(tokens, &expected[*id], "{name}, {id}, {together}");
                            reused += cached_tokens;
                        }
                    }
                }
            }
        }
        assert!(reused > 200, "{name}: {reused} tokens reused");
    }
}

#[test]
fn a_table_that_is_not_the_config_s_is_refused() {
    let name = "tiny_qwen4_moe";
    let json = std::fs::read_to_string(fixture(name).join("config.json")).unwrap();
    let file = WeightFile::open(fixture(name).join("model.safetensors")).unwrap();
    let load = |json: &str| {
        let config = LlamaConfig::from_json(json).unwrap();
        LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).err()
    };
    assert!(load(&json).is_none());
    let mut other: serde_json::Value = serde_json::from_str(&json).unwrap();
    other["text_config"]["seed"] = 7.into();
    let e = load(&other.to_string()).unwrap().to_string();
    assert!(e.contains("layer_multipliers"), "{e}");
    other["text_config"]["ngram_vocab_size_base"] = 90.into();
    let e = load(&other.to_string()).unwrap().to_string();
    assert!(e.contains("rows"), "{e}");
}
