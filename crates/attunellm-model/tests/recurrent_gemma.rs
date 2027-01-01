//! RecurrentGemma against Hugging Face transformers: the tiny random one of
//! make_recurrentgemma_fixtures.py, whose layers are RG-LRUs but for every
//! third, which attends within a window of 8.

use std::path::PathBuf;

use attunellm_core::{
    Event, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, SeqChunk,
    generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, KvLayout, LayerKind, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const VOCAB: usize = 96;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn read(name: &str) -> String {
    std::fs::read_to_string(fixture(name)).unwrap()
}

fn model(layout: KvLayout) -> Llama<CpuBackend> {
    let c = LlamaConfig::from_json(&read("tiny_recurrentgemma/config.json")).unwrap();
    let file = WeightFile::open(fixture("tiny_recurrentgemma/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    Llama::with_precision(CpuBackend, c, &weights, layout, Precision::default()).unwrap()
}

/// The prompts, and transformers' answers to them.
fn reference() -> [Vec<Vec<u32>>; 2] {
    let json: serde_json::Value =
        serde_json::from_str(&read("tiny_recurrentgemma_ref.json")).unwrap();
    ["prompts", "greedy_12"].map(|key| serde_json::from_value(json[key].clone()).unwrap())
}

fn logits(i: usize) -> Vec<f32> {
    let file = WeightFile::open(fixture("tiny_recurrentgemma_ref.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    load_f32(&file, &registry, &format!("logits_{i}")).unwrap()
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let pairs = a.iter().zip(b);
    pairs.map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn reads_recurrent_gemma_s_config() {
    use LayerKind::{Attention, Recurrence};
    let c = LlamaConfig::from_json(&read("tiny_recurrentgemma/config.json")).unwrap();
    assert_eq!(c.architecture, Architecture::RecurrentGemma);
    let three = [Recurrence, Recurrence, Attention];
    assert_eq!(c.layer_kinds, [three, three].concat());
    let lru = c.rg_lru.unwrap();
    assert_eq!((lru.width, lru.blocks, lru.taps), (48, 2, 4));
    assert_eq!((c.intermediate_size, c.rotary_dim), (64, 8));
    assert_eq!((c.sliding_window, c.final_softcap), (Some(8), Some(3.0)));
    assert!(c.layer_biases && c.recurrent() && !c.sandwich_norms && c.zero_centered_norms);
    // √48 as a bfloat16.
    assert_eq!(c.embed_scale, Some(6.9375));
    // The published 9B's words for the same things.
    let text = r#"{"model_type": "recurrent_gemma", "vocab_size": 256000, "hidden_size": 4096,
        "intermediate_size": 24576, "num_hidden_layers": 38, "num_attention_heads": 16,
        "num_key_value_heads": 1, "head_dim": 256, "attention_window_size": 2048,
        "block_types": ["recurrent", "recurrent", "attention"], "conv1d_width": 4,
        "hidden_activation": "gelu_pytorch_tanh", "logits_soft_cap": 30.0, "lru_width": 4096,
        "partial_rotary_factor": 0.5, "rms_norm_eps": 1e-06, "rope_theta": 10000.0}"#;
    let c = LlamaConfig::from_json(text).unwrap();
    assert_eq!((c.attention_layers(), c.rotary_dim), (12, 128));
    assert_eq!(c.intermediate_size, 12_288);
    assert_eq!(c.max_position_embeddings, 8192);
    assert!(c.tie_word_embeddings && c.final_softcap == Some(30.0));
}

#[test]
fn every_position_s_logits_match_transformers() {
    let [prompts, _] = reference();
    let mut worst = 0.0f32;
    for (i, prompt) in prompts.iter().enumerate() {
        let mut m = model(KvLayout::for_batch(1, 64, 8));
        let want = logits(i);
        for (pos, &token) in prompt.iter().enumerate() {
            let got = m.forward(token, pos).unwrap();
            worst = worst.max(largest_difference(got, &want[pos * VOCAB..][..VOCAB]));
        }
    }
    println!("largest difference {worst:.2e}");
    assert!(worst < TOLERANCE, "{worst}");
}

/// A chunk takes up the state its slot has, and one at position 0 none.
#[test]
fn chunks_give_the_logits_of_the_whole_prompt() {
    let [prompts, _] = reference();
    let (prompt, all) = (&prompts[1], logits(1));
    let n = prompt.len();
    let want = &all[(n - 1) * VOCAB..];
    let pages: Vec<u32> = (0..4).collect();
    let mut m = model(KvLayout::for_batch(2, 64, 8));
    let mut read = |from: usize, to: usize, slot: usize| {
        let chunk = SeqChunk {
            tokens: &prompt[from..to],
            pos: from,
            pages: &pages,
            near: None,
            slot,
            media: None,
            prompt_len: n,
            outs: 1,
        };
        m.step_logits(&[chunk]).unwrap().to_vec()
    };
    assert!(largest_difference(&read(0, n, 1), want) < TOLERANCE);
    for cuts in [[0, 1, 2, n], [0, 9, 12, n]] {
        let last = cuts.windows(2).map(|w| read(w[0], w[1], 0)).last().unwrap();
        assert!(largest_difference(&last, want) < TOLERANCE, "{cuts:?}");
    }
}

#[test]
fn answers_are_transformers_together_and_from_snapshots() {
    let [prompts, greedy] = reference();
    let mut m = model(KvLayout::for_batch(4, 64, 8));
    assert_eq!(generate_batch(&mut m, &prompts, 12, &[]).unwrap(), greedy);
    // A prompt asked again starts from a snapshot of its state.
    let mut config = SchedulerConfig::for_model(&m);
    config.states.as_mut().unwrap().min_tokens = 8;
    let mut s = Scheduler::new(config);
    for round in 0..2 {
        let request = Request {
            id: round,
            prompt: prompts[1].clone(),
            max_new: 12,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: None,
        };
        s.submit(request).unwrap();
        let (mut answer, mut cached) = (Vec::new(), 0);
        while !s.is_idle() {
            for e in s.step(&mut m).unwrap() {
                match e {
                    Event::Token { token, .. } => answer.push(*token),
                    Event::Finished { cached_tokens, .. } => cached = *cached_tokens,
                }
            }
        }
        assert_eq!(answer, greedy[1], "round {round}");
        assert_eq!(cached > 0, round == 1, "round {round}: {cached}");
    }
}
