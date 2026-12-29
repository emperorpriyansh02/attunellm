//! Qwen3.5's text model against Hugging Face transformers.
//!
//! `tests/fixtures/tiny_qwen35/` is a random Qwen3.5 saved by transformers
//! (`tests/fixtures/make_qwen35_fixtures.py`): 3 Gated DeltaNet layers and 1
//! gated attention layer with rotary over a quarter of the head, beside a
//! tiny vision tower the engine skips. AttuneLLM must reproduce its logits
//! and greedy tokens, and a sequence's recurrent state must not depend on
//! how its tokens are cut into chunks or what else runs in the same step.

use std::path::PathBuf;

use attunellm_core::{
    BatchLanguageModel, Event, Precision, Request, SamplingParams, Scheduler, SchedulerConfig,
    SeqChunk, generate, generate_batch, load_f32,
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

fn config() -> LlamaConfig {
    LlamaConfig::from_json(&std::fs::read_to_string(fixture("tiny_qwen35/config.json")).unwrap())
        .unwrap()
}

fn tiny(layout: KvLayout, precision: Precision) -> Llama<CpuBackend> {
    let config = config();
    let file = WeightFile::open(fixture("tiny_qwen35/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(CpuBackend, config, &weights, layout, precision).unwrap()
}

/// (input ids, 16 greedy tokens, logits [12 × 96]) from transformers.
fn reference() -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_qwen35_ref.json")).unwrap())
            .unwrap();
    let ids = |key: &str| -> Vec<u32> {
        json[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let file = WeightFile::open(fixture("tiny_qwen35_ref.safetensors")).unwrap();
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

#[test]
fn the_fixture_is_a_hybrid() {
    let c = config();
    assert_eq!(c.architecture, Architecture::Qwen35);
    assert_eq!(
        c.layer_kinds
            .iter()
            .filter(|&&k| k == LayerKind::Linear)
            .count(),
        3
    );
    assert!(c.rotary_dim < c.head_dim && c.attn_output_gate);
    let model = tiny(KvLayout::for_batch(2, 64, 4), Precision::default());
    assert!(model.recurrent());
}

#[test]
fn logits_match_transformers_at_every_position() {
    let (input, _, logits) = reference();
    let mut model = tiny(KvLayout::for_batch(1, 64, 4), Precision::default());
    for (pos, &token) in input.iter().enumerate() {
        let got = model.forward(token, pos).unwrap();
        let diff = max_difference(got, &logits[pos * VOCAB..(pos + 1) * VOCAB]);
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
        println!("f32, position {pos}: largest difference {diff:.2e}");
    }
}

#[test]
fn greedy_generation_matches_transformers_twice_over() {
    let (input, greedy, _) = reference();
    let mut model = tiny(KvLayout::for_batch(1, 64, 4), Precision::default());
    assert_eq!(generate(&mut model, &input, 16, &[]).unwrap(), greedy);
    // Starting again at position 0 starts the recurrent state afresh.
    assert_eq!(generate(&mut model, &input, 16, &[]).unwrap(), greedy);
}

#[test]
fn a_prompt_read_in_one_chunk_or_several_gives_the_same_logits() {
    let (input, _, logits) = reference();
    let n = input.len();
    let pages: Vec<u32> = (0..4).collect();
    let last = &logits[(n - 1) * VOCAB..n * VOCAB];
    let mut model = tiny(KvLayout::for_batch(2, 64, 4), Precision::default());
    let whole = model
        .step_logits(&[SeqChunk {
            tokens: &input,
            pos: 0,
            pages: &pages,
            near: None,
            slot: 1,
            media: None,
            prompt_len: 0,
            outs: 1,
        }])
        .unwrap()
        .to_vec();
    assert!(max_difference(&whole, last) < TOLERANCE);
    // 5 tokens, 4, then 3: each chunk picks up its slot's state.
    for (start, end) in [(0, 5), (5, 9), (9, n)] {
        let got = model
            .step_logits(&[SeqChunk {
                tokens: &input[start..end],
                pos: start,
                pages: &pages,
                near: None,
                slot: 0,
                media: None,
                prompt_len: 0,
                outs: 1,
            }])
            .unwrap()
            .to_vec();
        if end == n {
            assert!(max_difference(&got, last) < TOLERANCE);
        }
    }
}

#[test]
fn sequences_in_one_batch_keep_their_states_apart() {
    let prompts: Vec<Vec<u32>> = vec![
        vec![1, 5, 9, 13, 17, 21],
        vec![2, 4],
        vec![90],
        vec![7, 7, 7, 30, 61],
    ];
    let mut one = tiny(KvLayout::for_batch(1, 32, 4), Precision::default());
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| generate(&mut one, p, 10, &[]).unwrap())
        .collect();
    // Many at once, a small step budget so prompts are read in chunks
    // beside sequences that generate.
    let mut many = tiny(
        KvLayout {
            max_tokens: 4,
            ..KvLayout::for_batch(4, 32, 4)
        },
        Precision::default(),
    );
    assert_eq!(
        generate_batch(&mut many, &prompts, 10, &[]).unwrap(),
        expected
    );
}

#[test]
fn a_slot_used_twice_in_one_step_is_refused() {
    let mut model = tiny(KvLayout::for_batch(2, 32, 4), Precision::default());
    let chunk = |pages: &'static [u32]| SeqChunk {
        tokens: &[1],
        pos: 0,
        pages,
        near: None,
        slot: 0,
        media: None,
        prompt_len: 0,
        outs: 1,
    };
    assert!(model.step(&[chunk(&[0]), chunk(&[1])]).is_err());
    let beyond = SeqChunk {
        slot: 2,
        ..chunk(&[0])
    };
    assert!(model.step(&[beyond]).is_err());
}

#[test]
fn f16_storage_stays_close() {
    let (input, _, logits) = reference();
    let mut model = tiny(
        KvLayout::for_batch(1, 64, 4),
        Precision::all(attunellm_core::Dtype::F16),
    );
    for (pos, &token) in input.iter().enumerate() {
        let got = model.forward(token, pos).unwrap();
        let diff = max_difference(got, &logits[pos * VOCAB..(pos + 1) * VOCAB]);
        assert!(diff < 0.1, "position {pos}: largest difference {diff}");
        println!("f16, position {pos}: largest difference {diff:.2e}");
    }
}

/// Prompts of a conversation and of others with the same start, one after
/// another and then together: the tokens are those of a model that computes
/// every prompt in full, and most of what they share is not computed again.
#[test]
fn prompts_start_from_snapshots_of_the_recurrent_state() {
    let start: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 96).collect();
    let prompts: Vec<Vec<u32>> = (0..6u32)
        .map(|k| {
            let own = (0..4 + 2 * k).map(|i| (i * 5 + 11 * k) % 96);
            start.iter().copied().chain(own).collect()
        })
        .collect();
    let layout = KvLayout::for_batch(4, 64, 4);
    let mut plain = tiny(layout, Precision::default());
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| generate(&mut plain, p, 12, &[]).unwrap())
        .collect();
    let mut model = tiny(layout, Precision::default());
    let mut config = SchedulerConfig::for_model(&model);
    assert!(config.prefix_cache);
    config.states.as_mut().unwrap().min_tokens = 4;
    let mut scheduler = Scheduler::new(config);
    for together in [false, true] {
        let mut got = vec![(Vec::new(), 0); prompts.len()];
        for (id, prompt) in prompts.iter().enumerate() {
            let request = Request {
                id,
                prompt: prompt.clone(),
                max_new: 12,
                stop: Vec::new(),
                sampling: SamplingParams::default(),
                media: None,
            };
            scheduler.submit(request).unwrap();
            while !scheduler.is_idle() && (!together || id + 1 == prompts.len()) {
                for event in scheduler.step(&mut model).unwrap() {
                    if let Event::Finished {
                        id,
                        tokens,
                        cached_tokens,
                        ..
                    } = event
                    {
                        got[*id] = (tokens.clone(), *cached_tokens);
                    }
                }
            }
        }
        for (k, (tokens, cached)) in got.iter().enumerate() {
            assert_eq!(tokens, &expected[k], "prompt {k}, together {together}");
            // The third is the first to find a state where they part.
            let least = if k >= 2 || together { 20 } else { 0 };
            assert!(*cached >= least, "prompt {k}: {cached} cached");
        }
    }
}
