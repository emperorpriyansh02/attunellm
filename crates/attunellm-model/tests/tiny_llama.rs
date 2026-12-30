//! The forward pass against Hugging Face transformers.
//!
//! `tests/fixtures/tiny_llama/` is a 2-layer random Llama saved by
//! transformers; `tiny_llama_ref.*` holds its logits, final hidden states and
//! greedy tokens for a fixed input, computed by transformers in float32
//! (see `tests/fixtures/make_fixtures.py`). AttuneLLM must reproduce them.

use std::path::PathBuf;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Drafts, Dtype, Event, Precision, Request, SamplingParams,
    Scheduler, SchedulerConfig, SeqChunk, generate, generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights, ModelError};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn tiny(max_context: usize) -> Llama<CpuBackend> {
    tiny_with(KvLayout::for_batch(1, max_context, 4))
}

fn tiny_with(layout: KvLayout) -> Llama<CpuBackend> {
    tiny_as(layout, Precision::default())
}

fn tiny_as(layout: KvLayout, precision: Precision) -> Llama<CpuBackend> {
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_llama/config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture("tiny_llama/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(CpuBackend, config, &weights, layout, precision).unwrap()
}

struct Reference {
    input_ids: Vec<u32>,
    greedy: Vec<u32>,
    logits: Vec<f32>, // [8, 96]
    hidden: Vec<f32>, // [3, 8, 32]: embeddings, after layer 0, after the final norm
}

fn reference() -> Reference {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_llama_ref.json")).unwrap())
            .unwrap();
    let ids = |key: &str| -> Vec<u32> {
        json[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let file = WeightFile::open(fixture("tiny_llama_ref.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    Reference {
        input_ids: ids("input_ids"),
        greedy: ids("greedy_16"),
        logits: load_f32(&file, &registry, "logits").unwrap(),
        hidden: load_f32(&file, &registry, "hidden_states").unwrap(),
    }
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn logits_match_transformers_at_every_position() {
    let r = reference();
    let mut model = tiny(64);
    for (pos, &token) in r.input_ids.iter().enumerate() {
        let logits = model.forward(token, pos).unwrap();
        let expected = &r.logits[pos * 96..(pos + 1) * 96];
        let diff = max_difference(logits, expected);
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
}

#[test]
fn final_hidden_state_matches_transformers() {
    let r = reference();
    let mut model = tiny(64);
    for (pos, &token) in r.input_ids.iter().enumerate() {
        model.forward(token, pos).unwrap();
        let expected = &r.hidden[(2 * 8 + pos) * 32..(2 * 8 + pos + 1) * 32];
        let diff = max_difference(&model.final_hidden().unwrap(), expected);
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
}

#[test]
fn greedy_generation_matches_transformers() {
    let r = reference();
    let mut model = tiny(64);
    assert_eq!(
        generate(&mut model, &r.input_ids, 16, &[]).unwrap(),
        r.greedy
    );
}

#[test]
fn positions_must_come_in_order() {
    let mut model = tiny(64);
    model.forward(1, 0).unwrap();
    assert!(matches!(
        model.forward(5, 2),
        Err(ModelError::OutOfOrder {
            pos: 2,
            expected: 1
        })
    ));
}

#[test]
fn a_token_outside_the_vocabulary_is_an_error() {
    let mut model = tiny(64);
    assert!(matches!(
        model.forward(96, 0),
        Err(ModelError::TokenOutOfRange {
            token: 96,
            vocab: 96
        })
    ));
}

#[test]
fn the_context_limit_is_enforced() {
    let mut model = tiny(2);
    model.forward(1, 0).unwrap();
    model.forward(2, 1).unwrap();
    assert!(matches!(
        model.forward(3, 2),
        Err(ModelError::ContextFull { max: 2 })
    ));
}

/// Every sequence's logits at every position of its prompt, one at a time.
fn solo_logits(prompt: &[u32]) -> Vec<Vec<f32>> {
    let mut model = tiny(64);
    prompt
        .iter()
        .enumerate()
        .map(|(pos, &t)| model.forward(t, pos).unwrap().to_vec())
        .collect()
}

#[test]
fn a_batch_gives_each_sequence_its_own_logits() {
    // Three sequences of different lengths, their pages scattered through
    // the pool, fed together one position per step.
    let prompts: [&[u32]; 3] = [
        &[1, 5, 9, 13, 17, 21, 25, 29, 33, 37],
        &[2, 4, 6],
        &[90, 80, 70, 60, 50, 40],
    ];
    let pages: [&[u32]; 3] = [&[7, 2, 11], &[0], &[5, 9]];
    let expected: Vec<_> = prompts.iter().map(|p| solo_logits(p)).collect();
    let mut model = tiny_with(KvLayout {
        page_size: 4,
        pages: 12,
        max_batch: 3,
        max_tokens: 3,
        max_context: 64,
        host_bytes: 0,
        near_pages: None,
        fit: None,
    });
    for pos in 0..10 {
        let live: Vec<usize> = (0..3).filter(|&s| pos < prompts[s].len()).collect();
        let batch: Vec<SeqChunk> = live
            .iter()
            .map(|&s| SeqChunk {
                tokens: &prompts[s][pos..pos + 1],
                pos,
                pages: pages[s],
                near: None,
                slot: s,
                media: None,
                prompt_len: 0,
                outs: 1,
            })
            .collect();
        let logits = model.step_logits(&batch).unwrap();
        for (row, &s) in live.iter().enumerate() {
            let diff = max_difference(&logits[row * 96..(row + 1) * 96], &expected[s][pos]);
            assert!(diff < TOLERANCE, "sequence {s} position {pos}: {diff}");
        }
    }
}

#[test]
fn a_greedy_step_returns_each_sequences_best_token() {
    let r = reference();
    let mut model = tiny_with(KvLayout::for_batch(2, 64, 4));
    let pages: [&[u32]; 2] = [&[0, 1], &[2, 3]];
    let mut next = Vec::new();
    for pos in 0..r.input_ids.len() {
        let batch: Vec<SeqChunk> = pages
            .iter()
            .enumerate()
            .map(|(slot, p)| SeqChunk {
                tokens: &r.input_ids[pos..pos + 1],
                pos,
                pages: p,
                near: None,
                slot,
                media: None,
                prompt_len: 0,
                outs: 1,
            })
            .collect();
        next = model.step(&batch).unwrap().to_vec();
    }
    assert_eq!(next, vec![r.greedy[0]; 2]);
}

#[test]
fn batched_generation_matches_one_at_a_time() {
    let prompts: Vec<Vec<u32>> = vec![
        vec![1, 5, 9, 13],
        vec![2, 4, 6, 8, 10, 12, 14],
        vec![90],
        vec![33, 44, 55],
        vec![7, 7, 7, 7, 7],
    ];
    let mut solo = tiny(64);
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| generate(&mut solo, p, 12, &[]).unwrap())
        .collect();
    // Room for two sequences at a time: the rest wait for a free slot.
    let mut model = tiny_with(KvLayout::for_batch(2, 32, 4));
    assert_eq!(
        generate_batch(&mut model, &prompts, 12, &[]).unwrap(),
        expected
    );
}

#[test]
fn a_prompt_read_in_chunks_gives_the_logits_of_one_token_at_a_time() {
    // The 8 reference tokens as one chunk, and as chunks of 3 and 5: each
    // chunk's logits are those transformers gives at its last position.
    let r = reference();
    let expected = |pos: usize| &r.logits[pos * 96..(pos + 1) * 96];
    let mut model = tiny_with(KvLayout::for_batch(1, 64, 4));
    let pages: &[u32] = &[0, 1];
    let whole = model
        .step_logits(&[SeqChunk {
            tokens: &r.input_ids,
            pos: 0,
            pages,
            near: None,
            slot: 0,
            media: None,
            prompt_len: 0,
            outs: 1,
        }])
        .unwrap();
    assert!(max_difference(whole, expected(7)) < TOLERANCE);

    let mut model = tiny_with(KvLayout::for_batch(1, 64, 4));
    for (start, end) in [(0, 3), (3, 8)] {
        let logits = model
            .step_logits(&[SeqChunk {
                tokens: &r.input_ids[start..end],
                pos: start,
                pages,
                near: None,
                slot: 0,
                media: None,
                prompt_len: 0,
                outs: 1,
            }])
            .unwrap();
        let diff = max_difference(logits, expected(end - 1));
        assert!(diff < TOLERANCE, "chunk {start}..{end}: {diff}");
    }
}

#[test]
fn prompt_chunks_and_generating_sequences_share_a_step() {
    // Sequences A and C have 5 and 3 tokens in the cache and feed their next;
    // sequence B reads its whole 7-token prompt; each gets the logits it gets
    // alone. With a kernel of tiles for prompts, A and C run the kernel for
    // decoding where they come first, and tiles of one row where they do not.
    let a: &[u32] = &[1, 5, 9, 13, 17, 21];
    let b: &[u32] = &[2, 4, 6, 8, 10, 12, 14];
    let c: &[u32] = &[3, 6, 9, 12];
    let pages: [&[u32]; 3] = [&[3, 0], &[5, 1], &[2]];
    let chunk = |tokens, pos, slot: usize| SeqChunk {
        tokens,
        pos,
        pages: pages[slot],
        near: None,
        slot,
        media: None,
        prompt_len: 0,
        outs: 1,
    };
    let mut plans = vec![AttentionPlan::default()];
    for prefill in [AttentionKernel::Tiled, AttentionKernel::TensorPrefill] {
        plans.push(AttentionPlan::only(prefill));
        plans.push(AttentionPlan {
            decode: AttentionKernel::Grouped,
            decode_one: AttentionKernel::Reference,
            decode_long: AttentionKernel::Reference,
            prefill,
        });
    }
    for plan in plans {
        let mut model = tiny_with(KvLayout::for_batch(3, 32, 4));
        model.set_attention_plan(plan);
        model
            .step(&[chunk(&a[..5], 0, 0), chunk(&c[..3], 0, 2)])
            .unwrap();
        let next = |s| match s {
            0 => (chunk(&a[5..], 5, 0), solo_logits(a)[5].clone()),
            1 => (chunk(b, 0, 1), solo_logits(b)[6].clone()),
            _ => (chunk(&c[3..], 3, 2), solo_logits(c)[3].clone()),
        };
        for order in [[0, 2, 1], [0, 1, 2], [1, 2, 0]] {
            let (chunks, want): (Vec<_>, Vec<_>) = order.map(next).into_iter().unzip();
            let logits = model.step_logits(&chunks).unwrap();
            for ((s, got), want) in order.iter().zip(logits.chunks_exact(96)).zip(want) {
                let diff = max_difference(got, &want);
                assert!(
                    diff < TOLERANCE,
                    "sequence {s} of {order:?}, {plan:?}: {diff}"
                );
            }
        }
    }
}

/// Short chunks run a row at a time, longer ones as tiles: the logits are the
/// same wherever the line is drawn, beside a prompt or not.
#[test]
fn short_chunks_run_as_rows_or_tiles_with_the_same_logits() {
    let texts: [&[u32]; 3] = [
        &[1, 5, 9, 13, 17, 21, 2],
        &[3, 6, 9, 12, 7],
        &[2, 4, 6, 8, 10, 12, 14],
    ];
    let pages: [&[u32]; 3] = [&[3, 0], &[5, 1], &[2, 4]];
    let solo = texts.map(solo_logits);
    let chunk = |s: usize, from: usize, outs: usize| SeqChunk {
        tokens: &texts[s][from..],
        pos: from,
        pages: pages[s],
        near: None,
        slot: s,
        media: None,
        prompt_len: 0,
        outs,
    };
    for prefill in [AttentionKernel::Tiled, AttentionKernel::TensorPrefill] {
        for short in [1, 2, 3, 7] {
            for with_prompt in [false, true] {
                let mut model = tiny_with(KvLayout::for_batch(6, 32, 4));
                model.set_attention_plan(AttentionPlan {
                    decode: AttentionKernel::Grouped,
                    decode_one: AttentionKernel::Reference,
                    decode_long: AttentionKernel::Reference,
                    prefill,
                });
                model.set_short_chunk(short);
                for s in 0..2 {
                    let whole = chunk(s, 0, 1);
                    model
                        .step(&[SeqChunk {
                            tokens: &whole.tokens[..3],
                            ..whole
                        }])
                        .unwrap();
                }
                // Two tokens of the second text, four of the first.
                let mut chunks = vec![chunk(1, 3, 2), chunk(0, 3, 3)];
                let mut want = vec![&solo[1][3], &solo[1][4]];
                want.extend(&solo[0][4..]);
                if with_prompt {
                    chunks.push(chunk(2, 0, 1));
                    want.push(&solo[2][6]);
                }
                let logits = model.step_logits(&chunks).unwrap();
                assert_eq!(logits.len(), want.len() * 96);
                for (k, (got, want)) in logits.chunks_exact(96).zip(want).enumerate() {
                    let diff = max_difference(got, want);
                    assert!(
                        diff < TOLERANCE,
                        "row {k}, {prefill:?}, {short} short, prompt {with_prompt}: {diff}"
                    );
                }
            }
        }
    }
}

/// Chunks with a draft at their end: the logits after each drafted token are
/// those of feeding them one at a time, also when the tokens before were a
/// draft that failed, written over in the cache.
#[test]
fn a_draft_gets_logits_after_each_of_its_tokens() {
    let text: Vec<u32> = (0..14).map(|i| (i * 13 + 5) % 96).collect();
    let expected = solo_logits(&text);
    let mut model = tiny_with(KvLayout {
        max_tokens: 24,
        ..KvLayout::for_batch(8, 32, 4)
    });
    let chunk = |tokens, pos, slot: usize, outs| SeqChunk {
        tokens,
        pos,
        pages: [&[3, 1, 6, 2], &[0, 4, 5, 7]][slot],
        near: None,
        slot,
        media: None,
        prompt_len: 0,
        outs,
    };
    model.step(&[chunk(&text[..5], 0, 0, 1)]).unwrap();
    let wrong = [text[5], 90, 91, 92, 93];
    model.step(&[chunk(&wrong, 5, 0, 5)]).unwrap();
    // One draft of 4 beside a prompt that wants its last row alone.
    let chunks = [chunk(&text[6..11], 6, 0, 5), chunk(&text[..9], 0, 1, 1)];
    let got = model.step_logits(&chunks).unwrap().to_vec();
    let rows: Vec<&[f32]> = got.chunks_exact(96).collect();
    assert_eq!(rows.len(), 6);
    for (row, at) in rows.iter().zip([6, 7, 8, 9, 10, 8]) {
        let diff = max_difference(row, &expected[at]);
        assert!(diff < TOLERANCE, "after token {at}: {diff}");
    }
    for outs in [0, 6] {
        let refused = model.step(&[chunk(&text[6..11], 6, 0, outs)]);
        assert!(matches!(refused, Err(ModelError::Batch(_))), "{outs}");
    }
    let nine = [chunk(&text[..8], 0, 0, 8), chunk(&text[..8], 0, 1, 1)];
    assert!(matches!(model.step(&nine), Err(ModelError::Batch(_))));
}

#[test]
fn drafts_leave_the_models_answers_as_they_are() {
    let requests = || {
        (0..4u32).map(|i| Request {
            id: i as usize,
            prompt: (0..6 + i).map(|j| (i * 31 + j * 7) % 96).collect(),
            max_new: 48,
            stop: vec![],
            sampling: SamplingParams {
                temperature: [0.0, 0.0, 0.1, 0.0][i as usize],
                frequency_penalty: [0.0, 0.0, 0.0, 0.02][i as usize],
                // Few words to choose from, so that texts repeat themselves.
                logit_bias: (0..4).map(|k| (k * 9 + i, 30.0)).collect(),
                seed: 3,
                ..SamplingParams::default()
            },
            media: None,
        })
    };
    let run = |drafts| {
        let mut model = tiny_with(KvLayout {
            max_tokens: 32,
            ..KvLayout::for_batch(16, 64, 4)
        });
        let config = SchedulerConfig {
            drafts,
            ..SchedulerConfig::for_model(&model)
        };
        let mut s = Scheduler::new(config);
        requests().for_each(|r| s.submit(r).unwrap());
        let (mut out, mut steps) = (vec![Vec::new(); 4], 0);
        while !s.is_idle() {
            steps += 1;
            for e in s.step(&mut model).unwrap() {
                if let Event::Finished { id, tokens, .. } = e {
                    out[*id] = tokens.clone();
                }
            }
        }
        (out, steps, s.draft_stats())
    };
    let (plain, slow, _) = run(None);
    let (min_match, max) = (2, 8);
    let (got, fast, stats) = run(Some(Drafts {
        min_match,
        max,
        measure: false,
        ..Drafts::default()
    }));
    assert_eq!(got, plain);
    assert!(
        stats.right > 0 && fast < slow,
        "{fast} of {slow}, {stats:?}"
    );
}

#[test]
fn a_step_checks_its_chunks() {
    let mut model = tiny_with(KvLayout {
        page_size: 4,
        pages: 8,
        max_batch: 2,
        max_tokens: 6,
        max_context: 16,
        host_bytes: 0,
        near_pages: None,
        fit: None,
    });
    let chunk = |tokens: &'static [u32], pos, pages: &'static [u32]| SeqChunk {
        tokens,
        pos,
        pages,
        near: None,
        slot: 0,
        media: None,
        prompt_len: 0,
        outs: 1,
    };
    assert!(matches!(model.step(&[]), Err(ModelError::Batch(_))));
    let three = [chunk(&[1], 0, &[0]); 3];
    assert!(matches!(model.step(&three), Err(ModelError::Batch(_))));
    // 7 tokens in a step of at most 6.
    let long = [chunk(&[1; 7], 0, &[0, 1])];
    assert!(matches!(model.step(&long), Err(ModelError::Batch(_))));
    assert!(matches!(
        model.step(&[chunk(&[], 0, &[0])]),
        Err(ModelError::Batch(_))
    ));
    // Positions 2 to 4 reach the second page, and only one is given.
    let short = [chunk(&[1, 2, 3], 2, &[0])];
    assert!(matches!(model.step(&short), Err(ModelError::Batch(_))));
    // Page 8 is outside the pool of 8.
    let outside = [chunk(&[1], 0, &[8])];
    assert!(matches!(model.step(&outside), Err(ModelError::Backend(_))));
    // Positions 14 to 16 pass the context of 16.
    let past = [chunk(&[1, 2, 3], 14, &[0, 1, 2, 3])];
    assert!(matches!(
        model.step(&past),
        Err(ModelError::ContextFull { max: 16 })
    ));
}

#[test]
fn cached_prefix_pages_give_the_same_tokens_as_computing_them() {
    // Three prompts share their first 9 tokens (2 pages of 4 and a bit).
    // One at a time, so the second and third find the first's pages in the
    // prefix cache; the tokens must be exactly those computed from scratch.
    let shared: Vec<u32> = vec![3, 14, 15, 92, 65, 35, 89, 79, 32];
    let prompts: Vec<Vec<u32>> = [vec![38], vec![46, 26], vec![43, 38, 32, 79]]
        .into_iter()
        .map(|tail| shared.iter().copied().chain(tail).collect())
        .collect();
    let mut solo = tiny(64);
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| generate(&mut solo, p, 10, &[]).unwrap())
        .collect();
    let mut model = tiny_with(KvLayout::for_batch(1, 32, 4));
    let mut s = Scheduler::new(SchedulerConfig::for_model(&model));
    for (id, prompt) in prompts.iter().enumerate() {
        s.submit(Request {
            id,
            prompt: prompt.clone(),
            max_new: 10,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: None,
        })
        .unwrap();
    }
    let mut got = vec![(Vec::new(), 0); 3];
    while !s.is_idle() {
        for e in s.step(&mut model).unwrap() {
            if let Event::Finished {
                id,
                tokens,
                cached_tokens,
                ..
            } = e
            {
                got[*id] = (tokens.clone(), *cached_tokens);
            }
        }
    }
    // Two whole pages, then the token 32 from the first's third page,
    // copied (its next token differs).
    let cached: Vec<usize> = got.iter().map(|g| g.1).collect();
    assert_eq!(cached, vec![0, 9, 9]);
    let tokens: Vec<Vec<u32>> = got.into_iter().map(|g| g.0).collect();
    assert_eq!(tokens, expected);
}

#[test]
fn every_attention_plan_runs_and_gives_the_same_tokens() {
    // On the CPU every kernel is the reference, so this checks the plumbing:
    // the plan is used, the tiles are built and each kernel's scratch fits.
    let prompts: Vec<Vec<u32>> = vec![vec![1, 5, 9, 13, 17, 21], vec![2, 4], vec![90]];
    let mut model = tiny_with(KvLayout::for_batch(2, 32, 4));
    let expected = generate_batch(&mut model, &prompts, 8, &[]).unwrap();
    for kernel in AttentionKernel::ALL {
        let mut model = tiny_with(KvLayout::for_batch(2, 32, 4));
        model.set_attention_plan(AttentionPlan::only(kernel));
        assert_eq!(model.attention_plan(), AttentionPlan::only(kernel));
        assert_eq!(
            generate_batch(&mut model, &prompts, 8, &[]).unwrap(),
            expected,
            "{kernel:?}"
        );
    }
}

#[test]
fn f16_storage_stays_close_to_transformers() {
    // Rounding the weights and the cache to f16 moves each logit by about a
    // thousandth of its size; the arithmetic itself stays f32.
    let r = reference();
    for precision in [
        Precision::all(Dtype::F16),
        Precision {
            weights: Dtype::F16,
            kv_cache: Dtype::F32,
        },
        Precision {
            weights: Dtype::F32,
            kv_cache: Dtype::F16,
        },
    ] {
        let mut model = tiny_as(KvLayout::for_batch(1, 64, 4), precision);
        assert_eq!(model.precision(), precision);
        for (pos, &token) in r.input_ids.iter().enumerate() {
            let logits = model.forward(token, pos).unwrap();
            let expected = &r.logits[pos * 96..(pos + 1) * 96];
            let diff = max_difference(logits, expected);
            assert!(
                diff > 0.0 && diff < 2e-2,
                "{}: position {pos}: largest difference {diff}",
                precision.name()
            );
        }
    }
}

#[test]
fn backends_without_graphs_run_every_step_kernel_by_kernel() {
    let prompts: Vec<Vec<u32>> = vec![vec![1, 5, 9], vec![2, 4]];
    let mut model = tiny_with(KvLayout::for_batch(2, 32, 4));
    let expected = generate_batch(&mut model, &prompts, 8, &[]).unwrap();
    // The CPU records no graphs: the first shape seen twice turns them off.
    assert!(!model.graphs_enabled());
    assert_eq!(model.recorded_graphs(), 0);
    let mut off = tiny_with(KvLayout::for_batch(2, 32, 4));
    off.set_graphs(false);
    assert_eq!(
        generate_batch(&mut off, &prompts, 8, &[]).unwrap(),
        expected
    );
}

#[test]
fn a_step_too_big_for_the_planned_kernels_scratch_falls_back() {
    // 8 prompts of 40 tokens in one step: 320 rows, more than the reference
    // kernel's scratch is sized for (SCRATCH_ROWS), so the step runs on a
    // kernel whose scratch fits, with the same logits.
    const { assert!(8 * 40 > attunellm_model::SCRATCH_ROWS) };
    let layout = KvLayout {
        max_tokens: 320,
        ..KvLayout::for_batch(8, 64, 4)
    };
    let prompts: Vec<Vec<u32>> = (0..8u32)
        .map(|s| (0..40).map(|i| (s * 11 + i * 7) % 96).collect())
        .collect();
    let pages: Vec<Vec<u32>> = (0..8u32).map(|s| (s * 10..s * 10 + 10).collect()).collect();
    let chunks: Vec<SeqChunk> = prompts
        .iter()
        .zip(&pages)
        .enumerate()
        .map(|(slot, (p, pg))| SeqChunk {
            tokens: p,
            pos: 0,
            pages: pg,
            near: None,
            slot,
            media: None,
            prompt_len: 0,
            outs: 1,
        })
        .collect();
    let mut planned = tiny_with(layout);
    planned.set_attention_plan(AttentionPlan::only(AttentionKernel::Reference));
    let got = planned.step_logits(&chunks).unwrap().to_vec();
    let mut tiled = tiny_with(layout);
    tiled.set_attention_plan(AttentionPlan::only(AttentionKernel::Tiled));
    assert_eq!(got, tiled.step_logits(&chunks).unwrap());
}
