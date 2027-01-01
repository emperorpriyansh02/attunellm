//! The tiny models that see and hear (attunellm-model's tests/sight/mod.rs)
//! on the GPU: transformers' logits after prompts with pictures, in f32 with
//! every attention kernel that can run them, and in f16, and its answers.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

#[path = "../../attunellm-model/tests/sight/mod.rs"]
mod sight;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, DeviceBuffer, Dtype, Precision, Scheduler,
    SchedulerConfig,
};
use attunellm_cuda::CudaBackend;
use sight::{NAMES, largest_difference, open};

#[test]
#[ignore = "needs a CUDA GPU"]
fn towers_make_what_transformers_do_on_the_gpu() {
    for (dtype, tolerance) in [(Dtype::F32, 2e-3), (Dtype::F16, 0.1)] {
        for name in NAMES {
            let gpu = CudaBackend::new().expect("a CUDA GPU");
            let t = open(gpu.clone(), name, Precision::all(dtype));
            let tower = sight::tower(name);
            let mut made = tower.build(&gpu, Precision::all(dtype), 80).unwrap();
            for k in 0..t.pieces() {
                let features = t.values(&format!("piece_{k}"));
                let want = t.values(&format!("rows_{k}"));
                let rows = made.make(&gpu, &t.piece(k, 0, 0), &features).unwrap();
                let mut got = vec![0.0; rows.len()];
                gpu.download(rows, &mut got).unwrap();
                let off = largest_difference(&got[..want.len()], &want);
                assert!(off < tolerance, "{name} as {dtype:?}, {k}: {off}");
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn prompts_with_pictures_give_transformers_logits_on_the_gpu() {
    for (dtype, tolerance) in [(Dtype::F32, 1e-3), (Dtype::F16, 0.1)] {
        for name in NAMES {
            let gpu = CudaBackend::new().expect("a CUDA GPU");
            let mut t = open(gpu, name, Precision::all(dtype));
            for kernel in AttentionKernel::ALL {
                t.model.set_attention_plan(AttentionPlan::only(kernel));
                for i in 0..t.prompts() {
                    let all = t.values(&format!("logits_{i}"));
                    let want = &all[all.len() - t.model.config().vocab_size..];
                    let splits = if t.whole_prompt { 1 } else { 2 };
                    for split in [0, 2].into_iter().take(splits) {
                        let off = largest_difference(&t.logits(i, split), want);
                        assert!(
                            off < tolerance,
                            "{name} as {dtype:?} with {kernel:?}, prompt {i} from {split}: {off}"
                        );
                    }
                }
            }
            if dtype == Dtype::F32 {
                let plan = t.model.default_attention_plan();
                t.model.set_attention_plan(plan);
                let mut s = Scheduler::new(SchedulerConfig::for_model(&t.model));
                for round in 0..2 {
                    for (i, (answer, _)) in t.answers(&mut s).into_iter().enumerate() {
                        assert_eq!(answer, t.answer(i), "{name}, round {round}, prompt {i}");
                    }
                }
            }
        }
    }
}

/// The towers of a published model that `tools/real_towers.py` fetched, in 32
/// and in 16 bits, as a server has them; twice, so that the second time tells
/// the speed.
#[test]
#[ignore = "needs a CUDA GPU and ATTUNELLM_TOWER, a folder of tools/real_towers.py's"]
fn a_published_tower_makes_what_transformers_does_on_the_gpu() {
    let dir = std::path::PathBuf::from(std::env::var("ATTUNELLM_TOWER").unwrap());
    let g = CudaBackend::new().expect("a CUDA GPU");
    for (dtype, most) in [(Dtype::F32, 5e-3), (Dtype::F16, 5e-2)] {
        for round in 0..2 {
            let made = sight::published(&g, &dir, Precision::all(dtype));
            for (k, (off, size)) in made.into_iter().enumerate() {
                println!("{dtype:?}, {round}, piece {k}: off by {off:.2e} of {size:.2}");
                assert!(off < most * size, "piece {k}: {off} of {size}");
            }
        }
    }
}
