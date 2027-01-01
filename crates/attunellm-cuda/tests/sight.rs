//! The tiny models that see (attunellm-model's make_gemma_vision_fixtures.py)
//! on the GPU: transformers' logits after prompts with pictures, in f32 with
//! every attention kernel that can run them, and in f16, and its answers.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

#[path = "../../attunellm-model/tests/sight/mod.rs"]
mod sight;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Dtype, Precision, Scheduler, SchedulerConfig,
};
use attunellm_cuda::CudaBackend;
use sight::{NAMES, largest_difference, open};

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
                    let want = &all[all.len() - 96..];
                    let splits = if t.sight.whole_prompt { 1 } else { 2 };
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
