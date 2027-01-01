//! Gemma 4's assistants on the GPU: transformers' drafts for the tiny ones
//! (attunellm-model's tests/assisted/mod.rs).
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

#[path = "../../attunellm-model/tests/assisted/mod.rs"]
mod assisted;

use assisted::{KINDS, ask, chunk, drafts_right, layout, reference, tiny};
use attunellm_core::{AttentionKernel, AttentionPlan, Dtype, Precision};
use attunellm_cuda::CudaBackend;

#[test]
#[ignore = "needs a CUDA GPU"]
fn drafts_on_the_gpu_are_transformers() {
    for kind in KINDS {
        for kernel in AttentionKernel::ALL {
            let gpu = CudaBackend::new().expect("a CUDA GPU");
            let mut model = tiny(gpu, kind, true, layout(), Precision::default());
            model.set_attention_plan(AttentionPlan::only(kernel));
            assert_eq!(
                drafts_right(&mut model, kind),
                (80, 80),
                "{kind}, {kernel:?}"
            );
        }
        // Rounding may turn a close guess, and then those that follow it.
        for precision in [Precision::all(Dtype::F16), Precision::int8()] {
            let gpu = CudaBackend::new().expect("a CUDA GPU");
            let mut model = tiny(gpu, kind, true, layout(), precision);
            let (right, all) = drafts_right(&mut model, kind);
            println!("{kind}, {precision:?}: {right} of {all}");
            assert!(
                right * 4 > all * 3,
                "{kind}, {precision:?}: {right} of {all}"
            );
        }
    }
}

/// Two sequences at different places, and recorded decode steps.
#[test]
#[ignore = "needs a CUDA GPU"]
fn sequences_draft_side_by_side_on_the_gpu() {
    for kind in KINDS {
        let (text, want) = reference(kind);
        let gpu = CudaBackend::new().expect("a CUDA GPU");
        let mut model = tiny(gpu, kind, true, layout(), Precision::default());
        let mut out = Vec::new();
        model
            .step(&[chunk(&text, 0, 9, 0), chunk(&text, 0, 4, 1)])
            .unwrap();
        for t in 0..8 {
            let (a, b) = (9 + t, 4 + t);
            model
                .step(&[chunk(&text, a, a + 1, 0), chunk(&text, b, b + 1, 1)])
                .unwrap();
            let asks = [ask(&text, 0, a, a + 1, 0), ask(&text, 1, b, b + 1, 1)];
            model.draft(&asks, &mut out).unwrap();
            assert_eq!(out, [&want[a][..], &want[b]].concat(), "{kind}, step {t}");
        }
    }
}
