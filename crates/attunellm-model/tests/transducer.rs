//! Parakeet transducers (TDT and RNN-T) against transformers' generate on
//! tiny random models (make_transducer_fixtures.py): the same pieces for two
//! clips, each alone and both together.

use std::path::PathBuf;

use attunellm_core::{Dtype, Precision, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Transducer, TransducerConfig, TransducerWeights};
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn check(kind: &str) {
    let dir = fixture(&format!("tiny_parakeet_{kind}"));
    let c = TransducerConfig::from_json(
        &std::fs::read_to_string(dir.join("config.json")).unwrap(),
        std::fs::read_to_string(dir.join("generation_config.json"))
            .ok()
            .as_deref(),
    )
    .unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let w = TransducerWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let mut m = Transducer::new(CpuBackend, c, &w, Precision::all(Dtype::F32), 300, 64, 4).unwrap();
    let reference = WeightFile::open(fixture("tiny_transducer_ref.safetensors")).unwrap();
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("tiny_transducer_ref.json")).unwrap(),
    )
    .unwrap();
    let features: Vec<Vec<f32>> = ["a", "b"]
        .iter()
        .map(|k| {
            load_f32(
                &reference,
                &DequantRegistry::with_defaults(),
                &format!("features_{k}"),
            )
            .unwrap()
        })
        .collect();
    let real: Vec<usize> = ["a", "b"]
        .iter()
        .map(|k| json[k]["real"].as_u64().unwrap() as usize)
        .collect();
    let want: Vec<Vec<u32>> = ["a", "b"]
        .iter()
        .map(|k| serde_json::from_value(json[kind][k]["pieces"].clone()).unwrap())
        .collect();
    for k in 0..2 {
        let got = m.transcribe(&[(&features[k], real[k])]).unwrap();
        assert_eq!(got[0], want[k], "{kind} clip {k} alone");
    }
    let both = m
        .transcribe(&[(&features[0], real[0]), (&features[1], real[1])])
        .unwrap();
    assert_eq!(both, want, "{kind} together");
}

/// NeMo's greedy TDT (SraVaani's modeling code): at most `max_symbols`
/// steps at one frame. The reference ran it with 1, so that the rule
/// changes what is written.
#[test]
fn tdt_writes_what_nemo_writes_with_its_per_frame_limit() {
    let dir = fixture("tiny_parakeet_tdt");
    let mut c = TransducerConfig::from_json(
        &std::fs::read_to_string(dir.join("config.json")).unwrap(),
        None,
    )
    .unwrap();
    c.per_frame = true;
    c.max_symbols = 1;
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let w = TransducerWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let mut m = Transducer::new(CpuBackend, c, &w, Precision::all(Dtype::F32), 300, 64, 4).unwrap();
    let reference = WeightFile::open(fixture("tiny_transducer_ref.safetensors")).unwrap();
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("tiny_transducer_ref.json")).unwrap(),
    )
    .unwrap();
    let registry = DequantRegistry::with_defaults();
    let mut clips = Vec::new();
    let mut want = Vec::new();
    for k in ["a", "b"] {
        clips.push((
            load_f32(&reference, &registry, &format!("features_{k}")).unwrap(),
            json[k]["real"].as_u64().unwrap() as usize,
        ));
        want.push(
            serde_json::from_value::<Vec<u32>>(json["tdt"][k]["pieces_nemo"].clone()).unwrap(),
        );
    }
    let batch: Vec<(&[f32], usize)> = clips.iter().map(|(f, n)| (f.as_slice(), *n)).collect();
    assert_eq!(m.transcribe(&batch).unwrap(), want);
}

#[test]
fn tdt_writes_what_transformers_writes() {
    check("tdt");
}

#[test]
fn rnnt_writes_what_transformers_writes() {
    check("rnnt");
}

/// Without biases on the attention, feed-forward and convolution layers, and
/// without scaling the input (as parakeet-tdt-0.6b-v3).
#[test]
fn tdt_without_biases_writes_what_transformers_writes() {
    check("tdt_nobias");
}
