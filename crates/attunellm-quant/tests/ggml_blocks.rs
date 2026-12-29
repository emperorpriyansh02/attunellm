//! Every GGUF block format against llama.cpp's own decoder (gguf-py), on
//! random blocks (tests/fixtures/make_ggml_blocks.py).

use attunellm_quant::{DequantRegistry, NumberFormat};

#[test]
fn every_block_format_decodes_as_llama_cpp_does() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/ggml_blocks.json"
    );
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let registry = DequantRegistry::with_defaults();
    let formats = [
        ("Q4_0", NumberFormat::Q4_0),
        ("Q4_1", NumberFormat::Q4_1),
        ("Q5_0", NumberFormat::Q5_0),
        ("Q5_1", NumberFormat::Q5_1),
        ("Q8_0", NumberFormat::Q8_0),
        ("Q2_K", NumberFormat::Q2_K),
        ("Q3_K", NumberFormat::Q3_K),
        ("Q4_K", NumberFormat::Q4_K),
        ("Q5_K", NumberFormat::Q5_K),
        ("Q6_K", NumberFormat::Q6_K),
        ("NVFP4", NumberFormat::Nvfp4),
        ("IQ4_NL", NumberFormat::IQ4_NL),
        ("IQ4_XS", NumberFormat::IQ4_XS),
        ("IQ3_XXS", NumberFormat::IQ3_XXS),
        ("IQ3_S", NumberFormat::IQ3_S),
        ("IQ2_XXS", NumberFormat::IQ2_XXS),
        ("IQ2_XS", NumberFormat::IQ2_XS),
        ("IQ2_S", NumberFormat::IQ2_S),
    ];
    for (name, format) in formats {
        let entry = &json["formats"][name];
        let hex = entry["blocks"].as_str().unwrap();
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let want: Vec<f32> = entry["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let mut got = vec![0.0; want.len()];
        registry
            .get(format)
            .unwrap()
            .dequantize(&bytes, &mut got)
            .unwrap();
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0f32, f32::max);
        println!("{name}: {} values within {worst:.1e}", want.len());
        assert!(worst < 1e-6, "{name}: {worst}");
    }
}
