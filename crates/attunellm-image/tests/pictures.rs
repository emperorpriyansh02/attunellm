//! Files, sizes and patches against Pillow's and transformers'
//! (`fixtures/make_picture_fixtures.py`).

use std::path::{Path, PathBuf};

use attunellm_core::{WeightSource, load_f32};
use attunellm_image::{Filter, Picture, PictureReader, Size};
use attunellm_loader::WeightFile;
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

struct Refs(WeightFile);

impl Refs {
    fn open() -> Self {
        Self(WeightFile::open(fixture("pictures_ref.safetensors")).unwrap())
    }

    fn values(&self, name: &str) -> Vec<f32> {
        load_f32(&self.0, &DequantRegistry::with_defaults(), name).unwrap()
    }

    fn picture(&self, name: &str) -> Picture {
        let shape = self.0.tensor_info(name).unwrap().shape.clone();
        Picture {
            wide: shape[1],
            high: shape[0],
            rgb: self.values(name).iter().map(|&v| v as u8).collect(),
        }
    }
}

/// The largest and the mean difference of two pictures' values.
fn apart(a: &Picture, b: &Picture) -> (u8, f32) {
    assert_eq!((a.wide, a.high), (b.wide, b.high));
    let all = a.rgb.iter().zip(&b.rgb).map(|(x, y)| x.abs_diff(*y));
    let sum: f32 = all.clone().map(f32::from).sum();
    (all.max().unwrap(), sum / a.rgb.len() as f32)
}

#[test]
fn files_decode_as_pillow_does() {
    let refs = Refs::open();
    for name in [
        "scene.png",
        "alpha.png",
        "grey.png",
        "palette.gif",
        "scene.bmp",
        "scene.webp",
    ] {
        let got = Picture::decode(&std::fs::read(fixture(name)).unwrap()).unwrap();
        assert_eq!(got, refs.picture(name), "{name}");
    }
    // Two JPEG decoders round their sums differently.
    for name in ["scene.jpg", "turned.jpg"] {
        let got = Picture::decode(&std::fs::read(fixture(name)).unwrap()).unwrap();
        let (most, mean) = apart(&got, &refs.picture(name));
        assert!(mean < 1.0, "{name}: {most}, {mean} on average");
    }
    assert!(Picture::decode(b"no picture").is_err());
    assert!(Picture::decode(&[]).is_err());
}

#[test]
fn sizes_are_pillow_s() {
    let refs = Refs::open();
    let scene = refs.picture("scene.png");
    for (kind, filter) in [
        ("bilinear", Filter::Bilinear),
        ("bicubic", Filter::Bicubic),
        ("lanczos", Filter::Lanczos),
    ] {
        for (wide, high) in [(16, 16), (100, 20), (61, 90), (7, 37)] {
            let want = refs.picture(&format!("{kind} {wide} {high}"));
            let (most, mean) = apart(&scene.resized(wide, high, filter), &want);
            // Pillow 13 takes the height first where that is less work;
            // torchvision, which prepares a model's pictures, never does.
            let other_way = (wide, high) == (100, 20);
            assert!(
                (most == 0 || other_way) && mean < 0.3,
                "{kind} {wide} × {high}: {most}, {mean} on average"
            );
        }
    }
}

/// Whether patches are transformers': its resizing (torch's) has weights of
/// fewer bits, which moves a few values by a step, or two where a picture
/// grows forty times.
fn same(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    let off = got.iter().zip(want).map(|(a, b)| (a - b).abs() * 127.5);
    let (most, sum) = (off.clone().fold(0.0, f32::max), off.sum::<f32>());
    let mean = sum / got.len() as f32;
    // The values to compare with are kept as f16, 0.06 of a step off.
    assert!(
        most < 2.1 && mean < 0.1,
        "{name}: {most}, {mean} on average"
    );
}

#[test]
fn patches_are_transformers() {
    let refs = Refs::open();
    let scene = refs.picture("scene.png");
    for (name, resample) in [("gemma3", 2), ("paligemma", 3)] {
        let json = format!(
            r#"{{"size": {{"height": 56, "width": 56}}, "resample": {resample},
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "do_normalize": true, "do_pan_and_scan": null}}"#
        );
        let reader = PictureReader::from_json(&json, 14).unwrap();
        assert_eq!(reader.size, Size::Square(56));
        let got = reader.cut(&scene).unwrap();
        assert_eq!((got.wide, got.high), (4, 4));
        same(name, &got.values, &refs.values(name));
    }
    let json = r#"{"image_processor": {"max_soft_tokens": 70, "pooling_kernel_size": 3,
        "resample": 3, "do_normalize": false, "image_mean": [0, 0, 0]}}"#;
    let reader = PictureReader::from_json(json, 16).unwrap();
    for (name, from) in [
        ("gemma4", "scene.png"),
        ("gemma4 long", "long"),
        ("gemma4 high", "high"),
    ] {
        let got = reader.cut(&refs.picture(from)).unwrap();
        let shape = refs.values(&format!("{name} shape"));
        assert_eq!([got.wide as f32, got.high as f32], shape[..], "{name}");
        // Every 29th patch is there to compare.
        let some = got.values.chunks_exact(3 * 16 * 16).step_by(29);
        let some: Vec<f32> = some.flatten().copied().collect();
        same(name, &some, &refs.values(name));
    }
}

#[test]
fn odd_settings_are_refused() {
    let read = |json: &str| PictureReader::from_json(json, 14);
    assert!(read(r#"{"size": {"height": 8, "width": 9}}"#).is_err());
    assert!(read(r#"{"size": {"height": 8, "width": 8}, "resample": 5}"#).is_err());
    assert!(
        read(r#"{"size": {"height": 8, "width": 8}, "image_mean": [1], "do_normalize": true}"#)
            .is_err()
    );
    assert!(read(r#"{"size": {"height": 8, "width": 8}, "do_pan_and_scan": true}"#).is_err());
}
