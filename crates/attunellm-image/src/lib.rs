//! Pictures for models that see: a PNG, JPEG, WebP, GIF or BMP file to the
//! rows a vision tower reads, each a square patch's pixels. Sizes, filters
//! and values are those of the model's `preprocessor_config.json`, and every
//! pixel is what torchvision (after Pillow) makes of it: a model should see
//! pictures as it does elsewhere.

mod resize;

use std::io::Cursor;

use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
use serde_json::Value;

pub use resize::Filter;

#[derive(Debug, thiserror::Error)]
pub enum PictureError {
    #[error("not a picture this server reads (PNG, JPEG, WebP, GIF or BMP): {0}")]
    Decode(#[from] image::ImageError),
    #[error("{0}")]
    Config(String),
    #[error("a picture of {wide} by {high} pixels cannot be cut for this model")]
    Shape { wide: usize, high: usize },
}

/// Pixels on a picture's longer side, at most: more is no photo but a small
/// file that fills the memory.
const LONGEST_SIDE: u32 = 30_000;
/// Bytes a picture may take once decoded.
const MOST_BYTES: u64 = 1 << 30;

/// A picture's pixels, row by row, red, green and blue together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub wide: usize,
    pub high: usize,
    pub rgb: Vec<u8>,
}

impl Picture {
    /// A file's picture (the first of several), turned as its EXIF data says,
    /// without its transparency.
    pub fn decode(file: &[u8]) -> Result<Self, PictureError> {
        let mut reader = ImageReader::new(Cursor::new(file))
            .with_guessed_format()
            .map_err(image::ImageError::IoError)?;
        let mut limits = Limits::default();
        limits.max_image_width = Some(LONGEST_SIDE);
        limits.max_image_height = Some(LONGEST_SIDE);
        limits.max_alloc = Some(MOST_BYTES);
        reader.limits(limits);
        let mut decoder = reader.into_decoder()?;
        let orientation = decoder.orientation()?;
        let mut image = DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(orientation);
        let rgb = image.into_rgb8();
        Ok(Self {
            wide: rgb.width() as usize,
            high: rgb.height() as usize,
            rgb: rgb.into_raw(),
        })
    }

    /// The same picture of another size.
    pub fn resized(&self, wide: usize, high: usize, filter: Filter) -> Self {
        resize::resized(self, wide, high, filter)
    }
}

/// How large a model wants a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    /// A square of so many pixels a side, whatever the picture's shape.
    Square(usize),
    /// Its own shape, in at most so many patches, with sides of whole
    /// squares of `pool` × `pool` patches (Gemma 4).
    Patches { most: usize, pool: usize },
    /// Its own shape and size, unless a side has more than `side` pixels,
    /// stretched to whole squares of `step` pixels (Mistral).
    Longest { side: usize, step: usize },
    /// Its own shape, with sides of the nearest whole squares of `step` pixels,
    /// made larger below `least` pixels in all and smaller above `most` (Qwen).
    Area {
        least: usize,
        most: usize,
        step: usize,
    },
}

/// What a model makes of a picture before its tower reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PictureReader {
    pub size: Size,
    /// Pixels on a patch's side.
    pub patch: usize,
    pub filter: Filter,
    /// A value `v` of 0 to 1 becomes `(v - mean) / std`.
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// The sides Qwen gives a picture of `wide` × `high`, as its `smart_resize`.
fn area(wide: usize, high: usize, [least, most]: [usize; 2], step: usize) -> (usize, usize) {
    let (w, h, s) = (wide as f64, high as f64, step as f64);
    // Python rounds a half to the even one.
    let near = |n: f64| (n / s).round_ties_even() as usize * step;
    let (across, down) = (near(w), near(h));
    if across * down > most {
        let over = (w * h / most as f64).sqrt();
        let cut = |n: f64| ((n / over / s).floor() as usize * step).max(step);
        (cut(w), cut(h))
    } else if across * down < least {
        let under = (least as f64 / (w * h)).sqrt();
        let grown = |n: f64| (n * under / s).ceil() as usize * step;
        (grown(w), grown(h))
    } else {
        (across.max(step), down.max(step))
    }
}

/// A picture cut into patches, row by row: of each, its pixels row by row,
/// each pixel's colours together.
#[derive(Clone, Debug, PartialEq)]
pub struct Patches {
    pub wide: usize,
    pub high: usize,
    pub values: Vec<f32>,
}

impl PictureReader {
    /// From a `preprocessor_config.json` (or the `image_processor` of a
    /// `processor_config.json`), for patches of `patch` pixels a side.
    pub fn from_json(text: &str, patch: usize) -> Result<Self, PictureError> {
        let config = |e: String| PictureError::Config(e);
        let mut v: Value = serde_json::from_str(text).map_err(|e| config(e.to_string()))?;
        if v["image_processor"].is_object() {
            v = v["image_processor"].take();
        }
        let filter = match v["resample"].as_u64() {
            Some(1) => Filter::Lanczos,
            Some(2) => Filter::Bilinear,
            None | Some(3) => Filter::Bicubic,
            Some(other) => return Err(config(format!("resample {other} is not supported"))),
        };
        if v["do_pan_and_scan"] == true {
            return Err(config("do_pan_and_scan is not supported".to_string()));
        }
        let three = |key: &str| -> Result<[f32; 3], PictureError> {
            if v["do_normalize"] == false || v[key].is_null() {
                return Ok([0.5; 3]);
            }
            let list = v[key].as_array().into_iter().flatten();
            let list: Vec<f32> = list.filter_map(|x| x.as_f64()).map(|x| x as f32).collect();
            list.try_into()
                .map_err(|_| config(format!("{key} is not three numbers")))
        };
        let size = match v["max_soft_tokens"].as_u64() {
            Some(tokens) => {
                let pool = v["pooling_kernel_size"].as_u64().unwrap_or(3) as usize;
                Size::Patches {
                    most: tokens as usize * pool * pool,
                    pool,
                }
            }
            None => {
                let side = |key: &str| v["size"][key].as_u64().map(|n| n as usize);
                match (side("height"), side("width")) {
                    (Some(h), Some(w)) if h == w => Size::Square(h),
                    (None, None) if side("longest_edge").is_some() => Size::Longest {
                        side: side("longest_edge").unwrap_or_default(),
                        step: patch,
                    },
                    _ => return Err(config(format!("a picture size of {}", v["size"]))),
                }
            }
        };
        Ok(Self {
            size,
            patch,
            filter,
            mean: three("image_mean")?,
            std: three("image_std")?,
        })
    }

    /// A file's picture as the patches of its tower.
    pub fn read(&self, file: &[u8]) -> Result<Patches, PictureError> {
        self.cut(&Picture::decode(file)?)
    }

    /// The picture as patches.
    pub fn cut(&self, picture: &Picture) -> Result<Patches, PictureError> {
        let (wide, high) = (picture.wide, picture.high);
        let fit = match self.size {
            Size::Square(side) => Some((side, side)),
            Size::Patches { most, pool } => self.fit(wide, high, most, pool),
            Size::Longest { side, step } => {
                let over = (high as f64 / side as f64).max(wide as f64 / side as f64);
                let whole = |n: usize| match over > 1.0 {
                    true => ((n as f64 / over).floor() as usize).max(1).div_ceil(step) * step,
                    false => n.div_ceil(step) * step,
                };
                Some((whole(wide), whole(high)))
            }
            Size::Area { least, most, step } => Some(area(wide, high, [least, most], step)),
        };
        let (w, h) = fit
            .filter(|_| wide > 0 && high > 0)
            .ok_or(PictureError::Shape { wide, high })?;
        let sized = picture.resized(w, h, self.filter);
        let side = self.patch;
        let (across, down) = (w / side, h / side);
        // Each of the 256 values of each colour.
        let value: Vec<[f32; 3]> = (0..256)
            .map(|v| std::array::from_fn(|c| (v as f32 / 255.0 - self.mean[c]) / self.std[c]))
            .collect();
        let mut values = Vec::with_capacity(across * down * side * side * 3);
        for top in (0..down).map(|y| y * side) {
            for left in (0..across).map(|x| x * side) {
                for y in top..top + side {
                    let from = (y * w + left) * 3;
                    let row = &sized.rgb[from..from + 3 * side];
                    values.extend((row.iter().enumerate()).map(|(i, &v)| value[v as usize][i % 3]));
                }
            }
        }
        Ok(Patches {
            wide: across,
            high: down,
            values,
        })
    }

    /// The largest size of a picture's shape in `most` patches, each side a
    /// multiple of `pool` patches.
    fn fit(&self, wide: usize, high: usize, most: usize, pool: usize) -> Option<(usize, usize)> {
        let step = pool * self.patch;
        let room = most * self.patch * self.patch;
        let factor = (room as f64 / (wide * high) as f64).sqrt();
        let down = |side: usize| (factor * side as f64 / step as f64).floor() as usize * step;
        let longest = most / (pool * pool) * step;
        let (w, h) = match (down(wide), down(high)) {
            (0, 0) => return None,
            (_, 0) => ((wide / high * step).min(longest), step),
            (0, _) => (step, (high / wide * step).min(longest)),
            fit => fit,
        };
        (w * h <= room).then_some((w, h))
    }
}
