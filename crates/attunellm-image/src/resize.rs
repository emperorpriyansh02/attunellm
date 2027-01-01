//! Resizing as torchvision does it, which prepares the pictures of every
//! model here: each new pixel is a weighted mean of the old ones under a
//! filter as wide as the picture shrinks (Pillow's), across first and then
//! down, in whole numbers, so that every value comes out as torch's. Its
//! weights have 16 bits, as many of them after the point as the largest
//! weight leaves; Pillow's have 22 there, and differ by a step now and then.

use crate::Picture;

/// How near pixels count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
}

impl Filter {
    /// Pixels on each side that count when nothing shrinks.
    fn reach(self) -> f64 {
        match self {
            Filter::Bilinear => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        if x >= self.reach() {
            return 0.0;
        }
        let sinc = |x: f64| {
            let x = x * std::f64::consts::PI;
            if x == 0.0 { 1.0 } else { x.sin() / x }
        };
        match self {
            Filter::Bilinear => 1.0 - x,
            Filter::Bicubic => {
                const A: f64 = -0.5;
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                }
            }
            Filter::Lanczos => sinc(x) * sinc(x / 3.0),
        }
    }
}

/// For each new pixel along a side the first old one that counts and their
/// weights, in units of `1 / 2^bits`.
struct Weights {
    of: Vec<(usize, Vec<i32>)>,
    bits: u32,
}

/// The weights of `from` old pixels in `to` new ones.
fn weights(from: usize, to: usize, filter: Filter) -> Weights {
    let scale = from as f64 / to as f64;
    let shrink = scale.max(1.0);
    let reach = filter.reach() * shrink;
    let of: Vec<(usize, Vec<f64>)> = (0..to)
        .map(|i| {
            let centre = (i as f64 + 0.5) * scale;
            let first = (centre - reach + 0.5).max(0.0) as usize;
            let end = ((centre + reach + 0.5) as usize).min(from);
            let raw: Vec<f64> = (first..end)
                .map(|x| filter.weight((x as f64 - centre + 0.5) / shrink))
                .collect();
            let sum: f64 = raw.iter().sum();
            let sum = if sum == 0.0 { 1.0 } else { sum };
            (first, raw.iter().map(|w| w / sum).collect())
        })
        .collect();
    let most = of.iter().flat_map(|(_, w)| w).copied().fold(0.0, f64::max);
    let fits = |bits: &u32| (0.5 + most * f64::from(1u32 << (bits + 1))) as u32 >= 1 << 15;
    let bits = (0..22).find(fits).unwrap_or(22);
    let whole = |w: &f64| {
        let w = w * f64::from(1u32 << bits);
        (if w < 0.0 { w - 0.5 } else { w + 0.5 }) as i32
    };
    let of = of.iter();
    Weights {
        of: of
            .map(|(first, w)| (*first, w.iter().map(whole).collect()))
            .collect(),
        bits,
    }
}

/// A sum of weighted pixels as a pixel.
fn pixel(sum: i32, bits: u32) -> u8 {
    (sum >> bits).clamp(0, 255) as u8
}

/// Half a pixel's step, in a sum's units.
fn half(bits: u32) -> i32 {
    (1 << bits) >> 1
}

pub(crate) fn resized(p: &Picture, wide: usize, high: usize, filter: Filter) -> Picture {
    let mut rgb = p.rgb.clone();
    if wide != p.wide {
        let Weights { of, bits } = weights(p.wide, wide, filter);
        let mut out = vec![0; wide * p.high * 3];
        for (row, out) in rgb
            .chunks_exact(p.wide * 3)
            .zip(out.chunks_exact_mut(wide * 3))
        {
            for ((first, w), to) in of.iter().zip(out.chunks_exact_mut(3)) {
                let mut sums = [half(bits); 3];
                for (w, from) in w.iter().zip(row[3 * first..].chunks_exact(3)) {
                    for (sum, &v) in sums.iter_mut().zip(from) {
                        *sum += w * i32::from(v);
                    }
                }
                to.copy_from_slice(&sums.map(|s| pixel(s, bits)));
            }
        }
        rgb = out;
    }
    if high != p.high {
        let len = wide * 3;
        let mut out = vec![0; high * len];
        let mut sums = vec![0i32; len];
        let Weights { of, bits } = weights(p.high, high, filter);
        for ((first, w), to) in of.iter().zip(out.chunks_exact_mut(len)) {
            sums.fill(half(bits));
            for (w, from) in w.iter().zip(rgb[first * len..].chunks_exact(len)) {
                for (sum, &v) in sums.iter_mut().zip(from) {
                    *sum += w * i32::from(v);
                }
            }
            to.iter_mut()
                .zip(&sums)
                .for_each(|(t, &s)| *t = pixel(s, bits));
        }
        rgb = out;
    }
    Picture { wide, high, rgb }
}
