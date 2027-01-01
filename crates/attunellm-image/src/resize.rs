//! Pillow's resizing: each new pixel is a weighted mean of the old ones under
//! a filter as wide as the picture shrinks, across first and then down, in
//! whole numbers, so that every value comes out as Pillow's.

use crate::Picture;

/// How near pixels count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
}

/// Bits after the point of a weight.
const BITS: u32 = 32 - 8 - 2;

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

/// For each of `to` new pixels, the first of `from` old ones that counts and
/// their weights.
fn weights(from: usize, to: usize, filter: Filter) -> Vec<(usize, Vec<i32>)> {
    let scale = from as f64 / to as f64;
    let shrink = scale.max(1.0);
    let reach = filter.reach() * shrink;
    (0..to)
        .map(|i| {
            let centre = (i as f64 + 0.5) * scale;
            let first = (centre - reach + 0.5).max(0.0) as usize;
            let end = ((centre + reach + 0.5) as usize).min(from);
            let raw: Vec<f64> = (first..end)
                .map(|x| filter.weight((x as f64 - centre + 0.5) / shrink))
                .collect();
            let sum: f64 = raw.iter().sum();
            let whole = |w: &f64| {
                let w = if sum == 0.0 { *w } else { w / sum } * f64::from(1 << BITS);
                (if w < 0.0 { w - 0.5 } else { w + 0.5 }) as i32
            };
            (first, raw.iter().map(whole).collect())
        })
        .collect()
}

/// A sum of weighted pixels as a pixel.
fn pixel(sum: i32) -> u8 {
    (sum >> BITS).clamp(0, 255) as u8
}

pub(crate) fn resized(p: &Picture, wide: usize, high: usize, filter: Filter) -> Picture {
    const HALF: i32 = 1 << (BITS - 1);
    let mut rgb = p.rgb.clone();
    if wide != p.wide {
        let columns = weights(p.wide, wide, filter);
        let mut out = vec![0; wide * p.high * 3];
        for (row, out) in rgb
            .chunks_exact(p.wide * 3)
            .zip(out.chunks_exact_mut(wide * 3))
        {
            for ((first, w), to) in columns.iter().zip(out.chunks_exact_mut(3)) {
                let mut sums = [HALF; 3];
                for (w, from) in w.iter().zip(row[3 * first..].chunks_exact(3)) {
                    for (sum, &v) in sums.iter_mut().zip(from) {
                        *sum += w * i32::from(v);
                    }
                }
                to.copy_from_slice(&sums.map(pixel));
            }
        }
        rgb = out;
    }
    if high != p.high {
        let len = wide * 3;
        let mut out = vec![0; high * len];
        let mut sums = vec![0i32; len];
        let rows = weights(p.high, high, filter);
        for ((first, w), to) in rows.iter().zip(out.chunks_exact_mut(len)) {
            sums.fill(HALF);
            for (w, from) in w.iter().zip(rgb[first * len..].chunks_exact(len)) {
                for (sum, &v) in sums.iter_mut().zip(from) {
                    *sum += w * i32::from(v);
                }
            }
            to.iter_mut().zip(&sums).for_each(|(t, &s)| *t = pixel(s));
        }
        rgb = out;
    }
    Picture { wide, high, rgb }
}
