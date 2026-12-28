//! IEEE 754 half precision (f16) on the host: converting `f32` values to
//! the 16-bit form the device stores, and back. Rounding is to nearest, ties
//! to even, as `__float2half_rn` does on the GPU.

/// The storage type of a buffer's values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// 32-bit float.
    #[default]
    F32,
    /// 16-bit IEEE half float: half the memory and the bandwidth, about 3
    /// significant decimal digits.
    F16,
    /// Quantized weight matrices (`QuantMatrix`): for `Precision`, int8 made
    /// at load (an f16 scale for every 128 values, a quarter of f32's memory
    /// and bandwidth); a buffer of a checkpoint's AWQ, GPTQ or FP8 matrix
    /// reports it too. For the KV cache, codes with a scale for each head of
    /// each token (`kv_int8`).
    I8,
    /// The KV cache only: its values as 4-bit codes and its keys as `I8`
    /// (`cache_pair`), for the scores feel the keys' rounding most.
    I4,
}

impl Dtype {
    pub const ALL: [Dtype; 4] = [Dtype::F32, Dtype::F16, Dtype::I8, Dtype::I4];

    /// Bytes per value (for `I8` and `I4`, a code's at most, without scales).
    pub fn bytes(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::F16 => 2,
            Dtype::I8 | Dtype::I4 => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::F16 => "f16",
            Dtype::I8 => "int8",
            Dtype::I4 => "int4",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.name() == name)
    }

    /// How a KV cache of this type stores its keys and its values.
    pub fn cache_pair(self) -> (Dtype, Dtype) {
        match self {
            Dtype::I4 => (Dtype::I8, Dtype::I4),
            same => (same, same),
        }
    }

    /// Whether a KV cache of this type holds codes, its heads' keys spread.
    pub fn has_codes(self) -> bool {
        matches!(self, Dtype::I8 | Dtype::I4)
    }
}

/// How a model stores its numbers on the device. Everything is computed in
/// `f32`; only storage changes. Norm weights stay `f32` whatever this says:
/// they are small.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Precision {
    /// The weight matrices (projections, feed-forward, output layer).
    pub weights: Dtype,
    /// The KV cache.
    pub kv_cache: Dtype,
}

impl Precision {
    /// Everything stored as `dtype`.
    pub fn all(dtype: Dtype) -> Self {
        Self {
            weights: dtype,
            kv_cache: dtype,
        }
    }

    /// int8 weights and an f16 KV cache.
    pub fn int8() -> Self {
        Self {
            weights: Dtype::I8,
            kv_cache: Dtype::F16,
        }
    }

    /// `f32`, or `f16` when weights and cache are both half, `int8` for
    /// int8 weights with an f16 cache, or e.g. `w:f16 kv:f32` when they
    /// differ otherwise.
    pub fn name(self) -> String {
        if self == Self::int8() {
            return "int8".to_string();
        }
        if self.weights == self.kv_cache && self.weights != Dtype::I8 {
            self.weights.name().to_string()
        } else {
            format!("w:{} kv:{}", self.weights.name(), self.kv_cache.name())
        }
    }
}

/// The f16 bit pattern nearest to `x` (ties to even). Too large gives
/// infinity; too small gives zero or a subnormal; NaN stays NaN.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        let nan = if mant != 0 {
            0x200 | (mant >> 13) as u16
        } else {
            0
        };
        return sign | 0x7c00 | nan;
    }
    // The exponent in f16's bias.
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal in f16 (or zero): shift the full significand down.
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let kept = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let up = rest > half || (rest == half && kept & 1 == 1);
        return sign | (kept + up as u32) as u16;
    }
    let kept = mant >> 13;
    let rest = mant & 0x1fff;
    let mut h = sign as u32 | ((e as u32) << 10) | kept;
    // A carry out of the significand correctly bumps the exponent (and
    // reaches infinity past the largest finite value).
    if rest > 0x1000 || (rest == 0x1000 && kept & 1 == 1) {
        h += 1;
    }
    h as u16
}

/// The value of an f16 bit pattern.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if mant == 0 => sign,
        0 => {
            // Subnormal: normalise into an f32 exponent.
            let (mut e, mut m) = (127 - 15 + 1, mant);
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mant << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}

/// `x` rounded to the nearest f16 value, as an f32: what a value stored as
/// f16 reads back as.
pub fn round_to_f16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_precision_names_itself_by_its_dtypes() {
        assert_eq!(Precision::default().name(), "f32");
        assert_eq!(Precision::all(Dtype::F16).name(), "f16");
        let mixed = Precision {
            weights: Dtype::F16,
            kv_cache: Dtype::F32,
        };
        assert_eq!(mixed.name(), "w:f16 kv:f32");
    }

    #[test]
    fn known_values_convert_both_ways() {
        for (x, h) in [
            (0.0f32, 0x0000u16),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (0.5, 0x3800),
            (65504.0, 0x7bff),        // the largest finite f16
            (6.103_515_6e-5, 0x0400), // the smallest normal
            (5.960_464_5e-8, 0x0001), // the smallest subnormal
            (f32::INFINITY, 0x7c00),
        ] {
            assert_eq!(f32_to_f16(x), h, "{x}");
            assert_eq!(f16_to_f32(h), x, "{h:#06x}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn every_f16_value_survives_a_round_trip() {
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if x.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(x), h, "{h:#06x}");
        }
    }

    #[test]
    fn rounding_is_to_nearest_with_ties_to_even() {
        // Between 1.0 (0x3c00) and the next f16 (1 + 2^-10, 0x3c01).
        let step = 2f32.powi(-10);
        assert_eq!(f32_to_f16(1.0 + step * 0.49), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + step * 0.51), 0x3c01);
        assert_eq!(f32_to_f16(1.0 + step * 0.5), 0x3c00); // tie: to even
        assert_eq!(f32_to_f16(1.0 + step * 1.5), 0x3c02); // tie: to even
        assert_eq!(f32_to_f16(70000.0), 0x7c00); // overflow to infinity
        assert_eq!(f32_to_f16(1e-9), 0x0000); // underflow to zero
        assert!((round_to_f16(0.1) - 0.1).abs() < 1e-4);
    }

    #[test]
    fn dtypes_have_sizes_and_names() {
        assert_eq!((Dtype::F32.bytes(), Dtype::F16.bytes()), (4, 2));
        assert_eq!(Dtype::from_name("f16"), Some(Dtype::F16));
        assert_eq!(Dtype::from_name("int8"), Some(Dtype::I8));
        assert_eq!(Dtype::from_name("bf16"), None);
        assert_eq!(Precision::int8().name(), "int8");
    }
}
