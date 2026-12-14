//! Scalar decoders: one encoded number in, one `f32` out.

/// IEEE half precision (1 sign, 5 exponent, 10 mantissa bits).
pub fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// bfloat16 is the top 16 bits of an f32, so shifting left rebuilds it.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The eight magnitudes FP4 E2M1 can hold, indexed by its low 3 bits.
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];


/// FP4 E2M1: bit 3 is the sign, bits 0 to 2 index the magnitude table.
/// Bits 4 to 7 are ignored, so a caller can pass a whole byte.
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    let magnitude = E2M1_MAGNITUDES[(nibble & 0x07) as usize];
    if nibble & 0x08 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// FP8 E4M3 (the "FN" variant): 1 sign, 4 exponent, 3 mantissa bits,
/// exponent bias 7, no infinities, and only 0x7F / 0xFF are NaN.
pub fn e4m3_to_f32(byte: u8) -> f32 {
    let exponent = ((byte >> 3) & 0x0F) as i32;
    let mantissa = (byte & 0x07) as f32;
    if exponent == 0x0F && byte & 0x07 == 0x07 {
        return f32::NAN;
    }
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    };
    if byte & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// E8M0: a pure power of two, 2^(byte - 127). 0xFF is NaN.
pub fn e8m0_to_f32(byte: u8) -> f32 {
    match byte {
        0xFF => f32::NAN,
        0 => f32::from_bits(0x0040_0000),
        _ => f32::from_bits((byte as u32) << 23),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_known_values() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
    }

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
    }

    #[test]
    fn e2m1_decodes_all_sixteen_codes() {
        let expected = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (code, want) in expected.iter().enumerate() {
            assert_eq!(e2m1_to_f32(code as u8), *want, "code {code}");
        }
    }

    #[test]
    fn e2m1_ignores_the_high_nibble() {
        assert_eq!(e2m1_to_f32(0xF3), 1.5);
    }

    #[test]
    fn e4m3_known_values() {
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x40), 2.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0); // largest finite value
        assert_eq!(e4m3_to_f32(0x08), 2f32.powi(-6)); // smallest normal
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9)); // smallest subnormal
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0xB8), -1.0); // sign bit set
    }

    #[test]
    fn e4m3_nan_codes() {
        // NaN never equals itself, so check with is_nan instead of assert_eq.
        assert!(e4m3_to_f32(0x7F).is_nan());
        assert!(e4m3_to_f32(0xFF).is_nan());
    }

    #[test]
    fn e8m0_known_values() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(0), 2f32.powi(-127));
        assert!(e8m0_to_f32(255).is_nan());
    }
}
