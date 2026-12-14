//! Contract tests: the same rules, checked against every registered format.
//! A format added later is covered without writing a new test.

use attunellm_quant::{DequantRegistry, NumberFormat, QuantError};

#[test]
fn each_dequantizer_reports_its_own_format() {
    let registry = DequantRegistry::with_defaults();
    for format in NumberFormat::ALL {
        assert_eq!(registry.get(format).unwrap().format(), format);
    }
}

#[test]
fn zero_bytes_decode_to_zeros() {
    let registry = DequantRegistry::with_defaults();
    for format in NumberFormat::ALL {
        let info = format.info();
        let src = vec![0u8; 3 * info.block_bytes];
        let mut dst = vec![1.0f32; 3 * info.block_values];
        registry
            .get(format)
            .unwrap()
            .dequantize(&src, &mut dst)
            .unwrap();
        assert!(dst.iter().all(|&v| v == 0.0), "{format:?}");
    }
}

#[test]
fn a_partial_block_is_an_error_not_a_panic() {
    let registry = DequantRegistry::with_defaults();
    for format in NumberFormat::ALL {
        let info = format.info();
        let src = vec![0u8; info.block_bytes + 1];
        let mut dst = vec![0.0f32; 2 * info.block_values];
        let result = registry.get(format).unwrap().dequantize(&src, &mut dst);
        assert!(
            matches!(result, Err(QuantError::PartialBlock { .. })),
            "{format:?}: {result:?}"
        );
    }
}
