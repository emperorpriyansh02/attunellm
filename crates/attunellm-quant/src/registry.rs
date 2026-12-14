//! Finds the dequantizer for a number format (Factory + Registry).
//! Adding a format means one new `register` call; callers never change.

use std::collections::HashMap;

use crate::dequant::{
    Bf16Dequant, Dequantize, F16Dequant, F32Dequant, Mxfp4Dequant, Nvfp4Dequant, Q4_0Dequant,
    Q8_0Dequant,
};
use crate::error::QuantError;
use crate::format::NumberFormat;

pub struct DequantRegistry {
    by_format: HashMap<NumberFormat, Box<dyn Dequantize>>,
}

impl DequantRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        todo!("step 9: empty registry")
    }

    /// A registry with every built-in dequantizer.
    pub fn with_defaults() -> Self {
        todo!("step 9: register all seven")
    }

    /// Adds a dequantizer, replacing any already registered for its format.
    pub fn register(&mut self, dequantizer: Box<dyn Dequantize>) {
        todo!("step 9: insert by format")
    }

    /// The dequantizer for `format`.
    pub fn get(&self, format: NumberFormat) -> Result<&dyn Dequantize, QuantError> {
        todo!("step 9: look up by format")
    }
}

impl Default for DequantRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_cover_every_format() {
        let registry = DequantRegistry::with_defaults();
        for format in NumberFormat::ALL {
            assert!(registry.get(format).is_ok(), "{format:?} missing");
        }
    }

    #[test]
    fn an_empty_registry_reports_unsupported() {
        let registry = DequantRegistry::new();
        assert_eq!(
            registry.get(NumberFormat::F32).err(),
            Some(QuantError::Unsupported(NumberFormat::F32))
        );
    }
}
