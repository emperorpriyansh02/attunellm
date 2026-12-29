//! Finds the dequantizer for a number format (Factory + Registry).
//! Adding a format means one new `register` call; callers never change.

use std::collections::HashMap;

use crate::dequant::{
    Bf16Dequant, Dequantize, F16Dequant, F32Dequant, GgmlDequant, IQ_FORMATS, IqDequant,
    Mxfp4Dequant, Nvfp4Dequant, Q4_0Dequant, Q8_0Dequant,
};
use crate::error::QuantError;
use crate::format::NumberFormat;

pub struct DequantRegistry {
    by_format: HashMap<NumberFormat, Box<dyn Dequantize>>,
}

impl DequantRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self {
            by_format: HashMap::new(),
        }
    }

    /// A registry with every built-in dequantizer.
    pub fn with_defaults() -> Self {
        let mut registry = Self::new();
        registry.register(Box::new(F32Dequant));
        registry.register(Box::new(F16Dequant));
        registry.register(Box::new(Bf16Dequant));
        registry.register(Box::new(Q8_0Dequant));
        registry.register(Box::new(Q4_0Dequant));
        registry.register(Box::new(Mxfp4Dequant));
        registry.register(Box::new(Nvfp4Dequant));
        for format in GgmlDequant::FORMATS {
            registry.register(Box::new(GgmlDequant(format)));
        }
        for format in IQ_FORMATS {
            registry.register(Box::new(IqDequant(format)));
        }
        registry
    }

    /// Adds a dequantizer, replacing any already registered for its format.
    pub fn register(&mut self, dequantizer: Box<dyn Dequantize>) {
        self.by_format.insert(dequantizer.format(), dequantizer);
    }

    /// The dequantizer for `format`.
    pub fn get(&self, format: NumberFormat) -> Result<&dyn Dequantize, QuantError> {
        self.by_format
            .get(&format)
            .map(|dequantizer| dequantizer.as_ref())
            .ok_or(QuantError::Unsupported(format))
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
