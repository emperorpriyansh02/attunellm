//! Where each tensor's bytes live in a file. Both parsers build one of these;
//! it checks every entry as it is added, so a bad file is caught at load time.

use std::collections::HashMap;
use std::ops::Range;

use attunellm_core::{TensorInfo, WeightError};

#[derive(Debug, Default)]
pub struct TensorIndex {
    infos: Vec<TensorInfo>,
    ranges: Vec<Range<usize>>,
    by_name: HashMap<String, usize>,
}

impl TensorIndex {
    pub fn new() -> Self {
        todo!("step 3: empty index")
    }

    /// Adds a tensor whose bytes are `range` within a file of `file_len` bytes.
    pub fn push(
        &mut self,
        info: TensorInfo,
        range: Range<usize>,
        file_len: usize,
    ) -> Result<(), WeightError> {
        todo!("step 3: validate and add")
    }

    pub fn infos(&self) -> &[TensorInfo] {
        todo!("step 3: all infos")
    }

    /// The info and byte range of one tensor.
    pub fn get(&self, name: &str) -> Result<(&TensorInfo, Range<usize>), WeightError> {
        todo!("step 3: look up by name")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use attunellm_quant::NumberFormat;

    fn info(name: &str, format: NumberFormat, shape: &[usize]) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            format,
            shape: shape.to_vec(),
        }
    }

    #[test]
    fn push_then_get_by_name() {
        let mut index = TensorIndex::new();
        index
            .push(info("a", NumberFormat::F32, &[2, 2]), 8..24, 100)
            .unwrap();
        index
            .push(info("b", NumberFormat::Q8_0, &[32]), 24..58, 100)
            .unwrap();
        let (b, range) = index.get("b").unwrap();
        assert_eq!(b.format, NumberFormat::Q8_0);
        assert_eq!(range, 24..58);
        assert_eq!(index.infos().len(), 2);
        assert_eq!(index.infos()[0].name, "a");
    }

    #[test]
    fn a_missing_name_is_not_found() {
        let index = TensorIndex::new();
        assert!(matches!(index.get("x"), Err(WeightError::NotFound(_))));
    }

    #[test]
    fn a_duplicate_name_is_rejected() {
        let mut index = TensorIndex::new();
        index
            .push(info("a", NumberFormat::F32, &[1]), 0..4, 100)
            .unwrap();
        let again = index.push(info("a", NumberFormat::F32, &[1]), 4..8, 100);
        assert!(matches!(again, Err(WeightError::Malformed(_))));
    }

    #[test]
    fn a_range_past_the_end_of_the_file_is_rejected() {
        let mut index = TensorIndex::new();
        let result = index.push(info("a", NumberFormat::F32, &[4]), 90..106, 100);
        assert!(matches!(result, Err(WeightError::Malformed(_))));
    }

    #[test]
    fn a_size_that_does_not_match_the_shape_is_rejected() {
        let mut index = TensorIndex::new();
        let result = index.push(info("a", NumberFormat::F32, &[4]), 0..12, 100);
        assert!(matches!(result, Err(WeightError::Malformed(_))));
    }

    #[test]
    fn a_partial_block_is_rejected() {
        let mut index = TensorIndex::new();
        let result = index.push(info("a", NumberFormat::Q8_0, &[33]), 0..34, 100);
        assert!(matches!(result, Err(WeightError::Malformed(_))));
    }
}
