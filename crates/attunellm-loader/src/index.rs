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
    /// Tensors stored in a type AttuneLLM cannot read as weights (such as an
    /// `I64` buffer of position ids): skipped, and an error only if asked
    /// for. Their type, byte range and shape, for `int_tensor`.
    unreadable: HashMap<String, (String, Range<usize>, Vec<usize>)>,
}

impl TensorIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a tensor whose bytes are `range` within a file of `file_len` bytes.
    pub fn push(
        &mut self,
        info: TensorInfo,
        range: Range<usize>,
        file_len: usize,
    ) -> Result<(), WeightError> {
        if self.by_name.contains_key(&info.name) {
            return Err(WeightError::Malformed(format!(
                "tensor `{}` appears twice",
                info.name
            )));
        }
        if range.start > range.end || range.end > file_len {
            return Err(WeightError::Malformed(format!(
                "tensor `{}` lies outside the file",
                info.name
            )));
        }
        let expected = info.format.bytes_for(info.n_values()).ok_or_else(|| {
            WeightError::Malformed(format!(
                "tensor `{}` is not a whole number of {:?} blocks",
                info.name, info.format
            ))
        })?;
        if range.len() != expected {
            return Err(WeightError::Malformed(format!(
                "tensor `{}` has {} bytes but its shape needs {expected}",
                info.name,
                range.len()
            )));
        }
        self.by_name.insert(info.name.clone(), self.infos.len());
        self.infos.push(info);
        self.ranges.push(range);
        Ok(())
    }

    pub fn infos(&self) -> &[TensorInfo] {
        &self.infos
    }

    /// Notes a tensor stored as `kind`, which AttuneLLM cannot read as
    /// weights, at `range` with `shape`.
    pub fn skip(&mut self, name: String, kind: String, range: Range<usize>, shape: Vec<usize>) {
        self.unreadable.insert(name, (kind, range, shape));
    }

    /// The names of the skipped tensors.
    pub fn skipped_names(&self) -> impl Iterator<Item = &str> {
        self.unreadable.keys().map(String::as_str)
    }

    /// A skipped tensor's type, byte range and shape.
    pub fn skipped(&self, name: &str) -> Option<(&str, Range<usize>, &[usize])> {
        self.unreadable
            .get(name)
            .map(|(kind, range, shape)| (kind.as_str(), range.clone(), shape.as_slice()))
    }

    /// The info and byte range of one tensor.
    pub fn get(&self, name: &str) -> Result<(&TensorInfo, Range<usize>), WeightError> {
        if let Some((kind, _, _)) = self.unreadable.get(name) {
            return Err(WeightError::Unsupported {
                tensor: name.to_string(),
                kind: kind.clone(),
            });
        }
        let i = *self
            .by_name
            .get(name)
            .ok_or_else(|| WeightError::NotFound(name.to_string()))?;
        Ok((&self.infos[i], self.ranges[i].clone()))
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
