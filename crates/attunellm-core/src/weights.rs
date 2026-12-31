//! The `WeightSource` port: anything that can list a model's tensors and hand
//! over their encoded bytes. Safetensors and GGUF files are two adapters.

use std::ops::{Deref, Range};
use std::sync::Arc;

use attunellm_quant::{DequantRegistry, NumberFormat, QuantError};

/// What the engine knows about one tensor, whatever file it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub format: NumberFormat,
    /// Row-major, outermost dimension first (PyTorch order).
    pub shape: Vec<usize>,
}

impl TensorInfo {
    /// How many values the tensor holds: the product of its dimensions.
    /// A tensor with no dimensions is a single value.
    pub fn n_values(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A tensor of a type not decoded as weights (a quantized checkpoint's
/// packed integers or 8-bit floats): its type as the file names it (`I32`,
/// `F8_E4M3`, ...), its shape and its bytes.
#[derive(Clone, Copy, Debug)]
pub struct RawTensor<'a> {
    pub kind: &'a str,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

/// What holds the bytes of a `SharedBytes`: memory, or a file mapped into it.
pub trait ByteStore: Send + Sync {
    fn bytes(&self) -> &[u8];

    /// The bytes in `range` will be read soon: a store that reads a disk may
    /// begin now, many at once, and not wait.
    fn will_need(&self, _range: Range<usize>) {}
}

impl ByteStore for Vec<u8> {
    fn bytes(&self) -> &[u8] {
        self
    }
}

/// A tensor's encoded bytes that outlive the source they came from. Of a
/// mapped file only the parts that are read take memory: a table far larger
/// than that can be looked up a row at a time.
#[derive(Clone)]
pub struct SharedBytes {
    store: Arc<dyn ByteStore>,
    range: Range<usize>,
}

impl SharedBytes {
    /// `range` of what `store` holds.
    pub fn new(store: Arc<dyn ByteStore>, range: Range<usize>) -> Result<Self, WeightError> {
        if range.start > range.end || range.end > store.bytes().len() {
            return Err(WeightError::Malformed(format!(
                "bytes {range:?} of {}",
                store.bytes().len()
            )));
        }
        Ok(Self { store, range })
    }

    /// `range` of these bytes, within them.
    pub fn part(&self, range: Range<usize>) -> Result<Self, WeightError> {
        let at = |i: usize| self.range.start.saturating_add(i);
        if range.end > self.range.len() {
            return Err(WeightError::Malformed(format!(
                "bytes {range:?} of {}",
                self.range.len()
            )));
        }
        Self::new(Arc::clone(&self.store), at(range.start)..at(range.end))
    }

    /// See `ByteStore::will_need`; `range` is within these bytes.
    pub fn will_need(&self, range: Range<usize>) {
        let end = (self.range.start + range.end).min(self.range.end);
        self.store.will_need(self.range.start + range.start..end);
    }
}

impl Deref for SharedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.store.bytes()[self.range.clone()]
    }
}

/// Everything that can go wrong while reading weights.
#[derive(Debug, thiserror::Error)]
pub enum WeightError {
    #[error("tensor `{0}` not found")]
    NotFound(String),

    #[error("tensor `{tensor}` is stored as `{kind}`, which AttuneLLM cannot read yet")]
    Unsupported { tensor: String, kind: String },

    #[error("malformed weight file: {0}")]
    Malformed(String),

    #[error(transparent)]
    Quant(#[from] QuantError),

    #[error("cannot read weight file: {0}")]
    Io(#[from] std::io::Error),
}

/// The port. Adapters implement it; the engine depends only on it.
pub trait WeightSource {
    /// Every tensor, in the order its data appears in the file.
    fn tensors(&self) -> &[TensorInfo];

    /// The encoded bytes of one tensor, exactly as stored.
    fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError>;

    /// The info for one tensor. The default searches `tensors()`;
    /// adapters with an index can override it with a faster lookup.
    fn tensor_info(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        self.tensors()
            .iter()
            .find(|info| info.name == name)
            .ok_or_else(|| WeightError::NotFound(name.to_string()))
    }

    /// A tensor of integers (I64 or I32, such as Hima's `keep_ids`), whose
    /// values are not weights: the adapters that keep such tensors read
    /// them; the default has none.
    fn int_tensor(&self, name: &str) -> Result<Vec<i64>, WeightError> {
        Err(WeightError::NotFound(name.to_string()))
    }

    /// A tensor of a type not decoded as weights, as the file stores it;
    /// the default has none.
    fn raw_tensor(&self, name: &str) -> Result<RawTensor<'_>, WeightError> {
        Err(WeightError::NotFound(name.to_string()))
    }

    /// `tensor_bytes`, or `raw_tensor`'s, to keep after the source is gone.
    /// An adapter that maps its files hands out the mapping; the default
    /// copies them.
    fn shared_bytes(&self, name: &str) -> Result<SharedBytes, WeightError> {
        let bytes = match self.tensor_bytes(name) {
            Ok(bytes) => bytes.to_vec(),
            Err(e) => self.raw_tensor(name).map_err(|_| e)?.bytes.to_vec(),
        };
        let all = 0..bytes.len();
        SharedBytes::new(Arc::new(bytes), all)
    }
}

/// Use case: read one tensor from any source and decode it to `f32`.
pub fn load_f32(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    name: &str,
) -> Result<Vec<f32>, WeightError> {
    let info = source.tensor_info(name)?;
    let bytes = source.tensor_bytes(name)?;
    let decoder = registry.get(info.format)?;
    let mut values = vec![0.0; info.n_values()];
    decoder.dequantize(bytes, &mut values)?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake adapter for tests: tensors held in memory, no files.
    struct FakeSource {
        infos: Vec<TensorInfo>,
        data: Vec<Vec<u8>>,
    }

    impl WeightSource for FakeSource {
        fn tensors(&self) -> &[TensorInfo] {
            &self.infos
        }

        fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
            let i = self
                .infos
                .iter()
                .position(|info| info.name == name)
                .ok_or_else(|| WeightError::NotFound(name.to_string()))?;
            Ok(&self.data[i])
        }
    }

    fn info(name: &str, format: NumberFormat, shape: &[usize]) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            format,
            shape: shape.to_vec(),
        }
    }

    fn fake() -> FakeSource {
        let mut f32_bytes = Vec::new();
        for v in [1.5f32, -2.0, 0.25, 4.0] {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut q8 = vec![0x00, 0x38]; // Q8_0 block, d = 0.5
        q8.extend((0..32).map(|j| j as u8)); // q = 0..31
        FakeSource {
            infos: vec![
                info("plain", NumberFormat::F32, &[2, 2]),
                info("quant", NumberFormat::Q8_0, &[1, 32]),
            ],
            data: vec![f32_bytes, q8],
        }
    }

    #[test]
    fn n_values_is_the_product_of_the_shape() {
        assert_eq!(info("a", NumberFormat::F32, &[4, 8]).n_values(), 32);
        assert_eq!(info("b", NumberFormat::F32, &[2, 3, 5]).n_values(), 30);
        assert_eq!(info("scalar", NumberFormat::F32, &[]).n_values(), 1);
    }

    #[test]
    fn tensor_info_finds_by_name() {
        let source = fake();
        assert_eq!(source.tensor_info("quant").unwrap().shape, vec![1, 32]);
    }

    #[test]
    fn tensor_info_reports_a_missing_name() {
        let source = fake();
        assert!(matches!(
            source.tensor_info("nope"),
            Err(WeightError::NotFound(name)) if name == "nope"
        ));
    }

    #[test]
    fn shared_bytes_outlive_their_source() {
        let bytes = fake().shared_bytes("quant").unwrap();
        assert_eq!(bytes.len(), 34);
        let part = bytes.part(2..5).unwrap();
        assert_eq!(&part[..], [0, 1, 2]);
        part.will_need(1..9); // past the end: only a hint
        assert!(part.part(1..4).is_err());
        assert!(matches!(
            fake().shared_bytes("nope"),
            Err(WeightError::NotFound(_))
        ));
    }

    #[test]
    fn load_f32_decodes_a_plain_tensor() {
        let registry = DequantRegistry::with_defaults();
        let values = load_f32(&fake(), &registry, "plain").unwrap();
        assert_eq!(values, vec![1.5, -2.0, 0.25, 4.0]);
    }

    #[test]
    fn load_f32_decodes_a_quantized_tensor() {
        let registry = DequantRegistry::with_defaults();
        let values = load_f32(&fake(), &registry, "quant").unwrap();
        assert_eq!(values.len(), 32);
        assert_eq!(values[31], 15.5);
    }

    #[test]
    fn load_f32_reports_an_unregistered_format() {
        let registry = DequantRegistry::new();
        assert!(matches!(
            load_f32(&fake(), &registry, "plain"),
            Err(WeightError::Quant(QuantError::Unsupported(
                NumberFormat::F32
            )))
        ));
    }
}
