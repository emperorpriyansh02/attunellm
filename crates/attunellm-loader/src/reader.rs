//! A cursor over little-endian bytes. Every read checks the length first, so
//! a truncated or hostile file gives an error, never a panic.

use attunellm_core::WeightError;

pub struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        todo!("step 2: start at offset 0")
    }

    /// How many bytes have been read so far.
    pub fn position(&self) -> usize {
        todo!("step 2: bytes read so far")
    }

    /// The next `n` bytes, borrowed from the input.
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], WeightError> {
        todo!("step 2: next n bytes, checked")
    }

    pub fn u32(&mut self) -> Result<u32, WeightError> {
        todo!("step 2: little-endian u32")
    }

    pub fn u64(&mut self) -> Result<u64, WeightError> {
        todo!("step 2: little-endian u64")
    }

    /// A length-prefixed UTF-8 string: a u64 byte count, then the bytes.
    pub fn string(&mut self) -> Result<&'a str, WeightError> {
        todo!("step 2: length-prefixed UTF-8")
    }
}

/// Converts a length read from a file into a `usize`, refusing values that
/// do not fit on this machine.
pub fn to_usize(value: u64) -> Result<usize, WeightError> {
    todo!("step 2: u64 to usize, checked")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_little_endian_integers_in_order() {
        let bytes = [0x01, 0x00, 0x00, 0x00, 0x02, 0, 0, 0, 0, 0, 0, 0];
        let mut reader = ByteReader::new(&bytes);
        assert_eq!(reader.u32().unwrap(), 1);
        assert_eq!(reader.u64().unwrap(), 2);
        assert_eq!(reader.position(), 12);
    }

    #[test]
    fn reads_a_length_prefixed_string() {
        let mut bytes = 5u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"hello");
        let mut reader = ByteReader::new(&bytes);
        assert_eq!(reader.string().unwrap(), "hello");
        assert_eq!(reader.position(), 13);
    }

    #[test]
    fn reading_past_the_end_is_an_error() {
        let mut reader = ByteReader::new(&[1, 2, 3]);
        assert!(matches!(reader.u32(), Err(WeightError::Malformed(_))));
    }

    #[test]
    fn a_huge_string_length_is_an_error_not_a_crash() {
        let bytes = u64::MAX.to_le_bytes();
        let mut reader = ByteReader::new(&bytes);
        assert!(matches!(reader.string(), Err(WeightError::Malformed(_))));
    }

    #[test]
    fn invalid_utf8_is_an_error() {
        let mut bytes = 2u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(&[0xFF, 0xFE]);
        let mut reader = ByteReader::new(&bytes);
        assert!(matches!(reader.string(), Err(WeightError::Malformed(_))));
    }
}
