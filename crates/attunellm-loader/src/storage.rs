//! The bytes of a weight file: either read into memory (tests, small files)
//! or memory-mapped (real models), behind one type that acts like `&[u8]`.

use std::fs::File;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::Arc;

use attunellm_core::{ByteStore, SharedBytes, WeightError};
use memmap2::Mmap;

pub enum Storage {
    Owned(Arc<Vec<u8>>),
    Mapped(Arc<Mapped>),
}

/// A file mapped into memory.
pub struct Mapped(Mmap);

impl ByteStore for Mapped {
    fn bytes(&self) -> &[u8] {
        &self.0
    }

    #[cfg(unix)]
    fn will_need(&self, range: Range<usize>) {
        // Only a hint: a kernel that refuses it reads the bytes when asked.
        let _ = self
            .0
            .advise_range(memmap2::Advice::WillNeed, range.start, range.len());
    }
}

impl Storage {
    /// Maps a file into memory: nothing is copied, and the operating system
    /// loads only the pages that are actually read.
    pub fn map(path: &Path) -> Result<Self, WeightError> {
        let file = File::open(path)?;
        // SAFETY: the map stays valid as long as no other program changes or
        // shortens the file while the engine runs. Model files are only read.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Self::Mapped(Arc::new(Mapped(map))))
    }

    pub fn owned(bytes: Vec<u8>) -> Self {
        Self::Owned(Arc::new(bytes))
    }

    /// The bytes in `range`, to keep when this is gone.
    pub fn share(&self, range: Range<usize>) -> Result<SharedBytes, WeightError> {
        match self {
            Storage::Owned(bytes) => SharedBytes::new(bytes.clone(), range),
            Storage::Mapped(map) => SharedBytes::new(map.clone(), range),
        }
    }
}

impl Deref for Storage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Storage::Owned(bytes) => bytes,
            Storage::Mapped(map) => map.bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_storage_derefs_to_its_bytes() {
        let storage = Storage::owned(vec![1, 2, 3]);
        assert_eq!(&storage[..], &[1, 2, 3]);
        assert_eq!(storage.len(), 3);
    }

    #[test]
    fn a_shared_part_of_a_mapped_file_outlives_the_file() {
        let path = std::env::temp_dir().join(format!("attunellm-share-{}", std::process::id()));
        std::fs::write(&path, [1u8, 2, 3, 4]).unwrap();
        let storage = Storage::map(&path).unwrap();
        let part = storage.share(1..3).unwrap();
        assert!(storage.share(1..5).is_err());
        drop(storage);
        std::fs::remove_file(&path).unwrap();
        part.will_need(0..2);
        assert_eq!(&part[..], &[2, 3]);
    }

    #[test]
    fn mapping_a_missing_file_is_an_io_error() {
        let result = Storage::map(Path::new("no/such/model.gguf"));
        assert!(matches!(result, Err(WeightError::Io(_))));
    }
}
