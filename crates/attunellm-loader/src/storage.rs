//! The bytes of a weight file: either read into memory (tests, small files)
//! or memory-mapped (real models), behind one type that acts like `&[u8]`.

use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use attunellm_core::WeightError;
use memmap2::Mmap;

pub enum Storage {
    Owned(Vec<u8>),
    Mapped(Mmap),
}

impl Storage {
    /// Maps a file into memory: nothing is copied, and the operating system
    /// loads only the pages that are actually read.
    pub fn map(path: &Path) -> Result<Self, WeightError> {
        let file = File::open(path)?;
        // SAFETY: the map stays valid as long as no other program changes or
        // shortens the file while the engine runs. Model files are only read.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Self::Mapped(map))
    }
}

impl Deref for Storage {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Storage::Owned(bytes) => bytes,
            Storage::Mapped(map) => map,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_storage_derefs_to_its_bytes() {
        let storage = Storage::Owned(vec![1, 2, 3]);
        assert_eq!(&storage[..], &[1, 2, 3]);
        assert_eq!(storage.len(), 3);
    }

    #[test]
    fn mapping_a_missing_file_is_an_io_error() {
        let result = Storage::map(Path::new("no/such/model.gguf"));
        assert!(matches!(result, Err(WeightError::Io(_))));
    }
}
