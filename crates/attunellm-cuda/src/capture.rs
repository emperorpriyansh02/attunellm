//! A step's calls of the two kernels that take most of a prompt's time,
//! written to files as they are made: `tools/kernel_lab` runs changed kernels
//! on them. A call is `NAME.json`, its numbers and what its buffers are, and
//! a file for each buffer it reads.

use std::ffi::c_void;
use std::path::PathBuf;

use attunellm_core::BackendError;

use crate::ffi::{self, check};

/// The first call of every name since it was made.
#[derive(Debug)]
pub(crate) struct Capture {
    dir: PathBuf,
    saved: Vec<String>,
}

/// A buffer a call reads: its name, where it is on the device, its bytes.
pub(crate) type Part = (&'static str, *const c_void, usize);

impl Capture {
    pub(crate) fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            saved: Vec::new(),
        }
    }

    /// Saves the call `name` with its numbers and buffers, unless one of that
    /// name is there.
    pub(crate) fn save(
        &mut self,
        name: String,
        numbers: &[(&str, f64)],
        parts: &[Part],
    ) -> Result<(), BackendError> {
        if self.saved.contains(&name) {
            return Ok(());
        }
        let failed =
            |e: std::io::Error| BackendError::Device(format!("{}/{name}: {e}", self.dir.display()));
        std::fs::create_dir_all(&self.dir).map_err(failed)?;
        let mut fields: Vec<String> = numbers
            .iter()
            .map(|(k, v)| format!("\"{k}\": {v}"))
            .collect();
        for &(part, from, bytes) in parts {
            let mut host = vec![0u8; bytes];
            // SAFETY: the caller's buffer holds `bytes` at `from`, and `host`
            // is as long; the second call waits for the copy.
            unsafe {
                check(ffi::atl_copy_bytes(host.as_mut_ptr().cast(), from, bytes))?;
                check(ffi::atl_synchronize())?;
            }
            let file = format!("{name}.{part}.bin");
            std::fs::write(self.dir.join(&file), host).map_err(failed)?;
            fields.push(format!("\"{part}\": \"{file}\""));
        }
        let json = format!("{{{}}}\n", fields.join(", "));
        std::fs::write(self.dir.join(format!("{name}.json")), json).map_err(failed)?;
        self.saved.push(name);
        Ok(())
    }
}
