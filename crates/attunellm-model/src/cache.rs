//! The KV cache: every past token's keys and values, per layer, so each new
//! token only computes its own. One flat buffer per layer on the backend,
//! allocated once.

use attunellm_core::{Backend, BackendError};

pub struct KvCache<B: Backend> {
    keys: Vec<B::Buffer>,
    values: Vec<B::Buffer>,
    kv_dim: usize,
    capacity: usize,
    len: usize,
}

impl<B: Backend> KvCache<B> {
    /// Room for `capacity` tokens of `kv_dim` values in each of `n_layers` layers.
    pub fn new(
        backend: &B,
        n_layers: usize,
        capacity: usize,
        kv_dim: usize,
    ) -> Result<Self, BackendError> {
        let mut keys = Vec::with_capacity(n_layers);
        let mut values = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            keys.push(backend.alloc(capacity * kv_dim)?);
            values.push(backend.alloc(capacity * kv_dim)?);
        }
        Ok(Self {
            keys,
            values,
            kv_dim,
            capacity,
            len: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// How many tokens are stored.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Stores one token's key and value for `layer` at position `pos`.
    pub fn store(
        &mut self,
        backend: &B,
        layer: usize,
        pos: usize,
        key: &B::Buffer,
        value: &B::Buffer,
    ) -> Result<(), BackendError> {
        assert!(
            pos < self.capacity,
            "KvCache::store: position past capacity"
        );
        let at = pos * self.kv_dim;
        backend.copy(key, 0, &mut self.keys[layer], at, self.kv_dim)?;
        backend.copy(value, 0, &mut self.values[layer], at, self.kv_dim)
    }

    /// Records that positions `0..len` now hold tokens.
    pub fn set_len(&mut self, len: usize) {
        assert!(len <= self.capacity, "KvCache::set_len: past capacity");
        self.len = len;
    }

    /// Forgets every token; the buffers are kept for reuse.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn keys(&self, layer: usize) -> &B::Buffer {
        &self.keys[layer]
    }

    pub fn values(&self, layer: usize) -> &B::Buffer {
        &self.values[layer]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use attunellm_cpu::CpuBackend;

    #[test]
    fn stores_each_position_in_its_own_slot() {
        let b = CpuBackend;
        let mut cache = KvCache::new(&b, 2, 3, 2).unwrap();
        cache
            .store(&b, 1, 2, &vec![1.0, 2.0], &vec![3.0, 4.0])
            .unwrap();
        assert_eq!(&cache.keys(1)[4..6], &[1.0, 2.0]);
        assert_eq!(&cache.values(1)[4..6], &[3.0, 4.0]);
        assert_eq!(cache.keys(0), &[0.0; 6]);
    }

    #[test]
    fn clear_resets_the_length_only() {
        let mut cache = KvCache::new(&CpuBackend, 1, 4, 1).unwrap();
        cache.set_len(3);
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.capacity(), 4);
    }

    #[test]
    #[should_panic(expected = "past capacity")]
    fn storing_past_capacity_panics() {
        let b = CpuBackend;
        let mut cache = KvCache::new(&b, 1, 2, 1).unwrap();
        cache.store(&b, 0, 2, &vec![1.0], &vec![1.0]).unwrap();
    }

    #[test]
    fn a_key_of_the_wrong_size_is_an_error() {
        let b = CpuBackend;
        let mut cache = KvCache::new(&b, 1, 2, 2).unwrap();
        assert!(cache.store(&b, 0, 1, &vec![1.0], &vec![1.0]).is_err());
    }
}
