//! The KV cache: every past token's keys and values, per layer, so each new
//! token only computes its own. One flat buffer per layer, allocated once.

pub struct KvCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    kv_dim: usize,
    capacity: usize,
    len: usize,
}

impl KvCache {
    /// Room for `capacity` tokens of `kv_dim` values in each of `n_layers` layers.
    pub fn new(n_layers: usize, capacity: usize, kv_dim: usize) -> Self {
        todo!("step 8: allocate the buffers")
    }

    pub fn capacity(&self) -> usize {
        todo!("step 8")
    }

    /// How many tokens are stored.
    pub fn len(&self) -> usize {
        todo!("step 8")
    }

    pub fn is_empty(&self) -> bool {
        todo!("step 8")
    }

    /// Stores one token's key and value for `layer` at position `pos`.
    pub fn store(&mut self, layer: usize, pos: usize, key: &[f32], value: &[f32]) {
        todo!("step 8: copy one token's key and value into its slot")
    }

    /// Records that positions `0..len` now hold tokens.
    pub fn set_len(&mut self, len: usize) {
        todo!("step 8")
    }

    /// Forgets every token; the buffers are kept for reuse.
    pub fn clear(&mut self) {
        todo!("step 8")
    }

    pub fn keys(&self, layer: usize) -> &[f32] {
        todo!("step 8")
    }

    pub fn values(&self, layer: usize) -> &[f32] {
        todo!("step 8")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_each_position_in_its_own_slot() {
        let mut cache = KvCache::new(2, 3, 2);
        cache.store(1, 2, &[1.0, 2.0], &[3.0, 4.0]);
        assert_eq!(&cache.keys(1)[4..6], &[1.0, 2.0]);
        assert_eq!(&cache.values(1)[4..6], &[3.0, 4.0]);
        assert_eq!(cache.keys(0), &[0.0; 6]);
    }

    #[test]
    fn clear_resets_the_length_only() {
        let mut cache = KvCache::new(1, 4, 1);
        cache.set_len(3);
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.capacity(), 4);
    }

    #[test]
    #[should_panic(expected = "past capacity")]
    fn storing_past_capacity_panics() {
        let mut cache = KvCache::new(1, 2, 1);
        cache.store(0, 2, &[1.0], &[1.0]);
    }
}
