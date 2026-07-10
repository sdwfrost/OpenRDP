//! A CPython-`random`-module-compatible Mersenne Twister, built on the
//! `mt19937` crate's core generator. This exists so that permutation-based
//! p-value computations (e.g. GENECONV) can be ported from the Python
//! fallback to Rust/Rayon while producing bit-for-bit identical random
//! number streams to `random.Random(seed)`, making Python-vs-Rust parity
//! testing exact rather than merely statistical.
//!
//! The seeding, `getrandbits`, `_randbelow`, and `shuffle` algorithms here
//! mirror the publicly documented behaviour of CPython's `random` module
//! (itself building on the public-domain MT19937 reference algorithm by
//! Matsumoto & Nishimura); nothing here derives from OpenRDP, 3Seq, or
//! GENECONV source.

use rand_core::TryRng;

pub struct PyRandom {
    state: mt19937::MT19937,
}

impl PyRandom {
    /// Seed identically to CPython's `random.seed(a)` for a non-negative
    /// integer `a`: the absolute value is decomposed into 32-bit
    /// little-endian words and fed to `init_by_array`.
    pub fn new(seed: u64) -> Self {
        let key = if seed <= u32::MAX as u64 {
            vec![seed as u32]
        } else {
            vec![seed as u32, (seed >> 32) as u32]
        };
        Self {
            state: mt19937::MT19937::new_with_slice_seed(&key),
        }
    }

    /// Equivalent to CPython's `random.getrandbits(k)` for `k <= 64`.
    pub fn getrandbits(&mut self, k: u32) -> u64 {
        if k == 0 {
            return 0;
        }
        if k <= 32 {
            let r = self.state.try_next_u32().unwrap();
            (r >> (32 - k)) as u64
        } else {
            let lo = self.state.try_next_u32().unwrap() as u64;
            let hi_bits = k - 32;
            let hi = self.state.try_next_u32().unwrap();
            let hi = (hi >> (32 - hi_bits)) as u64;
            lo | (hi << 32)
        }
    }

    /// Equivalent to CPython's `random._randbelow_with_getrandbits(n)`.
    pub fn randbelow(&mut self, n: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        // CPython uses `n.bit_length()`, not `(n - 1).bit_length()`.
        let k = 64 - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n {
                return r;
            }
        }
    }

    /// Equivalent to CPython's `random.shuffle(x)` (Fisher-Yates using
    /// `_randbelow`).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        let mut i = items.len();
        while i >= 2 {
            i -= 1;
            let j = self.randbelow((i + 1) as u64) as usize;
            items.swap(i, j);
        }
    }

    /// Equivalent to CPython's `random.random()`.
    #[allow(dead_code)]
    pub fn random(&mut self) -> f64 {
        mt19937::gen_res53(&mut self.state)
    }
}

#[cfg(test)]
mod tests {
    use super::PyRandom;

    #[test]
    fn matches_python_random_random() {
        let mut rng = PyRandom::new(12345);
        assert_eq!(
            rng.random(),
            0.416619872545341163316834354191087186336517333984375
        );
    }

    #[test]
    fn matches_python_getrandbits() {
        let mut rng = PyRandom::new(1);
        let bits: Vec<u64> = (0..5).map(|_| rng.getrandbits(3)).collect();
        assert_eq!(bits, vec![1, 4, 6, 6, 6]);
    }

    #[test]
    fn matches_python_shuffle() {
        let mut rng = PyRandom::new(1);
        let mut items: Vec<i32> = (0..10).collect();
        rng.shuffle(&mut items);
        assert_eq!(items, vec![6, 8, 9, 7, 5, 3, 0, 4, 1, 2]);
    }

    #[test]
    fn matches_python_shuffle_large_seed() {
        // random.seed(4294967296); a = list(range(25)); random.shuffle(a)
        let mut rng = PyRandom::new(4294967296);
        let mut items: Vec<i32> = (0..25).collect();
        rng.shuffle(&mut items);
        assert_eq!(
            items,
            vec![
                9, 4, 23, 16, 15, 22, 24, 7, 12, 18, 5, 8, 6, 1, 2, 20, 14, 17, 10, 19, 21, 0, 13,
                11, 3
            ]
        );
    }
}
