// SPDX-License-Identifier: MIT
//! Deterministic PCG32 random numbers and small sampling helpers.
//!
//! A local generator keeps experiments reproducible and avoids pulling a
//! random-number crate into an educational project.

/// PCG32 (XSH-RR) generator. The algorithm is documented by M. E. O'Neill.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    increment: u64,
}

const PCG_MULTIPLIER: u64 = 6_364_136_223_846_793_005;
const PCG_DEFAULT_INCREMENT: u64 = 1_442_695_040_888_963_407;

impl Rng {
    /// Creates a generator with a deterministic seed.
    pub fn seeded(seed: u64) -> Self {
        let mut rng = Self {
            state: 0,
            increment: (seed << 1) | 1,
        };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(PCG_DEFAULT_INCREMENT);
        rng.next_u32();
        rng
    }

    /// Uniformly distributed 32-bit value.
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(PCG_MULTIPLIER)
            .wrapping_add(self.increment);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rotation = (old >> 59) as u32;
        xorshifted.rotate_right(rotation)
    }

    /// Uniform value in (0, 1).
    pub fn next_f64(&mut self) -> f64 {
        let value = f64::from(self.next_u32()) + 0.5;
        value / (f64::from(u32::MAX) + 1.0)
    }

    /// Uniform integer in `[low, high)`. Panics if the range is empty.
    pub fn gen_range(&mut self, low: usize, high: usize) -> usize {
        assert!(low < high, "gen_range requires low < high");
        let span = (high - low) as u64;
        let value = (u64::from(self.next_u32()) << 32) | u64::from(self.next_u32());
        low + (value % span) as usize
    }

    /// Standard normal sample via the Box-Muller transform.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        if values.len() < 2 {
            return;
        }
        for index in (1..values.len()).rev() {
            let swap_with = self.gen_range(0, index + 1);
            values.swap(index, swap_with);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_the_same_seed() {
        let mut a = Rng::seeded(42);
        let mut b = Rng::seeded(42);
        for _ in 0..100 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = Rng::seeded(1);
        let mut b = Rng::seeded(2);
        assert_ne!(a.next_u32(), b.next_u32());
    }

    #[test]
    fn values_are_in_range() {
        let mut rng = Rng::seeded(7);
        for _ in 0..1000 {
            let value = rng.next_f64();
            assert!(value > 0.0 && value < 1.0);
        }
    }

    #[test]
    fn shuffle_keeps_the_multiset() {
        let mut rng = Rng::seeded(9);
        let mut values: Vec<usize> = (0..64).collect();
        rng.shuffle(&mut values);
        values.sort_unstable();
        assert_eq!(values, (0..64).collect::<Vec<_>>());
    }
}
