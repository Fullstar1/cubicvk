//! Deterministic pseudo-random numbers for world seeds.
//!
//! Everything that must replay identically from a seed — terrain, future
//! decoration, loot — draws from here, never from `rand` or the OS. Seeded
//! world generation lands next; the generator itself is in place and tested
//! now so the seed format can be built on it.

/// SplitMix64 (Steele, Lea, Flood): a tiny, fast generator whose sequence is
/// bit-for-bit identical on every platform given the same seed.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// A generator seeded with `seed`: the same seed always replays the same
    /// sequence.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Next raw 32-bit value (the high half of [`Self::next_u64`]).
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Uniform integer in `0..bound`. Values outside the largest whole
    /// multiple of `bound` are re-rolled so every outcome is equally likely.
    pub fn gen_range(&mut self, bound: u32) -> u32 {
        assert!(bound > 0, "bound must be positive");
        let zone = (u32::MAX / bound) * bound;
        loop {
            let value = self.next_u32();
            if value < zone {
                return value % bound;
            }
        }
    }

    /// Uniform `f32` in `[0, 1)` from 24 random bits.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::Rng;

    #[test]
    fn golden_splitmix64_stream_is_platform_independent() {
        // Reference values computed from the published SplitMix64 constants;
        // any drift here means the generator (and every future seed) changed.
        let mut zero = Rng::new(0);
        assert_eq!(zero.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(zero.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        let mut forty_two = Rng::new(42);
        assert_eq!(forty_two.next_u64(), 0xBDD7_3226_2FEB_6E95);
        assert_eq!(forty_two.next_u64(), 0x28EF_E333_B266_F103);
    }

    #[test]
    fn same_seed_replays_and_different_seeds_diverge() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        let mut c = Rng::new(8);
        for _ in 0..16 {
            let (from_a, from_b, from_c) = (a.next_u64(), b.next_u64(), c.next_u64());
            assert_eq!(from_a, from_b);
            assert_ne!(from_a, from_c);
        }
    }

    #[test]
    fn ranges_cover_the_bounds_without_leaking_out() {
        let mut rng = Rng::new(1234);
        let mut seen = [false; 7];
        for _ in 0..512 {
            let value = rng.gen_range(7);
            assert!(value < 7, "{value} outside 0..7");
            seen[value as usize] = true;
        }
        assert!(seen.iter().all(|&hit| hit), "every outcome appears");
        let mut one = Rng::new(99);
        for _ in 0..32 {
            assert_eq!(one.gen_range(1), 0);
        }
    }

    #[test]
    fn floats_stay_inside_the_unit_interval() {
        let mut rng = Rng::new(0xC0FFEE);
        for _ in 0..256 {
            let value = rng.next_f32();
            assert!((0.0..1.0).contains(&value), "{value}");
        }
    }
}
