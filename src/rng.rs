//! Shared deterministic random number generation for BALDES.
//! Each consumer owns its state; there is no process-global RNG.

/// SplitMix64 step; advances `x` like the C++ reference parameter.
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

// Expand the shared helpers as inherent methods so existing APIs and static
// dispatch are preserved for both generator cores.
macro_rules! sampling_methods {
    () => {
        /// `rng() % max`, as HGS draws bounded values (no rejection sampling).
        /// Panics if max is zero.
        #[inline]
        pub fn next_u64(&mut self, max: u64) -> u64 {
            assert!(max > 0, "random bound must be positive");
            self.next() % max
        }

        /// Generate the next random u32 from the upper half of a draw.
        #[inline]
        pub fn next_u32(&mut self) -> u32 {
            (self.next() >> 32) as u32
        }

        /// Uniform integer in the inclusive interval [low, high].
        ///
        /// Panics if low is greater than high.
        pub fn uniform_i32(&mut self, low: i32, high: i32) -> i32 {
            assert!(low <= high, "random interval must be ordered");
            let range = (high as i64 - low as i64 + 1) as u64;
            (low as i64 + self.uniform_below(range) as i64) as i32
        }

        /// Random f64 in [0, 1).
        #[inline]
        pub fn next_f64(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        /// Pick a random element from a slice.
        pub fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
            if items.is_empty() {
                panic!("cannot choose from empty slice");
            }
            let idx = self.next_u64(items.len() as u64) as usize;
            &items[idx]
        }

        /// Uniform value in [0, range) as libstdc++'s uniform_int_distribution
        /// with a 64-bit generator (Lemire's nearly divisionless method).
        /// Panics if range is zero.
        pub fn uniform_below(&mut self, range: u64) -> u64 {
            assert!(range > 0, "random bound must be positive");
            let mut product = self.next() as u128 * range as u128;
            if (product as u64) < range {
                let threshold = range.wrapping_neg() % range;
                while (product as u64) < threshold {
                    product = self.next() as u128 * range as u128;
                }
            }
            (product >> 64) as u64
        }

        /// Shuffle a slice in place as libstdc++'s std::shuffle: two swap
        /// positions per draw when the generator range allows it.
        pub fn shuffle<T>(&mut self, items: &mut [T]) {
            let n = items.len() as u64;
            if n == 0 {
                return;
            }
            if u64::MAX / n >= n {
                let mut i = 1;
                if n % 2 == 0 {
                    items.swap(1, self.uniform_below(2) as usize);
                    i = 2;
                }
                while i < n {
                    let swap_range = i + 1;
                    let x = self.uniform_below(swap_range * (swap_range + 1));
                    items.swap(i as usize, (x / (swap_range + 1)) as usize);
                    items.swap(i as usize + 1, (x % (swap_range + 1)) as usize);
                    i += 2;
                }
            } else {
                for i in 1..n {
                    items.swap(i as usize, self.uniform_below(i + 1) as usize);
                }
            }
        }
    };
}

/// Xoroshiro128+ with SplitMix64 seeding, as BALDES's C++ `math/RNG.h`.
#[derive(Clone, Debug)]
pub struct Xoroshiro128Plus {
    s0: u64,
    s1: u64,
}

impl Xoroshiro128Plus {
    /// Seed as the C++ constructor, which converts the int seed to uint64.
    pub fn new(seed: i32) -> Self {
        Self::from_seed(seed as i64 as u64)
    }

    /// Initialize from the full unsigned 64-bit seed used by the C++ RNG.
    pub fn from_seed(seed: u64) -> Self {
        let mut x = seed;
        let mut s0 = splitmix64(&mut x);
        // SplitMix64 takes its argument by reference, so seeding the second
        // word also advances the first one.
        let s1 = splitmix64(&mut s0);
        Self { s0, s1 }
    }

    /// Generate the next random u64.
    #[inline]
    #[expect(
        clippy::should_implement_trait,
        reason = "Public RNG API returns a word on every draw"
    )]
    pub fn next(&mut self) -> u64 {
        let s0 = self.s0;
        let mut s1 = self.s1;
        let result = s0.wrapping_add(s1);
        s1 ^= s0;
        self.s0 = s0.rotate_left(55) ^ s1 ^ (s1 << 14);
        self.s1 = s1.rotate_left(36);
        result
    }

    sampling_methods!();
}

#[cfg(test)]
#[path = "../tests/unit/rng/tests.rs"]
mod tests;

/// Isolated GNU libc `rand()` sequence.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct GnuRand {
    state: [u32; 31],
    cursor: usize,
}
impl Default for GnuRand {
    fn default() -> Self {
        Self::new(1)
    }
}
impl GnuRand {
    pub(crate) fn new(seed: u32) -> Self {
        let seed = if seed == 0 { 1 } else { seed };
        let mut history = [0u32; 344];
        history[0] = seed;
        let mut word = i64::from(seed as i32);
        for slot in history.iter_mut().take(31).skip(1) {
            word = 16807 * (word % 127773) - 2836 * (word / 127773);
            if word < 0 {
                word += 2147483647;
            }
            *slot = word as u32;
        }
        for index in 31..34 {
            history[index] = history[index - 31];
        }
        for index in 34..344 {
            history[index] = history[index - 31].wrapping_add(history[index - 3]);
        }
        let mut state = [0; 31];
        state.copy_from_slice(&history[313..344]);
        Self { state, cursor: 0 }
    }
    pub(crate) fn next(&mut self) -> u32 {
        let value = self.state[self.cursor].wrapping_add(self.state[(self.cursor + 28) % 31]);
        self.state[self.cursor] = value;
        self.cursor = (self.cursor + 1) % 31;
        value >> 1
    }
}

/// Build-selected generator for general heuristic streams.
#[cfg(not(feature = "rng-gnu"))]
pub type DefaultRng = Xoroshiro128Plus;
#[cfg(feature = "rng-gnu")]
pub type DefaultRng = GnuGenerator;

/// Full-width GNU-based generator with the common heuristic RNG interface.
#[cfg(feature = "rng-gnu")]
#[derive(Clone, Debug)]
pub struct GnuGenerator {
    state: GnuRand,
}
#[cfg(feature = "rng-gnu")]
impl GnuGenerator {
    /// Seed as the C++ constructor, which converts the int seed to uint64.
    pub fn new(seed: i32) -> Self {
        Self::from_seed(seed as i64 as u64)
    }

    /// Initialize from the full unsigned 64-bit seed used by the C++ RNG.
    pub fn from_seed(seed: u64) -> Self {
        Self {
            state: GnuRand::new(seed as u32),
        }
    }

    /// Generate the next random u64.
    #[inline]
    pub fn next(&mut self) -> u64 {
        // Assemble a full-width draw from three isolated libc-rand draws.
        (u64::from(self.state.next()) << 33)
            | (u64::from(self.state.next()) << 2)
            | (u64::from(self.state.next()) & 3)
    }

    sampling_methods!();
}
