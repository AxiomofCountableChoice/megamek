//! Deterministic RNG abstractions supporting both high-speed ChaCha8 RL rollouts
//! and exact MegaMek `TapeMMRandom` `(maxValue, value)` lockstep replay.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Unified RNG interface matching MegaMek's `MMRandom::randomInt(maxValue)`.
pub trait RngSource {
    /// Returns a uniform integer in `[0, max_value)`.
    fn random_int(&mut self, max_value: u32) -> u32;

    /// Single 6-sided die in `1..=6` (matches `MMRandom.d6(1) -> randomInt(6) + 1`).
    #[inline]
    fn d6(&mut self) -> u8 {
        (self.random_int(6) + 1) as u8
    }

    /// Two 6-sided dice in `2..=12` (matches `MMRandom.d6(2) -> 2 calls to randomInt(6)`).
    #[inline]
    fn d6_2(&mut self) -> u8 {
        self.d6() + self.d6()
    }
}

/// Fast deterministic PRNG for RL training & Monte Carlo verification.
#[derive(Debug, Clone)]
pub struct FastRng {
    inner: ChaCha8Rng,
}

impl FastRng {
    pub fn from_seed(seed: u64) -> Self {
        Self {
            inner: ChaCha8Rng::seed_from_u64(seed),
        }
    }
}

impl RngSource for FastRng {
    #[inline]
    fn random_int(&mut self, max_value: u32) -> u32 {
        debug_assert!(max_value > 0);
        self.inner.gen_range(0..max_value)
    }
}

/// Lockstep replay RNG consuming a recorded `(max_value, value)` tape from MegaMek's `TapeMMRandom`.
#[derive(Debug, Clone)]
pub struct TapeRng {
    tape: Vec<(u32, u32)>,
    cursor: usize,
}

impl TapeRng {
    pub fn new(tape: Vec<(u32, u32)>) -> Self {
        Self { tape, cursor: 0 }
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn len(&self) -> usize {
        self.tape.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tape.is_empty()
    }

    pub fn remaining(&self) -> usize {
        self.tape.len().saturating_sub(self.cursor)
    }
}

impl RngSource for TapeRng {
    fn random_int(&mut self, max_value: u32) -> u32 {
        assert!(
            self.cursor < self.tape.len(),
            "TapeRng exhausted at cursor {} (requested max_value={})",
            self.cursor,
            max_value
        );
        let (expected_max, val) = self.tape[self.cursor];
        assert_eq!(
            expected_max, max_value,
            "TapeRng bound mismatch at cursor {}: expected max_value={}, got {}",
            self.cursor, expected_max, max_value
        );
        self.cursor += 1;
        val
    }
}
