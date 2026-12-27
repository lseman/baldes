//! Outward-rounded interval operations for resource and objective bounds.
use crate::core::rounding::{add_down, add_up, multiply_down};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::graph::coupled) struct Range {
    pub lo: f64,
    pub hi: f64,
}
impl Default for Range {
    fn default() -> Self {
        Self::point(0.)
    }
}
impl Range {
    pub fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    pub fn unknown() -> Self {
        Self {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
        }
    }
    pub fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }
    pub fn add(self, b: Self) -> Self {
        match (add_down(self.lo, b.lo), add_up(self.hi, b.hi)) {
            (Some(lo), Some(hi)) => Self { lo, hi },
            _ => Self::unknown(),
        }
    }
    pub fn subtract(self, b: Self) -> Self {
        self.add(Self {
            lo: -b.hi,
            hi: -b.lo,
        })
    }
    pub fn multiply(self, b: Self) -> Self {
        if self == Self::point(0.) || b == Self::point(0.) {
            return Self::point(0.);
        }
        if !self.finite() || !b.finite() {
            return Self::unknown();
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for x in [self.lo, self.hi] {
            for y in [b.lo, b.hi] {
                let (Some(l), Some(h)) = (multiply_down(x, y), multiply_down(-x, y).map(|v| -v))
                else {
                    return Self::unknown();
                };
                lo = lo.min(l);
                hi = hi.max(h);
            }
        }
        Self { lo, hi }
    }
    pub fn divide_positive(self, divisor: f64) -> Self {
        fn next_down(x: f64) -> f64 {
            if x == 0. {
                return -f64::from_bits(1);
            }
            f64::from_bits(if x > 0. {
                x.to_bits() - 1
            } else {
                x.to_bits() + 1
            })
        }
        if !self.finite() || !divisor.is_finite() || divisor <= 0. {
            return Self::unknown();
        }
        let (lo, hi) = (self.lo / divisor, self.hi / divisor);
        if !lo.is_finite() || !hi.is_finite() {
            return Self::unknown();
        }
        Self {
            lo: next_down(lo),
            hi: -next_down(-hi),
        }
    }
    pub(super) fn include(&mut self, x: f64) {
        self.lo = self.lo.min(x);
        self.hi = self.hi.max(x);
    }

    // gamma_n <= 2*n*epsilon. The additive term covers gradual underflow.
    pub(super) fn with_sum_roundoff(self, absolute: Self, terms: f64) -> Self {
        let n = Self::point(terms);
        let relative = n.multiply(Self::point(f64::EPSILON));
        if relative.hi >= 0.5 || !absolute.finite() {
            return Self::unknown();
        }
        let error = absolute
            .multiply(relative.multiply(Self::point(2.)))
            .add(n.multiply(Self::point(f64::from_bits(1))));
        self.add(Self {
            lo: -error.hi,
            hi: error.hi,
        })
    }
}

impl From<f64> for Range {
    fn from(value: f64) -> Self {
        Self::point(value)
    }
}

// Convert points lazily to preserve evaluation order without temporary vectors.
pub(super) fn dot<A: Copy + Into<Range>, B: Copy + Into<Range>>(a: &[A], b: &[B]) -> Range {
    if a.len() != b.len() {
        return Range::unknown();
    }
    a.iter().zip(b).fold(Range::point(0.), |sum, (&a, &b)| {
        sum.add(a.into().multiply(b.into()))
    })
}
