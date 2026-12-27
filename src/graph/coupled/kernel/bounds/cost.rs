//! Accumulated arc charges and replay error.
use super::Range;
use crate::core::rounding::add_up;

/// Bounds an arbitrary ordered floating sum of state-dependent arc charges.
/// The exact-sum interval composes in O(1); a separate absolute sum and term
/// count bound roundoff independently of the order used by suffix replay.
#[derive(Clone, Debug, PartialEq)]
pub(in super::super) struct CostEnvelope {
    sum: Range,
    absolute: f64,
    terms: Option<usize>,
}
impl Default for CostEnvelope {
    fn default() -> Self {
        Self {
            sum: Range::point(0.),
            absolute: 0.,
            terms: Some(0),
        }
    }
}
impl CostEnvelope {
    pub(in super::super) fn charge(range: Range) -> Self {
        if range == Range::point(0.) {
            return Self::default();
        }
        Self {
            sum: range,
            absolute: range.lo.abs().max(range.hi.abs()),
            terms: Some(1),
        }
    }
    pub(in super::super) fn combine(&self, other: &Self) -> Self {
        Self {
            sum: self.sum.add(other.sum),
            absolute: add_up(self.absolute, other.absolute).unwrap_or(f64::INFINITY),
            terms: self
                .terms
                .and_then(|a| other.terms.and_then(|b| a.checked_add(b))),
        }
    }
    pub(in super::super) fn range(&self) -> Range {
        let Some(terms) = self.terms else {
            return Range::unknown();
        };
        if terms == 0 {
            return Range::point(0.);
        }
        if terms as u128 > (1u128 << 52) || !self.sum.finite() || !self.absolute.is_finite() {
            return Range::unknown();
        }

        self.sum
            .with_sum_roundoff(Range::point(self.absolute), terms as f64)
    }
}
