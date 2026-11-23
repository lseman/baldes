//! Exact floating-point expansions used by model validation and pricing.
#[derive(Clone, Default)]
pub(crate) struct ExactSum {
    // An exactly representable sum needs only the leading term.
    leading: f64,
    residuals: Vec<f64>,
}
// FastTwoSum subtracts the larger-magnitude operand from the rounded sum.
// This keeps the residual calculation finite even near the binary64 limit.
fn two_sum(a: f64, b: f64) -> Option<(f64, f64)> {
    let sum = a + b;
    let (larger, smaller) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    let error = smaller - (sum - larger);
    (sum.is_finite() && error.is_finite()).then_some((sum, error))
}

impl ExactSum {
    pub(crate) fn add(&mut self, mut value: f64) -> Option<()> {
        if !value.is_finite() {
            return None;
        }
        if self.leading == 0. {
            if value != 0. {
                self.leading = value;
            }
            return Some(());
        }
        let mut residuals = Vec::new();
        for &term in self.residuals.iter().chain(std::iter::once(&self.leading)) {
            let (sum, error) = two_sum(value, term)?;
            if error != 0. {
                residuals.push(error);
            }
            value = sum;
        }
        self.leading = if value == 0. {
            residuals.pop().unwrap_or(0.)
        } else {
            value
        };
        self.residuals = residuals;
        Some(())
    }
    pub(crate) fn product(&mut self, value: f64, integer: f64) -> Option<()> {
        let product = value * integer;
        // Integer multipliers preserve the subnormal lattice, so an FMA
        // residual cannot hide a fractional subnormal product error.
        let error = value.mul_add(integer, -product);
        self.add(error)?;
        self.add(product)
    }
    /// Add an upper enclosure of a product with an arbitrary finite factor.
    /// Products on the binary64 subnormal lattice retain the exact expansion.
    pub(crate) fn product_upper(&mut self, value: f64, factor: f64) -> Option<()> {
        if self.residuals.is_empty() && (value == 0. || factor == 0.) {
            return (value.is_finite() && factor.is_finite()).then_some(());
        }
        self.product(value, factor)?;
        if value == 0. || factor == 0. {
            return Some(());
        }
        let lattice_exponent = |value: f64| {
            let bits = value.to_bits();
            let exponent = ((bits >> 52) & 0x7ff) as i32;
            let significand =
                (bits & ((1u64 << 52) - 1)) | if exponent == 0 { 0 } else { 1u64 << 52 };
            let scale = if exponent == 0 {
                -1074
            } else {
                exponent - 1075
            };
            scale + significand.trailing_zeros() as i32
        };
        if lattice_exponent(value) + lattice_exponent(factor) < -1074 {
            // The exact residual can lie between adjacent subnormals. FMA
            // rounds that residual, so compensate upward by one lattice unit.
            // With at most 106 product bits this case has a subnormal residual;
            // normal residuals and integer-factor products remain exact.
            self.add(f64::from_bits(1))?;
        }
        Some(())
    }
    pub(crate) fn sign(&self) -> f64 {
        self.leading
    }
    pub(crate) fn compare(&self, value: f64) -> Option<std::cmp::Ordering> {
        if !value.is_finite() {
            return None;
        }
        if self.residuals.is_empty()
            || self.leading > 0. && value <= 0.
            || self.leading < 0. && value >= 0.
        {
            return self.leading.partial_cmp(&value);
        }
        // Grow the expansion by -value in significance order. Only the last
        // nonzero term determines the sign, so comparing needs no scratch vector.
        let mut difference = -value;
        let mut last_residual = 0.;
        for &term in self.residuals.iter().chain(std::iter::once(&self.leading)) {
            let (sum, error) = two_sum(difference, term)?;
            if error != 0. {
                last_residual = error;
            }
            difference = sum;
        }
        let sign = if difference == 0. {
            last_residual
        } else {
            difference
        };
        sign.partial_cmp(&0.)
    }
    pub(crate) fn upper(&self) -> Option<f64> {
        let mut value = 0.;
        if self.residuals.is_empty() {
            return Some(self.leading);
        }
        for &term in self.residuals.iter().chain(std::iter::once(&self.leading)) {
            let (sum, error) = two_sum(value, term)?;
            value = if error > 0. {
                if sum == 0. {
                    f64::from_bits(1)
                } else {
                    f64::from_bits(if sum > 0. {
                        sum.to_bits() + 1
                    } else {
                        sum.to_bits() - 1
                    })
                }
            } else {
                sum
            };
        }
        value.is_finite().then_some(value)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/master/numerics_tests.rs"]
mod tests;
