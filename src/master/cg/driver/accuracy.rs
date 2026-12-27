/// Munari--Gondzio, Algorithm 1: bounds for the continuous master, distinct
/// from integer incumbents and certificates for stronger pricing domains.
pub(super) struct IpmAccuracy {
    pub(super) lower: f64,
    pub(super) upper: f64,
}

impl IpmAccuracy {
    pub(super) fn new() -> Self {
        Self {
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
        }
    }

    pub(super) fn tolerance(&self) -> f64 {
        if !self.lower.is_finite() || !self.upper.is_finite() {
            return 0.5;
        }
        // epsilon_max = 1, degree of optimality D = 10. A numerical floor
        // avoids requesting a gap below the accurate master's precision.
        (((self.upper - self.lower).max(0.) / (1. + self.upper.abs())) / 10.).clamp(1e-9, 1.)
    }
}

/// LP convergence is distinct from the published integer-domain certificate.
/// A stronger integer bound cannot prove that LP pricing is exhausted.
pub(super) struct Convergence {
    pub(super) pricing_estimate: f64,
    pub(super) round_lower_bound: f64,
    pub(super) round_primal_bound: f64,
    pub(super) ipm_accuracy: IpmAccuracy,
    pub(super) accurate_next: bool,
    /// A successful universe handoff applies once per formulation.
    pub(super) enumeration_transferred: bool,
}

impl Convergence {
    pub(super) fn new(inherited: f64) -> Self {
        Self {
            pricing_estimate: f64::NEG_INFINITY,
            round_lower_bound: if inherited.is_finite() {
                inherited
            } else {
                -1e12
            },
            round_primal_bound: 1e12,
            ipm_accuracy: IpmAccuracy::new(),
            accurate_next: false,
            enumeration_transferred: false,
        }
    }

    /// A changed coefficient contract invalidates LP estimates but preserves
    /// the lower bound already accepted for stabilization.
    pub(super) fn invalidate_pricing(&mut self) {
        *self = Self {
            round_lower_bound: self.round_lower_bound,
            ..Self::new(f64::NEG_INFINITY)
        };
    }

    /// Advance stabilization bookkeeping without changing the certificate.
    /// A changed master invalidates the old primal and IPM bounds.
    pub(super) fn finish_round(
        &mut self,
        lp: f64,
        positive_artificials: bool,
        options: &super::Options,
    ) {
        if self.pricing_estimate.is_finite() {
            self.round_lower_bound = self.pricing_estimate.max(self.round_lower_bound);
            if !positive_artificials
                && super::gap_smaller_than_tolerance(
                    self.pricing_estimate,
                    lp,
                    options.gap_absolute,
                    options.gap_relative,
                )
            {
                self.round_lower_bound = self.round_lower_bound.max(lp);
            }
        }
        self.round_primal_bound = 1e12;
        self.ipm_accuracy = IpmAccuracy::new();
    }
}
