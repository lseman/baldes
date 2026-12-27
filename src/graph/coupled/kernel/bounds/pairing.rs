//! Feasibility and correction bounds between two retained label hulls.
use super::*;

/// A necessary resource relation for all pairs represented by two hulls. It
/// cannot certify a route and is usable only for a query contained in its hull.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CoupledPairSummary {
    pub(crate) possible: bool,
    pub(crate) correction_lower: f64,
}
impl Default for CoupledPairSummary {
    fn default() -> Self {
        Self {
            possible: true,
            correction_lower: f64::NEG_INFINITY,
        }
    }
}
impl CoupledStateBounds {
    pub(crate) fn prepare(&mut self, kernel: &CoupledKernel) {
        self.initial_dot = Some(dot(&self.coefficients, &kernel.initial));
    }
    pub(crate) fn usable(&self) -> bool {
        !self.invalid && self.count > 0
    }
    pub(crate) fn contains(&self, state: Option<&CoupledLabelState>) -> bool {
        let Some(state) = state else {
            return false;
        };
        let coefficients = state
            .suffix
            .as_ref()
            .map_or(&[][..], |s| s.coefficients.as_slice());
        let costs = state
            .suffix
            .as_ref()
            .map_or(Range::point(0.), |s| s.state_costs.range());
        let within = |r: &Range, x: f64| x.is_finite() && r.lo <= x && x <= r.hi;
        self.usable()
            && self.direction == Some(state.suffix.is_none())
            && (!self.paired_ordered_keys
                || state
                    .paired_completion_key(0., 0.)
                    .is_some_and(f64::is_finite))
            && self.numeric.len() == state.numeric.len()
            && self.coefficients.len() == coefficients.len()
            && self.selection.len() == state.selection.len()
            && self.loads.len() == state.loads.len()
            && self.paired_domains.len() == state.slope_relations.len()
            && self
                .numeric
                .iter()
                .zip(&state.numeric)
                .all(|(r, &x)| within(r, x))
            && self
                .coefficients
                .iter()
                .zip(coefficients)
                .all(|(r, &x)| within(r, x))
            && self
                .selection
                .iter()
                .zip(&state.selection)
                .all(|(&union, &x)| x & !union == 0)
            && self
                .loads
                .iter()
                .zip(&state.loads)
                .all(|(r, x)| r.iter().zip(x).all(|(r, &x)| within(r, x)))
            && self
                .paired_domains
                .iter()
                .zip(&state.slope_relations)
                .all(|(hull, label)| {
                    let Some(hull) = hull else {
                        return true;
                    };
                    let Some(history) = &label.machine_history else {
                        return false;
                    };
                    let [front] = history.last().front().components() else {
                        return false;
                    };
                    let (Some(first), Some(last)) = (front.pairs().first(), front.pairs().last())
                    else {
                        return false;
                    };
                    within(&hull[0], first.1) && within(&hull[1], last.1)
                })
            && costs.lo >= self.state_costs.lo
            && costs.hi <= self.state_costs.hi
    }
}
impl CoupledKernel {
    pub(crate) fn pairing_summary(
        &self,
        a: &CoupledStateBounds,
        b: &CoupledStateBounds,
    ) -> CoupledPairSummary {
        if !a.usable() || !b.usable() || a.direction == b.direction {
            return CoupledPairSummary::default();
        }
        let (f, b) = if a.direction == Some(true) {
            (a, b)
        } else {
            (b, a)
        };
        if f.direction != Some(true)
            || b.direction != Some(false)
            || f.selection.len() != b.selection.len()
            || f.loads.len() != b.loads.len()
        {
            return CoupledPairSummary::default();
        }
        let mut possible = !f
            .selection
            .iter()
            .zip(&b.selection)
            .any(|(&x, &y)| x & y == 0);
        if self.front_program_domain && f.paired_domains.len() == b.paired_domains.len() {
            for (left, right) in f.paired_domains.iter().zip(&b.paired_domains) {
                if let (Some(left), Some(right)) = (left, right) {
                    if machine_domains_separated(left[0], right[1])
                        || machine_domains_separated(right[0], left[1])
                    {
                        possible = false;
                    }
                }
            }
        }
        let mut index = 0;
        for definition in self.definitions.iter() {
            if let CoupledResource::SimultaneousPickupDelivery {
                capacity,
                tolerance,
                ..
            } = definition
            {
                let (Some(f), Some(b)) = (f.loads.get(index), b.loads.get(index)) else {
                    return CoupledPairSummary::default();
                };
                let deliveries = f[0].add(b[0]);
                let peak = f[2].lo.max(f[1].add(b[2]).lo);
                if add_down(deliveries.lo, peak).is_some_and(|lower| lower > capacity + tolerance) {
                    possible = false;
                }
                index += 1;
            }
        }
        // The selection/load rejection above is necessary independently of
        // other resource families. Their objective contributions, however,
        // cannot be inferred from these numeric hulls.
        let correction_lower = if self.machine_paired_join_complete()
            && self.cost_scale == 1.
            && self.pricing_activities.is_empty()
            && f.paired_ordered_keys
            && b.paired_ordered_keys
        {
            0.
        } else if self.weighted_objective
            || !self.pricing_activities.is_empty()
            || !self.front_indices.is_empty()
            || !self.slope_indices.is_empty()
            || self
                .slope_paired
                .iter()
                .any(|resource| resource.has_costs())
            || !self.plugins.is_empty()
        {
            f64::NEG_INFINITY
        } else if self.has_costs() {
            let range = correction(&b.coefficients, &f.numeric, &self.initial).add(b.state_costs);
            if range.lo.is_finite() {
                range.lo
            } else {
                f64::NEG_INFINITY
            }
        } else {
            0.
        };
        CoupledPairSummary {
            possible,
            correction_lower,
        }
    }
}
