//! Outward bounds on the actual resource join, including signed coefficients.
use super::*;
use crate::core::rounding::{add_down, add_up, multiply_down};

mod cost;
mod dependency_order;
mod domains;
mod interval;
mod pairing;
mod preparation;

pub(super) use cost::CostEnvelope;
pub(super) use domains::RouteDomains;
use interval::dot;
pub(in crate::graph::coupled) use interval::Range;
pub(crate) use pairing::CoupledPairSummary;
#[cfg(test)]
pub(super) use preparation::completion_hops;
pub(super) use preparation::PreparedBounds;

// Conservative version of the paired wrapper's endpoint disjointness test
// over two hulls. The tolerance uses the largest possible endpoint magnitudes.
fn machine_domains_separated(starts: Range, ends: Range) -> bool {
    let Some(gap) = add_down(starts.lo, -ends.hi) else {
        return false;
    };
    let start_abs = starts.lo.abs().max(starts.hi.abs());
    let end_abs = ends.lo.abs().max(ends.hi.abs());
    let Some(sum) = add_up(start_abs, end_abs) else {
        return false;
    };
    let Some(relative) = multiply_down(-sum, 2.220446049250313e-10).map(|x| -x) else {
        return false;
    };
    gap > 0.0001f64.max(relative)
}

fn correction(coefficients: &[Range], numeric: &[Range], initial: &[f64]) -> Range {
    if numeric.len() != initial.len() {
        return Range::unknown();
    }
    if numeric
        .iter()
        .zip(initial)
        .all(|(x, &i)| *x == Range::point(i))
    {
        return Range::point(0.);
    }
    // Enclose the two dots separately: this also bounds their actual rounded
    // evaluations, rather than assuming dot(c,x-i) has identical rounding.
    dot(coefficients, numeric).subtract(dot(coefficients, initial))
}

/// Direction-wide hulls of retained labels. No path-length/sign assumption is
/// needed for completion bounds; these enclose actual stored floating states.
#[derive(Clone, Debug, Default)]
pub(crate) struct CoupledStateBounds {
    numeric: Vec<Range>,
    coefficients: Vec<Range>,
    selection: Vec<u64>,
    loads: Vec<[Range; 3]>,
    paired_domains: Vec<Option<[Range; 2]>>,
    paired_ordered_keys: bool,
    state_costs: Range,
    initial_dot: Option<Range>,
    direction: Option<bool>,
    count: usize,
    invalid: bool,
}
impl CoupledStateBounds {
    pub(crate) fn include(&mut self, state: Option<&CoupledLabelState>) {
        self.include_directed(state, false);
    }
    pub(crate) fn include_reversed(&mut self, state: Option<&CoupledLabelState>) {
        self.include_directed(state, true);
    }
    fn include_directed(&mut self, state: Option<&CoupledLabelState>, reversed: bool) {
        self.initial_dot = None;
        let Some(state) = state else {
            self.invalid = true;
            return;
        };
        if reversed && state.suffix.is_some() {
            self.invalid = true;
            return;
        }
        // A union prefix can represent either orientation. A one-orientation
        // hull cannot certify its infeasibility in both roles. Slope fronts
        // do not affect the independent selection, load, and numeric hulls.
        if state.reversal_peaks.is_some() {
            self.invalid = true;
            return;
        }
        let forward = state.suffix.is_none() && !reversed;
        let state_costs = state
            .suffix
            .as_ref()
            .map_or(Range::point(0.), |suffix| suffix.state_costs.range());
        let coefficients = state
            .suffix
            .as_ref()
            .map_or(&[][..], |s| s.coefficients.as_slice());
        let domains: Vec<_> = state
            .slope_relations
            .iter()
            .map(|label| {
                let history = label.machine_history.as_ref()?;
                let [front] = history.last().front().components() else {
                    return None;
                };
                let first = front.pairs().first()?.1;
                let last = front.pairs().last()?.1;
                (first.is_finite() && last.is_finite())
                    .then_some([Range::point(first), Range::point(last)])
            })
            .collect();
        // A backward root's key is the terminal ceiling, not a lower bound
        // on the cost of joining a prefix to that root. Treat a hull containing
        // it as unknown for ordered-key pruning; the actual join still applies.
        let ordered_key = !reversed
            && state
                .paired_completion_key(0., 0.)
                .is_some_and(f64::is_finite)
            && (forward
                || state.slope_relations.iter().all(|label| {
                    !matches!(
                        label.machine_history.as_ref().map(|history| history.last()),
                        Some(descriptor::MachinePathSnapshot::Root(_))
                    )
                }));
        if self.count == 0 {
            self.direction = Some(forward);
            self.state_costs = state_costs;
            self.selection = state.selection.to_vec();
            self.loads = state
                .loads
                .iter()
                .map(|values| values.map(Range::point))
                .collect();
            self.numeric = state.numeric.iter().copied().map(Range::point).collect();
            self.coefficients = coefficients.iter().copied().map(Range::point).collect();
            self.paired_domains = domains;
            self.paired_ordered_keys = ordered_key;
        } else if self.direction != Some(forward)
            || self.numeric.len() != state.numeric.len()
            || self.coefficients.len() != coefficients.len()
            || self.selection.len() != state.selection.len()
            || self.loads.len() != state.loads.len()
            || self.paired_domains.len() != domains.len()
        {
            self.invalid = true;
            return;
        } else {
            self.paired_ordered_keys &= ordered_key;
            self.state_costs.lo = self.state_costs.lo.min(state_costs.lo);
            self.state_costs.hi = self.state_costs.hi.max(state_costs.hi);
            for (union, &domain) in self.selection.iter_mut().zip(&state.selection) {
                *union |= domain;
            }
            for (ranges, values) in self.loads.iter_mut().zip(&state.loads) {
                for (range, &value) in ranges.iter_mut().zip(values) {
                    range.include(value);
                }
            }
            for (range, &x) in self.numeric.iter_mut().zip(&state.numeric) {
                range.include(x);
            }
            for (range, &x) in self.coefficients.iter_mut().zip(coefficients) {
                range.include(x);
            }
            for (hull, domain) in self.paired_domains.iter_mut().zip(domains) {
                match (hull.as_mut(), domain) {
                    (Some(hull), Some(domain)) => {
                        hull[0].include(domain[0].lo);
                        hull[1].include(domain[1].lo);
                    }
                    _ => *hull = None,
                }
            }
        }
        self.invalid |= state
            .numeric
            .iter()
            .chain(coefficients)
            .chain(state.loads.iter().flatten())
            .any(|x| !x.is_finite());
        self.count += 1;
    }
}
impl CoupledStateBounds {
    /// Merge already prepared bucket extrema instead of visiting every label
    /// again (including recomputing nonlinear cost envelopes).
    pub(crate) fn include_hull(&mut self, other: &Self) {
        self.initial_dot = None;
        self.invalid |= other.invalid;
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            let invalid = self.invalid;
            *self = other.clone();
            self.invalid |= invalid;
            self.initial_dot = None;
            return;
        }
        if self.direction != other.direction
            || self.numeric.len() != other.numeric.len()
            || self.coefficients.len() != other.coefficients.len()
            || self.loads.len() != other.loads.len()
            || self.selection.len() != other.selection.len()
            || self.paired_domains.len() != other.paired_domains.len()
        {
            self.invalid = true;
            return;
        }
        self.paired_ordered_keys &= other.paired_ordered_keys;
        for (a, b) in self
            .numeric
            .iter_mut()
            .zip(&other.numeric)
            .chain(self.coefficients.iter_mut().zip(&other.coefficients))
            .chain(
                self.loads
                    .iter_mut()
                    .flatten()
                    .zip(other.loads.iter().flatten()),
            )
            .chain(std::iter::once((&mut self.state_costs, &other.state_costs)))
        {
            a.lo = a.lo.min(b.lo);
            a.hi = a.hi.max(b.hi);
        }
        for (a, b) in self.selection.iter_mut().zip(&other.selection) {
            *a |= b;
        }
        for (hull, other) in self.paired_domains.iter_mut().zip(&other.paired_domains) {
            match (hull.as_mut(), other) {
                (Some(hull), Some(other)) => {
                    for (range, other) in hull.iter_mut().zip(other) {
                        range.lo = range.lo.min(other.lo);
                        range.hi = range.hi.max(other.hi);
                    }
                }
                _ => *hull = None,
            }
        }
        self.count = self.count.saturating_add(other.count);
    }
    pub(crate) fn label_count(&self) -> usize {
        self.count
    }
}

impl CoupledKernel {
    pub(crate) fn completion_state_matches(&self, state: &CoupledLabelState) -> bool {
        if !std::sync::Arc::ptr_eq(&self.identity, &state.completion_identity)
            || self.check_state(state).is_err()
        {
            return false;
        }
        !self.front_program_domain
            || self
                .slope_paired
                .iter()
                .zip(&state.slope_relations)
                .all(|(prepared, label)| {
                    if !prepared.has_machine_program_input() {
                        return true;
                    }
                    label.machine_history.as_ref().is_some_and(|history| {
                        if state.suffix.is_none() {
                            prepared.matches_forward_root(history)
                        } else {
                            prepared.matches_backward_root(history)
                        }
                    })
                })
    }

    /// Necessary compatibility with an entire opposite-label hull. False is
    /// proof that no label represented by this hull can join this query.
    pub(crate) fn completion_feasible(
        &self,
        forward: bool,
        state: Option<&CoupledLabelState>,
        opposite: &CoupledStateBounds,
    ) -> bool {
        let Some(state) = state else {
            return true;
        };
        if state.reversal_peaks.is_some()
            || opposite.invalid
            || opposite.count == 0
            || opposite.direction != Some(!forward)
            || state.suffix.is_none() != forward
            || !self.completion_state_matches(state)
            || state.selection.len() != opposite.selection.len()
            || state.loads.len() != opposite.loads.len()
        {
            return true;
        }
        // These are necessary checks for independent resources; a surviving
        // hull still requires the paired-front join for each candidate.
        if state
            .selection
            .iter()
            .zip(&opposite.selection)
            .any(|(domain, union)| domain & union == 0)
        {
            return false;
        }
        if self.front_program_domain && state.slope_relations.len() == opposite.paired_domains.len()
        {
            // The machine wrapper rejects disjoint endpoint domains unless
            // the endpoints are within its absolute or relative tolerance.
            // Round the gap down and the tolerance up so a hull rejects only
            // when every represented endpoint is certainly separated.
            for (label, hull) in state.slope_relations.iter().zip(&opposite.paired_domains) {
                let (Some(history), Some(hull)) = (&label.machine_history, hull) else {
                    continue;
                };
                let [front] = history.last().front().components() else {
                    continue;
                };
                let (Some(first), Some(last)) = (front.pairs().first(), front.pairs().last())
                else {
                    continue;
                };
                if machine_domains_separated(Range::point(first.1), hull[1])
                    || machine_domains_separated(hull[0], Range::point(last.1))
                {
                    return false;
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
                let own = state.loads[index].map(Range::point);
                let other = opposite.loads[index];
                let (f, b) = if forward { (own, other) } else { (other, own) };
                let deliveries = f[0].add(b[0]);
                let net_peak = f[1].add(b[2]);
                let lower_peak = f[2].lo.max(net_peak.lo);
                if add_down(deliveries.lo, lower_peak)
                    .is_some_and(|lower| lower > capacity + tolerance)
                {
                    return false;
                }
                index += 1;
            }
        }
        if !forward {
            let suffix = state.suffix.as_ref().unwrap();
            for bound in &suffix.bounds {
                let value =
                    Range::point(bound.offset).add(dot(&bound.coefficients, &opposite.numeric));
                if value.hi < bound.bounds.lower || value.lo > bound.bounds.upper {
                    return false;
                }
            }
        }
        true
    }
    pub(crate) fn completion_correction_lower(
        &self,
        forward: bool,
        state: Option<&CoupledLabelState>,
        opposite: &CoupledStateBounds,
    ) -> f64 {
        if self.machine_paired_join_complete()
            && self.cost_scale == 1.
            && self.pricing_activities.is_empty()
            && !opposite.invalid
            && opposite.count > 0
            && opposite.direction == Some(!forward)
            && opposite.paired_ordered_keys
            && state.is_some_and(|state| {
                state.suffix.is_none() == forward
                    && self.completion_state_matches(state)
                    && state
                        .paired_completion_key(0., 0.)
                        .is_some_and(f64::is_finite)
            })
        {
            return 0.;
        }
        // With paired cost suppressed, both label directions and every
        // completed native join contribute zero resource cost. Keep the
        // scalar completion bound active in this domain.
        if self.machine_paired_join_complete()
            && self.cost_scale == 0.
            && self.pricing_activities.is_empty()
        {
            return 0.;
        }
        if self.weighted_objective
            || !self.pricing_activities.is_empty()
            || !self.front_indices.is_empty()
            || !self.slope_indices.is_empty()
            || self
                .slope_paired
                .iter()
                .any(|resource| resource.has_costs())
            || !self.plugins.is_empty()
        {
            return f64::NEG_INFINITY;
        }
        if !self.has_costs() {
            return 0.;
        }
        let Some(state) = state else {
            return f64::NEG_INFINITY;
        };
        if opposite.invalid
            || opposite.count == 0
            || opposite.direction != Some(!forward)
            || state.suffix.is_none() != forward
            || self.check_state(state).is_err()
        {
            return f64::NEG_INFINITY;
        }
        let range = if forward {
            if state.numeric.as_slice() == self.initial {
                Range::point(0.)
            } else {
                dot(&opposite.coefficients, &state.numeric).subtract(
                    opposite
                        .initial_dot
                        .unwrap_or_else(|| dot(&opposite.coefficients, &self.initial)),
                )
            }
        } else if opposite.numeric.len() == self.initial.len()
            && opposite
                .numeric
                .iter()
                .zip(&self.initial)
                .all(|(x, &i)| *x == Range::point(i))
        {
            Range::point(0.)
        } else {
            let coefficients = &state.suffix.as_ref().unwrap().coefficients;
            let initial = coefficients
                .iter()
                .zip(&self.initial)
                .fold(Range::point(0.), |sum, (&a, &x)| {
                    sum.add(Range::point(a).multiply(Range::point(x)))
                });
            dot(coefficients, &opposite.numeric).subtract(initial)
        };
        let nonlinear = if forward {
            opposite.state_costs
        } else {
            state.suffix.as_ref().unwrap().state_costs.range()
        };
        let range = range.add(nonlinear);
        if range.lo.is_finite() {
            range.lo
        } else {
            f64::NEG_INFINITY
        }
    }
    pub(super) fn backward_penalty(
        &self,
        a: &Suffix,
        b: &Suffix,
        vertex: Option<usize>,
    ) -> Option<f64> {
        if a.coefficients == b.coefficients {
            return Some(0.);
        }
        let numeric = vertex
            .and_then(|vertex| self.route_domains.entry(vertex))
            .unwrap_or(&self.optimization.numeric);
        if let Some(gap) = self.exact_backward_penalty(a, b, numeric) {
            return Some(gap);
        }
        let ca: Vec<_> = a.coefficients.iter().copied().map(Range::point).collect();
        let cb: Vec<_> = b.coefficients.iter().copied().map(Range::point).collect();
        let separate = correction(&ca, numeric, &self.initial)
            .subtract(correction(&cb, numeric, &self.initial))
            .hi;
        // Both suffixes see the same entry state x, so in real arithmetic
        // the gap is sum((a_i - b_i) * (x_i - initial_i)): the reference's
        // max(0, x_a - x_b) * bound for a cumulative source bound. Each
        // suffix's binary64 dot product adds at most (n + 2) * eps * sum|c x|.
        let correlated = || {
            let mut gap = Range::point(0.);
            let mut magnitude = Range::point(0.);
            for (((&ai, &bi), x), &init) in a
                .coefficients
                .iter()
                .zip(&b.coefficients)
                .zip(numeric)
                .zip(&self.initial)
            {
                let delta = Range::point(ai).subtract(Range::point(bi));
                gap = gap.add(delta.multiply(x.subtract(Range::point(init))));
                let size = Range::point(x.lo.abs().max(x.hi.abs()).max(init.abs()));
                magnitude = magnitude
                    .add(Range::point(ai.abs()).multiply(size))
                    .add(Range::point(bi.abs()).multiply(size));
            }
            let eps = (numeric.len() as f64 + 2.) * f64::EPSILON;
            gap.add(magnitude.multiply(Range::point(2. * eps))).hi
        };
        let gap = separate.min(correlated());
        gap.is_finite().then_some(gap.max(0.))
    }

    fn exact_backward_penalty(&self, a: &Suffix, b: &Suffix, numeric: &[Range]) -> Option<f64> {
        if !self.optimization.exact_costs
            || !self.definitions.iter().all(|resource| {
                matches!(
                    resource,
                    CoupledResource::CustomResource { .. } | CoupledResource::CumulativeCost { .. }
                )
            })
        {
            return None;
        }
        let mut magnitude = Range::point(0.);
        let mut gap = Range::point(0.);
        for (((&a, &b), x), &initial) in a
            .coefficients
            .iter()
            .zip(&b.coefficients)
            .zip(numeric)
            .zip(&self.initial)
        {
            if !a.is_finite() || !b.is_finite() || a.fract() != 0. || b.fract() != 0. || !x.finite()
            {
                return None;
            }
            // exact_costs proves all reachable entry states are integers.
            // Remove propagation roundoff, not feasible integer states.
            let x = Range {
                lo: x.lo.ceil(),
                hi: x.hi.floor(),
            };
            if !x.finite() {
                return None;
            }
            let size = Range::point(x.lo.abs().max(x.hi.abs())).add(Range::point(initial.abs()));
            magnitude = magnitude.add(
                Range::point(a.abs())
                    .add(Range::point(b.abs()))
                    .multiply(size),
            );
            gap = gap.add(
                Range::point(a)
                    .subtract(Range::point(b))
                    .multiply(x.subtract(Range::point(initial))),
            );
        }
        // This absolute bound covers every partial sum in both dots, their
        // corrections and the difference. Within the integer lattice the
        // literal dot/subtract program equals the correlated expression.
        (magnitude.finite() && magnitude.hi <= (1u64 << 53) as f64 && gap.finite())
            .then_some(gap.hi.max(0.))
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/graph/coupled/kernel/bounds/coupled_hull_tests.rs"]
mod coupled_hull_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/graph/coupled/kernel/bounds/cost_envelope_tests.rs"]
mod cost_envelope_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/graph/coupled/kernel/bounds/pairing_tests.rs"]
mod pairing_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/graph/coupled/kernel/bounds/merge_tests.rs"]
mod merge_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/graph/coupled/kernel/bounds/backward_lattice_tests.rs"]
mod backward_lattice_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/graph/coupled/kernel/bounds/interval_tests.rs"]
mod interval_tests;
