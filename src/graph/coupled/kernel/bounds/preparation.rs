//! Graph-wide continuation limits and numeric resource domains.
use super::super::dependency_order::DependencyOrder;
use super::*;

/// One finite continuation horizon for numeric bounds and signed dominance.
/// NG memory alone does not bound a walk through group-free vertices.
pub(in super::super) fn completion_hops<const D: usize>(g: &Graph<D>) -> Option<usize> {
    let simple_hops = g.vertices.len().saturating_sub(1);
    let elementary_hops = (g.elementary
        && g.vertices
            .iter()
            .enumerate()
            .all(|(v, x)| v == g.source || v == g.sink || !x.elements.is_empty()))
    .then_some(simple_hops);
    let mut hops = [g.max_route_arcs(), elementary_hops]
        .into_iter()
        .flatten()
        .reduce(usize::min);
    // Only scan the physical topology when cumulative resources need a
    // finite hop proof and the existing bound could be improved by a DAG.
    if hops.map_or(true, |bound| bound > simple_hops) && g.is_acyclic() {
        hops = Some(simple_hops);
    }
    hops
}

#[derive(Clone, Debug, PartialEq)]
pub(in super::super) struct PreparedBounds {
    pub continuation_hops: Option<usize>,
    pub numeric: Vec<Range>,
    pub weights: Vec<Range>,
    pub dependency_order: DependencyOrder,
    pub exact_costs: bool,
}
impl PreparedBounds {
    pub fn new<const D: usize>(
        g: &Graph<D>,
        definitions: &[CoupledResource],
        slots: &[Option<usize>],
        initial: &[f64],
    ) -> Self {
        // Full elementarity only bounds physical visits when every nonterminal
        // owns an element. Group-free vertices may otherwise repeat forever.
        let needs_hop_bounds = definitions.iter().any(|definition| {
            matches!(
                definition,
                CoupledResource::CumulativeCost { .. } | CoupledResource::CustomResource { .. }
            )
        });
        let hops = needs_hop_bounds.then(|| completion_hops(g)).flatten();
        // Use a floating count only when it is exact. Larger route caps retain
        // conservative unbounded domains instead of underestimating a visit
        // count after an integer-to-f64 conversion.
        let hop_count = hops.and_then(|count| {
            let value = count as f64;
            ((value as u128) == count as u128).then_some(value)
        });
        let mut numeric: Vec<_> = initial.iter().copied().map(Range::point).collect();
        let mut weights = vec![Range::point(0.); initial.len()];
        let mut exact_costs = true;
        let mut total_cost = Range::point(0.);
        for (r, definition) in definitions.iter().enumerate() {
            match definition {
                CoupledResource::CumulativeCost {
                    increments,
                    weights: w,
                    source_upper,
                    ..
                }
                | CoupledResource::CustomResource {
                    increments,
                    weights: w,
                    backward_bound: source_upper,
                    ..
                } => {
                    let i = slots[r].unwrap();
                    let initial = initial[i];
                    let (min, max) = increments
                        .iter()
                        .fold((0f64, 0f64), |(min, max), &x| (min.min(x), max.max(x)));
                    let integral =
                        initial.fract() == 0. && increments.iter().all(|x| x.fract() == 0.);
                    let domain = hop_count.map(|count| {
                        let exact_sum = Range::point(initial)
                            .add(Range { lo: min, hi: max }.multiply(Range::point(count)));
                        let absolute =
                            Range::point(min.abs().max(max.abs())).multiply(Range::point(count));
                        exact_sum.with_sum_roundoff(absolute, count)
                    });
                    let finite_domain = domain.filter(|range| range.finite());
                    let exact = integral
                        && finite_domain
                            .is_some_and(|d| d.lo.abs().max(d.hi.abs()) <= 4_503_599_627_370_496.);
                    numeric[i] = if let Some(domain) = finite_domain {
                        domain
                    } else {
                        Range {
                            lo: if min >= 0. {
                                initial
                            } else {
                                f64::NEG_INFINITY
                            },
                            hi: if max <= 0. { initial } else { f64::INFINITY },
                        }
                    };
                    // The source bound promises that no prefix adds more than
                    // it, which bounds a backward label's entry state (the
                    // reference's backward max(0, x_a - x_b) * bound).
                    if let Some(k) = source_upper {
                        if min >= 0. && w.iter().all(|&x| x >= 0.) {
                            if let Some(hi) = crate::core::rounding::add_up(initial, *k) {
                                numeric[i].hi = numeric[i].hi.min(hi);
                            }
                        }
                    }
                    let (min, max) = w
                        .iter()
                        .fold((0f64, 0f64), |(min, max), &x| (min.min(x), max.max(x)));
                    weights[i] = hop_count.map_or(
                        Range {
                            lo: if min == 0. { 0. } else { f64::NEG_INFINITY },
                            hi: if max == 0. { 0. } else { f64::INFINITY },
                        },
                        |h| Range { lo: min, hi: max }.multiply(Range::point(h)),
                    );
                    let exact = exact && w.iter().all(|x| x.fract() == 0.);
                    exact_costs &= exact;
                    if let (true, Some(h)) = (exact, hop_count) {
                        let abs = numeric[i].lo.abs().max(numeric[i].hi.abs());
                        total_cost = total_cost.add(
                            Range::point(abs)
                                .multiply(Range::point(min.abs().max(max.abs())))
                                .multiply(Range::point(h)),
                        );
                    }
                }
                CoupledResource::Dependent { bounds, .. }
                | CoupledResource::PiecewiseLinearDependent { bounds, .. }
                | CoupledResource::PiecewiseLinearResource { bounds, .. }
                | CoupledResource::EncodedPiecewiseLinearResource { bounds, .. }
                | CoupledResource::EncodedPiecewiseLinearDependent { bounds, .. } => {
                    numeric[slots[r].unwrap()] = Range {
                        lo: bounds.lower,
                        hi: bounds.upper,
                    };
                }
                _ => {}
            }
        }
        exact_costs &= total_cost.finite() && total_cost.hi <= 4_503_599_627_370_496.;
        let dependency_order = DependencyOrder::prepare(definitions, slots, &numeric);
        Self {
            continuation_hops: hops,
            numeric,
            weights,
            dependency_order,
            exact_costs,
        }
    }
}
