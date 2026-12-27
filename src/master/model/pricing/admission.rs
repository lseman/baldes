//! Compute lower estimates for additive and grouped pricing variables.
use super::*;

use crate::master::pricing::Envelopes;

pub(super) fn envelopes<const D: usize>(
    state: &State<D>,
    index: usize,
    offset: f64,
    duals: &[f64],
    tolerance: f64,
) -> Envelopes {
    let oracle = &state.oracles[index];
    let original_box = state.grouped_variable_boxes.get(&oracle.network.id);
    let arc_box = state.variable_boxes.get(&oracle.network.id);
    let finite = if let Some(groups) = original_box {
        grouped_variable_box(
            oracle,
            offset,
            groups,
            arc_box.map(Vec::as_slice),
            duals,
            state.shared_offset,
        )
    } else {
        arc_box.map_or_else(
            || required_nonnegative_box(oracle, offset),
            |bounds| finite_variable_box(oracle, offset, bounds),
        )
    };
    Envelopes {
        nonnegative: nonnegative_box(oracle, offset),
        finite,
        near_zero: near_zero_box(oracle, offset, tolerance),
        original: original_box.is_some(),
    }
}

/// Nonnegative orthant case of the native variable-bound pricing test.
/// No unit arc cap is assumed: non-elementary walks can repeat an arc.
fn additive<const D: usize>(oracle: &Oracle<D>) -> crate::master::pricing::Additive<'_, D> {
    crate::master::pricing::Additive {
        graph: &oracle.network.graph,
        costs: &oracle.costs,
        lower: oracle.network.multiplicity.lower,
        upper: oracle.multiplicity_upper(),
        supported: oracle.nonlinear_rows.is_empty()
            && oracle.knapsack_rows.is_empty()
            && oracle.presence_rows.is_empty()
            && oracle.resource_groups.is_empty()
            && oracle.ryan_foster_rows.is_empty()
            && oracle.arc_set_branch_rows.is_empty()
            && oracle.activity_rows.is_empty(),
    }
}
pub(super) fn nonnegative_box<const D: usize>(oracle: &Oracle<D>, offset: f64) -> bool {
    additive(oracle).nonnegative(offset)
}
pub(super) type BoxAdmission = crate::master::pricing::Estimate;

pub(super) fn finite_variable_box<const D: usize>(
    oracle: &Oracle<D>,
    offset: f64,
    bounds: &[crate::master::preprocessing::Bounds],
) -> Option<BoxAdmission> {
    if !offset.is_finite()
        || bounds.len() != oracle.costs.len()
        || oracle.costs.iter().any(|cost| !cost.is_finite())
        || !additive(oracle).supported
        || oracle.network.graph.has_coupled_resources()
    {
        return None;
    }
    let mut negative = crate::master::numerics::ExactSum::default();
    for (arc, (&cost, bounds)) in oracle.costs.iter().zip(bounds).enumerate() {
        if cost == 0. || oracle.solver.forbidden_arcs.get(arc) == Some(&true) {
            continue;
        }
        let selected = if cost < 0. {
            bounds.upper
        } else {
            bounds.lower
        };
        if !selected.is_finite() {
            return None;
        }
        negative.product_upper(-cost, selected)?;
    }
    negative.add(-offset)?;
    // Preserve negative remainders even when naive cancellation rounds them away.
    let lower = -negative.upper()?;
    box_correction(oracle, lower)
}

pub(super) fn grouped_variable_box<const D: usize>(
    oracle: &Oracle<D>,
    offset: f64,
    groups: &grouped_boxes::PreparedBox,
    arc_bounds: Option<&[crate::master::preprocessing::Bounds]>,
    duals: &[f64],
    shared_offset: usize,
) -> Option<BoxAdmission> {
    if oracle.network.graph.has_coupled_resources() {
        return grouped_boxes::coupled_admission(oracle, groups, duals, shared_offset);
    }
    if !offset.is_finite()
        || oracle.costs.len() != groups.caps.len()
        || groups
            .variables
            .iter()
            .any(|v| v.accumulated_resource.is_some())
        || oracle.costs.iter().any(|c| !c.is_finite())
        || !additive(oracle).supported
        || oracle.network.graph.has_coupled_resources()
    {
        return None;
    }
    let mut residual: Vec<_> = oracle
        .costs
        .iter()
        .map(|&cost| {
            let mut value = crate::master::numerics::ExactSum::default();
            value.add(-cost)?;
            Some(value)
        })
        .collect::<Option<_>>()?;
    let mut negative = crate::master::numerics::ExactSum::default();
    for variable in &groups.variables {
        let mut reduced = variable.cost;
        for &(row, a) in &variable.entries {
            reduced -= *duals.get(shared_offset.checked_add(row)?)? * a;
        }
        if !reduced.is_finite() {
            return None;
        }
        if reduced != 0. {
            let endpoint = if reduced < 0. {
                variable.bounds.upper
            } else {
                variable.bounds.lower
            };
            if !endpoint.is_finite() {
                return None;
            }
            negative.product_upper(-reduced, endpoint)?;
        }
        for &(arc, a) in &variable.arcs {
            residual[arc].product_upper(reduced, a)?;
        }
    }
    for (arc, value) in residual.iter().enumerate() {
        if oracle.solver.forbidden_arcs.get(arc) == Some(&true) {
            continue;
        }
        let cost = -value.upper()?;
        if cost == 0. {
            continue;
        }
        let lower = arc_bounds.map_or(0., |b| b[arc].lower.max(0.));
        let upper = arc_bounds.map_or(groups.caps[arc], |b| b[arc].upper.min(groups.caps[arc]));
        let endpoint = if cost < 0. { upper } else { lower };
        if !endpoint.is_finite() {
            return None;
        }
        negative.product_upper(-cost, endpoint)?;
    }
    negative.add(-offset)?;
    box_correction(oracle, -negative.upper()?)
}

/// Native's implicit [0,infinity] variable box gives a lower estimate,
/// including the route offset and required quantity. A first feasible route cannot be replaced
/// by zero selection; every such estimate goes through the master-gap gate.
pub(super) fn required_nonnegative_box<const D: usize>(
    oracle: &Oracle<D>,
    offset: f64,
) -> Option<BoxAdmission> {
    additive(oracle).required(offset)
}
pub(super) fn box_correction<const D: usize>(
    oracle: &Oracle<D>,
    lower: f64,
) -> Option<BoxAdmission> {
    BoxAdmission::contribution(
        lower,
        oracle.network.multiplicity.lower,
        oracle.multiplicity_upper(),
    )
}

/// Native cost sign precision is 1e-6. Unlike snapping those costs to zero,
/// retain a lower estimate covering every walk in the actual pricing domain.
pub(super) fn near_zero_box<const D: usize>(
    oracle: &Oracle<D>,
    offset: f64,
    tolerance: f64,
) -> Option<BoxAdmission> {
    additive(oracle).near_zero(offset, tolerance)
}
