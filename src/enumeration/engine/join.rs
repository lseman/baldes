//! Reconstruct physical paths and evaluate crossing pairs in canonical order.
use super::*;

pub(super) fn crossing_cost<const D: usize>(
    g: &Graph<D>,
    cuts: Option<CutTables>,
    consumption: bool,
    f: &Label<D>,
    b: &Label<D>,
) -> Result<Option<(f64, f64)>> {
    let mut correction = 0.;
    if let Some(kernel) = g.coupled_kernel() {
        let forward = f
            .coupled_state
            .as_deref()
            .ok_or_else(|| invalid("missing coupled crossing state"))?;
        let backward = b
            .coupled_state
            .as_deref()
            .ok_or_else(|| invalid("missing coupled suffix state"))?;
        if kernel.has_costs() {
            let Some((reduced, original)) = coupled_canonical_join(g, forward, backward)? else {
                return Ok(None);
            };
            let cost = match cuts {
                Some(c) => c.join(g, consumption, f, b, reduced)?,
                None => reduced,
            };
            return checked_cost(cost, original);
        }
        let value = if consumption {
            kernel.join_reversed(forward, backward)?
        } else {
            kernel.join(forward, backward)?
        };
        let Some(value) = value else { return Ok(None) };
        correction = value;
    }
    let reduced = f.reduced_cost + b.reduced_cost;
    let cost = match cuts {
        Some(c) => c.join(g, consumption, f, b, (reduced + 0.) + 0.)?,
        None => reduced,
    };
    checked_cost(
        cost + correction,
        f.original_cost + b.original_cost + correction,
    )
}

fn checked_cost(cost: f64, original: f64) -> Result<Option<(f64, f64)>> {
    if !cost.is_finite() || !original.is_finite() {
        return Err(incomplete("enumeration join cost overflow"));
    }
    Ok(Some((cost, original)))
}

/// Physical identities and canonical arc order are retained independently of
/// function-front normalization and the direction used to construct labels.
pub(super) fn terminal_arc_path<const D: usize>(
    label: &Label<D>,
    arena: &[Label<D>],
    forward: bool,
) -> Vec<usize> {
    let mut arcs = Vec::new();
    let mut label = label;
    loop {
        if let Some(arc) = label.arc {
            arcs.push(arc);
        }
        let Some(parent) = label.parent else {
            break;
        };
        label = &arena[parent];
    }
    if forward {
        arcs.reverse();
    }
    arcs
}

pub(super) fn crossing_arc_path<const D: usize>(
    forward: &Label<D>,
    backward: &Label<D>,
    forward_arena: &[Label<D>],
    backward_arena: &[Label<D>],
    consumption: bool,
    reverse: &[usize],
) -> Vec<usize> {
    let mut arcs = terminal_arc_path(forward, forward_arena, true);
    let suffix = terminal_arc_path(backward, backward_arena, false);
    if consumption {
        arcs.extend(suffix.into_iter().map(|arc| reverse[arc]));
    } else {
        arcs.extend(suffix);
    }
    arcs
}

/// Combine the retained scalar and resource costs for a joined route.
pub(super) fn coupled_canonical_join<const D: usize>(
    g: &Graph<D>,
    forward: &crate::graph::coupled::CoupledLabelState,
    backward: &crate::graph::coupled::CoupledLabelState,
) -> Result<Option<(f64, f64)>> {
    let kernel = g
        .coupled_kernel()
        .ok_or_else(|| invalid("missing coupled join kernel"))?;
    let Some((resource, original_resource)) = kernel.join_objective_costs(forward, backward)?
    else {
        return Ok(None);
    };
    let mut reduced = forward
        .scalar_reduced_cost()
        .ok_or_else(|| invalid("missing coupled forward scalar accounting"))?;
    let mut original = forward
        .scalar_original_cost()
        .ok_or_else(|| invalid("missing coupled forward scalar accounting"))?;
    if kernel.machine_paired_join_complete() {
        reduced += backward
            .scalar_reduced_cost()
            .ok_or_else(|| invalid("missing coupled backward scalar accounting"))?;
        reduced += 0.;
        original += backward
            .scalar_original_cost()
            .ok_or_else(|| invalid("missing coupled backward scalar accounting"))?;
    } else {
        for arc in kernel.suffix_arcs(backward) {
            reduced += g.arcs[arc].reduced_cost;
            original += g.arcs[arc].cost;
            if !reduced.is_finite() || !original.is_finite() {
                return Err(incomplete("coupled enumeration base cost overflow"));
            }
        }
    }
    reduced += resource;
    original += original_resource;
    if !reduced.is_finite() || !original.is_finite() {
        return Err(incomplete("coupled enumeration objective overflow"));
    }
    Ok(Some((reduced, original)))
}
