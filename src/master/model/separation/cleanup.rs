//! Row protection and index remapping after cut removal.
use super::*;

/// Compact routing masters with aligned registry rows. More general models
/// retain their rows until all their row-indexed structures support remapping.
pub(in crate::master::model) fn supports_row_cleanup<const D: usize>(state: &State<D>) -> bool {
    state.retired_rows.is_empty()
        && state
            .cuts
            .as_ref()
            .is_some_and(|cuts| cuts.recourse.is_none() && cuts.knapsack_separator.is_none())
        && !state.oracles.is_empty()
        && state.master_variables.is_empty()
        && state.variable_boxes.is_empty()
        && state.grouped_variable_boxes.is_empty()
        && state.synchronized_services.is_empty()
        && state.fixed_routes.is_empty()
        && state.universe.is_none()
        && state.oracles.iter().all(|oracle| {
            oracle.activity_rows.is_empty()
                && oracle.presence_rows.is_empty()
                && oracle.knapsack_rows.is_empty()
                && oracle.resource_groups.is_empty()
        })
}

pub(in crate::master::model) fn protected_rows<const D: usize>(state: &State<D>) -> Vec<usize> {
    if !supports_row_cleanup(state) {
        return (0..state.shared_offset + state.shared_rows.len()).collect();
    }
    let Some(cuts) = &state.cuts else {
        return vec![];
    };
    let eligible: HashSet<_> = cuts.rows.iter().map(|&(_, row)| row).collect();
    (0..state.shared_offset)
        .chain(
            (0..state.shared_rows.len())
                .filter(|row| !eligible.contains(row))
                .map(|row| state.shared_offset + row),
        )
        .collect()
}

pub(in crate::master::model) fn dynamic_rows<const D: usize>(state: &State<D>) -> HashSet<usize> {
    state.cuts.as_ref().map_or_else(HashSet::new, |cuts| {
        cuts.rows
            .iter()
            .map(|&(_, row)| state.shared_offset + row)
            .chain(
                cuts.capacity_rows
                    .iter()
                    .map(|&(_, row)| state.shared_offset + row),
            )
            .collect()
    })
}

pub(in crate::master::model) fn remap_rows<const D: usize>(
    state: &mut State<D>,
    map: &[Option<usize>],
) -> Result<()> {
    let offset = state.shared_offset;
    let shared_map: Vec<_> = (0..state.shared_rows.len())
        .map(|row| {
            map.get(offset + row)
                .copied()
                .flatten()
                .and_then(|row| row.checked_sub(offset))
        })
        .collect();
    for oracle in &mut state.oracles {
        for (row, _) in &mut oracle.ryan_foster_rows {
            *row = shared_map
                .get(*row)
                .copied()
                .flatten()
                .ok_or_else(|| invalid("removed protected Ryan-Foster row"))?;
        }
        for (row, _) in &mut oracle.arc_set_branch_rows {
            *row = shared_map
                .get(*row)
                .copied()
                .flatten()
                .ok_or_else(|| invalid("removed protected arc-set branch row"))?;
        }
        for entries in Arc::make_mut(&mut oracle.network.arc_entries) {
            entries.retain_mut(|(row, _)| match shared_map.get(*row).copied().flatten() {
                Some(next) => {
                    *row = next;
                    true
                }
                None => false,
            });
        }
        Arc::make_mut(&mut oracle.network.route_entries).retain_mut(|(row, _)| {
            match shared_map.get(*row).copied().flatten() {
                Some(next) => {
                    *row = next;
                    true
                }
                None => false,
            }
        });
        oracle.nonlinear_rows.retain_mut(|(cut, row)| {
            match shared_map.get(*row).copied().flatten() {
                Some(next) => {
                    *row = next;
                    true
                }
                None => {
                    oracle.solver.cuts.retire(*cut);
                    false
                }
            }
        });
    }
    let cuts = state
        .cuts
        .as_mut()
        .ok_or_else(|| invalid("missing separation state"))?;
    let mut memories = Vec::with_capacity(cuts.memories.len());
    let mut kept = Vec::with_capacity(cuts.rows.len());
    for ((cut, row), memory) in cuts.rows.drain(..).zip(cuts.memories.drain(..)) {
        if let Some(next) = shared_map.get(row).copied().flatten() {
            kept.push((cut, next));
            memories.push(memory);
        } else {
            cuts.kpath_indices.remove(&cut);
        }
    }
    cuts.rows = kept;
    cuts.memories = memories;
    for (_, row) in &mut cuts.capacity_rows {
        *row = shared_map
            .get(*row)
            .copied()
            .flatten()
            .ok_or_else(|| invalid("removed protected capacity row"))?;
    }
    let mut row = 0;
    state.shared_rows.retain(|_| {
        let keep = shared_map[row].is_some();
        row += 1;
        keep
    });
    let mut row = 0;
    state.curvature_rows.retain(|_| {
        let keep = map.get(row).is_some_and(Option::is_some);
        row += 1;
        keep
    });
    let mut row = 0;
    state.rhs.retain(|_| {
        let keep = map.get(row).is_some_and(Option::is_some);
        row += 1;
        keep
    });
    Ok(())
}
