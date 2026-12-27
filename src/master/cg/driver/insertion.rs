//! Install priced batches and original-domain feasibility columns.
use super::*;

/// Preserve pricing batch order. Identities become visible to later batches
/// only after the current batch is accepted.
pub(super) fn append<M: LpMaster, C: Controller<M>>(
    master: &mut M,
    controller: &C,
    state: &mut MasterState,
    pending: Vec<Vec<(ColumnKey, Column)>>,
    raw: &[f64],
    insert_non_negative: bool,
    insertion_tolerance: f64,
) -> Result<usize> {
    let first = state.loaded.len();
    for batch in pending {
        let mut identities = vec![];
        for (identity, column) in batch {
            if !column.acceptable
                || (!insert_non_negative
                    && master_reduced_cost(&column, raw) >= -insertion_tolerance)
            {
                continue;
            }
            if state.seen.contains(&identity) {
                continue;
            }
            state.out.column_tags.push(column.tag);
            state.out.inserted_tags.push(column.tag);
            state.loaded.push(Some(column));
            identities.push(identity);
        }
        state.seen.extend(identities);
    }
    // One master append for the round, in insertion order.
    let added: Vec<(f64, &[(usize, f64)])> = state.loaded[first..]
        .iter()
        .map(|c| c.as_ref().map(|c| (c.cost, c.entries.as_slice())).unwrap())
        .collect();
    let added_indices = master.add_columns(&added)?;
    for index in added_indices {
        apply_column_cap(
            master,
            controller,
            index,
            state.loaded[index].as_ref().unwrap().tag,
        )?;
    }
    Ok(state.loaded.len() - first)
}

pub(super) fn restore<M: LpMaster, C: Controller<M>>(
    master: &mut M,
    controller: &mut C,
    state: &mut MasterState,
    raw: &[f64],
) -> Result<bool> {
    let mut present: HashSet<_> = state
        .loaded
        .iter()
        .flatten()
        .map(Column::signature)
        .collect();
    let restored = controller.restore_feasible_columns(raw)?;
    let mut inserted = 0;
    for column in restored {
        if !column.acceptable {
            continue;
        }
        let identity = column.signature();
        if !present.insert(identity.clone()) {
            continue;
        }
        let index = master.add_column(column.cost, &column.entries)?;
        apply_column_cap(master, controller, index, column.tag)?;
        state.seen.insert(identity.clone());
        if state.pool_seen.insert(identity) {
            state.pool.push(column.clone());
        }
        state.out.column_tags.push(column.tag);
        state.out.inserted_tags.push(column.tag);
        state.loaded.push(Some(column));
        inserted += 1;
    }
    Ok(inserted > 0)
}
