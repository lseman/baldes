//! Keep LP column indices aligned with column metadata after deletion.
use super::*;

/// The master preserves the relative order of surviving columns.
pub(super) fn columns(loaded: &mut Vec<Option<Column>>, out: &mut Output, map: &[Option<usize>]) {
    *loaded = std::mem::take(loaded)
        .into_iter()
        .zip(map)
        .filter_map(|(c, m)| m.map(|_| c))
        .collect();
    out.column_tags = out
        .column_tags
        .iter()
        .zip(map)
        .filter_map(|(&t, m)| m.map(|_| t))
        .collect();
    out.artificials = out.artificials.iter().filter_map(|&i| map[i]).collect();
}

/// Column-only cleanup leaves cut row indices unchanged.
pub(super) fn remove<M: LpMaster, C: Controller<M>>(
    master: &mut M,
    controller: &mut C,
    removed: &[usize],
    loaded: &mut Vec<Option<Column>>,
    out: &mut Output,
    cut_artificials: &mut Vec<(usize, usize)>,
) -> Result<()> {
    let (_, map) = master.remove_cuts(&[], removed)?;
    columns(loaded, out, &map);
    *cut_artificials = cut_artificials
        .iter()
        .filter_map(|&(r, c)| Some((r, map[c]?)))
        .collect();
    controller.remap_columns(&map)
}
