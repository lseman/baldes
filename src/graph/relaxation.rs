//! Dynamic NG cycle strengthening, preserving native path/cycle priority.
use super::{ng::local_elements, Graph};
use crate::{invalid, Result};
use std::{borrow::Cow, collections::BTreeSet};
#[derive(Clone, Debug)]
pub struct FractionalPath {
    pub arcs: Vec<i32>,
    pub value: f64,
}
#[derive(Clone, Debug)]
pub struct Cycle {
    pub arcs: Vec<usize>,
    pub element: usize,
    pub begin: usize,
    pub end: usize,
    pub covered: bool,
}
#[derive(Clone, Debug)]
pub struct Controls {
    pub mode: i32,
    pub max_vertex_size: usize,
    pub max_average_size: usize,
    pub max_columns: usize,
    pub max_cycle_size: i32,
    pub mirror: bool,
}
impl Default for Controls {
    fn default() -> Self {
        Self {
            mode: 1,
            max_vertex_size: 15,
            max_average_size: 15,
            max_columns: 100,
            max_cycle_size: 5,
            mirror: false,
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct Counts {
    pub columns_forbidden: usize,
    pub phase_one: usize,
    pub phase_two: usize,
    pub non_elementary: usize,
    pub elementary: usize,
}
pub fn cycles<const D: usize>(g: &Graph<D>, path: &[i32]) -> Result<Vec<Cycle>> {
    path_cycles(g, path, |id| g.arcs.iter().position(|a| a.id == id))
}

fn path_cycles<const D: usize>(
    g: &Graph<D>,
    path: &[i32],
    arc_position: impl Fn(i32) -> Option<usize>,
) -> Result<Vec<Cycle>> {
    let physical: Vec<_> = path
        .iter()
        .map(|&id| arc_position(id).ok_or_else(|| invalid("unknown NG path arc")))
        .collect::<Result<_>>()?;
    let mut last = vec![None; g.element_count];
    let mut entered = Vec::new();
    let mut cycles = vec![];
    for (position, &id) in physical.iter().enumerate() {
        let a = &g.arcs[id];
        for &e in &g.vertices[a.tail].elements {
            last[e] = Some(position);
        }
        entered.clear();
        entered.extend_from_slice(&g.vertices[a.head].elements);
        entered.extend_from_slice(&a.elements);
        entered.sort_unstable();
        entered.dedup();
        for &e in &entered {
            if let Some(previous) = last[e] {
                if previous != position {
                    cycles.push(Cycle {
                        arcs: physical[previous..=position].to_vec(),
                        element: e,
                        begin: previous,
                        end: position,
                        covered: false,
                    });
                }
            }
            last[e] = Some(position);
        }
    }
    Ok(cycles)
}
pub fn strengthen<const D: usize>(
    g: &mut Graph<D>,
    paths: &[FractionalPath],
    controls: &Controls,
) -> Result<Counts> {
    let (counts, updated) = strengthened_graph(g, paths, controls)?;
    if let Some(updated) = updated {
        *g = updated;
    }
    Ok(counts)
}

/// Return a replacement only when the selected cycles change a memory and the
/// resulting neighborhoods fit. Callers can retain their original memories before installing it.
pub(crate) fn strengthened_graph<const D: usize>(
    g: &Graph<D>,
    paths: &[FractionalPath],
    controls: &Controls,
) -> Result<(Counts, Option<Graph<D>>)> {
    let mut counts = Counts::default();
    let mut neighbourhood: Vec<BTreeSet<usize>> = local_elements(g)?
        .into_iter()
        .map(|row| row.into_iter().collect())
        .collect();
    if controls.mode == 1 {
        let smallest = neighbourhood
            .iter()
            .map(BTreeSet::len)
            .min()
            .unwrap_or(controls.max_vertex_size);
        let total: usize = neighbourhood.iter().map(BTreeSet::len).sum();
        if smallest >= controls.max_vertex_size
            || total / g.vertices.len() >= controls.max_average_size
        {
            return Ok((counts, None));
        }
    }
    let mut candidate = Cow::Borrowed(g);
    // Native mirrors through MsArc's reverse pointer, the split-depot reversal
    // (source arcs pair with sink arcs) used by symmetric execution.
    let reverse = if controls.mirror && controls.mode != 1 {
        Some(
            super::symmetry::reverse_arcs(g)
                .ok_or_else(|| invalid("NG mirror requires reverse arcs"))?,
        )
    } else {
        None
    };
    let mut order: Vec<_> = (0..paths.len()).collect();
    order.sort_by(|&a, &b| {
        let x = &paths[a];
        let y = &paths[b];
        if x.value > y.value + 1e-6 {
            std::cmp::Ordering::Less
        } else if x.value < y.value - 1e-6 {
            std::cmp::Ordering::Greater
        } else {
            x.arcs.cmp(&y.arcs)
        }
    });
    if order.is_empty() {
        return Ok((counts, None));
    }
    let lookup = g.arc_lookup();
    for index in order {
        let mut cycles = path_cycles(g, &paths[index].arcs, |id| {
            lookup.get(id).map(|(position, _)| position)
        })?;
        if cycles.is_empty() {
            counts.elementary += 1;
            continue;
        }
        counts.non_elementary += 1;
        if counts.columns_forbidden >= controls.max_columns {
            continue;
        }
        cycles.sort_by_key(|c| c.arcs.len());
        let mut forbidden = 0;
        let mut selected_phase = 0;
        for phase in 1..=2 {
            for c in 0..cycles.len() {
                if phase == 1 && (controls.max_cycle_size as usize) <= cycles[c].arcs.len() {
                    break;
                }
                let covered = (0..c).any(|i| {
                    cycles[c].begin <= cycles[i].begin
                        && cycles[i].end <= cycles[c].end
                        && cycles[i].covered
                });
                if covered {
                    cycles[c].covered = true;
                }
                if cycles[c].covered {
                    continue;
                }
                let cycle = &cycles[c];
                let e = cycle.element;
                let mut members: BTreeSet<_> =
                    cycle.arcs.iter().skip(1).map(|&a| g.arcs[a].tail).collect();
                let first = &g.arcs[cycle.arcs[0]];
                let last = &g.arcs[*cycle.arcs.last().unwrap()];
                if g.vertices[first.tail].elements.contains(&e) {
                    members.insert(first.tail);
                }
                if g.vertices[last.head].elements.contains(&e) {
                    members.insert(last.head);
                }
                if members.iter().any(|&v| {
                    neighbourhood[v].len() == controls.max_vertex_size
                        && !neighbourhood[v].contains(&e)
                }) {
                    continue;
                }
                for &v in &members {
                    neighbourhood[v].insert(e);
                    if controls.mode == 1 && !candidate.vertices[v].memory.contains(&e) {
                        candidate.to_mut().edit().vertices[v].memory.push(e);
                    }
                }
                if controls.mode != 1 {
                    for &id in &cycle.arcs {
                        if !candidate.arcs[id].memory.contains(&e) {
                            candidate.to_mut().edit().arcs[id].memory.push(e);
                        }
                        if let Some(reverse) = &reverse {
                            let r = reverse[id];
                            if !candidate.arcs[r].memory.contains(&e) {
                                candidate.to_mut().edit().arcs[r].memory.push(e);
                            }
                        }
                    }
                }
                cycles[c].covered = true;
                forbidden += 1;
                selected_phase = phase;
                if phase == 2 {
                    break;
                }
            }
            if forbidden > 0 {
                break;
            }
        }
        if forbidden > 0 {
            counts.columns_forbidden += 1;
            if selected_phase == 1 {
                counts.phase_one += 1;
            } else {
                counts.phase_two += 1;
            }
        }
    }
    if let Cow::Owned(updated) = candidate {
        if local_elements(&updated).is_err() {
            counts.columns_forbidden = 0;
            return Ok((counts, None));
        }
        return Ok((counts, Some(updated)));
    }
    Ok((counts, None))
}
/// NG memories from a distance matrix (native
/// initializeNGmemoriesFromDistanceMatrix): each element's `size` nearest
/// elements, stable distance/id ties. Nothing is written unless every vertex
/// and arc memory is empty.
pub fn initialize_distances<const D: usize>(
    g: &mut Graph<D>,
    distances: &[f64],
    size: usize,
) -> Result<bool> {
    let n = g.element_count;
    if distances.len()
        != n.checked_mul(n)
            .ok_or_else(|| invalid("NG distance dimension overflow"))?
        || distances.iter().any(|x| x.is_nan())
    {
        return Err(invalid("NG set distance dimensions/value"));
    }
    if n == 0
        || g.vertices.iter().any(|v| !v.memory.is_empty())
        || g.arcs.iter().any(|a| !a.memory.is_empty())
    {
        return Ok(false);
    }
    let neighbourhood: Vec<_> = distances
        .chunks_exact(n)
        .map(|row| super::ng::nearest_elements(n, size, None, |id| row[id]))
        .collect();
    let mut changed = false;
    for vertex in &mut g.edit().vertices {
        let mut memory = BTreeSet::new();
        for &e in &vertex.elements {
            memory.extend(&neighbourhood[e]);
        }
        vertex.memory = memory.into_iter().collect();
        changed |= !vertex.memory.is_empty();
    }
    for arc in &mut g.edit().arcs {
        let mut memory = BTreeSet::new();
        for &e in &arc.elements {
            memory.extend(&neighbourhood[e]);
        }
        arc.memory = memory.into_iter().collect();
        changed |= !arc.memory.is_empty();
    }
    Ok(changed)
}

#[cfg(test)]
#[path = "../../tests/unit/graph/relaxation/tests.rs"]
mod tests;
