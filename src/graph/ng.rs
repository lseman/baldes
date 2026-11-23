//! Remembered element sets, arc NG information and NG transitions.
//! The highest native local coordinate is reserved, so each vertex holds at most
//! `NG_MEMORY_CAPACITY` live elements: 15 by default, 31 with `ng-memory-31`
//! and 63 with `ng-memory-63` (the larger size wins when both are enabled).
use super::Graph;
use crate::Result;
mod neighborhoods;
mod sets;
use neighborhoods::Neighborhoods;
use sets::ElementSet;

/// Select NG element IDs in unspecified order. An explicit own element ranks
/// first, followed by distance and then element ID to break ties.
pub(crate) fn nearest_elements(
    count: usize,
    limit: usize,
    own: Option<usize>,
    distance: impl Fn(usize) -> f64,
) -> Vec<usize> {
    if limit >= count {
        return (0..count).collect();
    }
    if limit == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<_> = (0..count).map(|id| (id, distance(id))).collect();
    let (nearest, _, _) = ranked.select_nth_unstable_by(limit, |&(a, da), &(b, db)| {
        (Some(a) != own)
            .cmp(&(Some(b) != own))
            .then_with(|| da.total_cmp(&db))
            .then(a.cmp(&b))
    });
    nearest.iter().map(|&(id, _)| id).collect()
}

/// Local NG memory word of a label.
#[cfg(feature = "ng-memory-63")]
pub type NgMask = u64;
/// Local NG memory word of a label.
#[cfg(all(feature = "ng-memory-31", not(feature = "ng-memory-63")))]
pub type NgMask = u32;
/// Local NG memory word of a label.
#[cfg(not(any(feature = "ng-memory-31", feature = "ng-memory-63")))]
pub type NgMask = u16;
/// Live elements per vertex; the highest bit of `NgMask` is reserved.
pub const NG_MEMORY_CAPACITY: usize = NgMask::BITS as usize - 1;
const RESERVED: NgMask = 1 << NG_MEMORY_CAPACITY;
#[derive(Clone, Debug, Default)]
pub struct Transition {
    pub forbidden: NgMask,
    pub base: NgMask,
    pub transfer: Vec<(u8, u8)>,
}
impl Transition {
    pub fn extend(&self, before: NgMask, vertex_bits: NgMask) -> Option<NgMask> {
        if before & self.forbidden != 0 {
            return None;
        }
        let mut next = self.base;
        for &(source, target) in &self.transfer {
            let target: NgMask = 1 << target;
            next = (next & !target)
                | if before & (1 << source) != 0 {
                    target
                } else {
                    0
                };
        }
        Some((next | vertex_bits) & !RESERVED)
    }
}
fn skips_ng_memory<const D: usize>(g: &Graph<D>) -> bool {
    g.max_route_arcs().is_some() && !g.hard_walk_groups()
}

/// Compute the validated local coordinates without building pricing transitions.
pub(super) fn local_elements<const D: usize>(g: &Graph<D>) -> Result<Vec<Vec<usize>>> {
    g.validate()?;
    if skips_ng_memory(g) {
        return Ok(vec![vec![]; g.vertices.len()]);
    }
    // Graph validation caps the global domain at 1,024 elements.
    Ok(Neighborhoods::<8>::new(g)?.local_elements)
}

#[derive(Clone, Debug)]
pub struct PreparedNg {
    pub vertex_bits: Vec<NgMask>,
    pub local_elements: Vec<Vec<usize>>,
    pub forward: Vec<Transition>,
    pub backward: Vec<Transition>,
}
impl PreparedNg {
    pub fn new<const D: usize>(g: &Graph<D>) -> Result<Self> {
        g.validate()?;
        let n = g.vertices.len();
        if skips_ng_memory(g) {
            return Ok(Self {
                vertex_bits: vec![0; n],
                local_elements: vec![vec![]; n],
                forward: vec![Transition::default(); g.arcs.len()],
                backward: vec![Transition::default(); g.arcs.len()],
            });
        }
        match g.element_count {
            0..=128 => Self::prepare::<D, 1>(g),
            129..=256 => Self::prepare::<D, 2>(g),
            _ => Self::prepare::<D, 8>(g),
        }
    }

    fn prepare<const D: usize, const WORDS: usize>(g: &Graph<D>) -> Result<Self> {
        let Neighborhoods {
            visited,
            member,
            local_elements,
        } = Neighborhoods::<WORDS>::new(g)?;
        let mut positions = Vec::with_capacity(local_elements.len());
        let mut vertex_bits = Vec::with_capacity(local_elements.len());
        for (v, ids) in local_elements.iter().enumerate() {
            let mut row = vec![None; g.element_count];
            for (i, &id) in ids.iter().enumerate() {
                row[id] = Some(i as u8);
            }
            vertex_bits.push(project(&visited[v], &row));
            positions.push(row);
        }

        let mut forward = Vec::with_capacity(g.arcs.len());
        let mut backward = Vec::with_capacity(g.arcs.len());
        for a in &g.arcs {
            let tail = &positions[a.tail];
            let head = &positions[a.head];
            let mut keep = member[a.tail].intersection(&member[a.head]);
            for &id in a.elements.iter().chain(&a.memory) {
                keep.insert(id);
            }
            let head_base = project(&a.elements, head);
            let tail_base = project(&a.elements, tail);
            let mut forward_arc = Transition {
                base: head_base,
                forbidden: project(&visited[a.head], tail) | tail_base,
                transfer: Vec::new(),
            };
            let mut backward_arc = Transition {
                base: tail_base,
                forbidden: project(&visited[a.tail], head) | head_base,
                transfer: Vec::new(),
            };
            let head_seen = vertex_bits[a.head] | head_base;
            let tail_seen = vertex_bits[a.tail] | tail_base;
            for id in keep.elements() {
                if let (Some(i), Some(j)) = (tail[id], head[id]) {
                    if head_seen & (1 << j) == 0 {
                        forward_arc.transfer.push((i, j));
                    }
                    if tail_seen & (1 << i) == 0 {
                        backward_arc.transfer.push((j, i));
                    }
                }
            }
            forward.push(forward_arc);
            backward.push(backward_arc);
        }
        Ok(Self {
            local_elements,
            forward,
            backward,
            vertex_bits,
        })
    }
}

fn project(events: &[usize], positions: &[Option<u8>]) -> NgMask {
    events
        .iter()
        .filter_map(|&id| positions[id])
        .fold(0, |mask, bit| mask | (1 << bit))
}

#[cfg(test)]
#[path = "../../tests/unit/graph/ng_preparation_tests.rs"]
mod tests;
