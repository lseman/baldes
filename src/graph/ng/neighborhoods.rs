//! NG membership and local element coordinates shared by pricing and strengthening.
use super::{ElementSet, Graph, NG_MEMORY_CAPACITY};
use crate::{invalid, Result};

pub(super) struct Neighborhoods<const WORDS: usize> {
    pub(super) visited: Vec<Vec<usize>>,
    pub(super) member: Vec<ElementSet<WORDS>>,
    pub(super) local_elements: Vec<Vec<usize>>,
}

impl<const WORDS: usize> Neighborhoods<WORDS> {
    pub(super) fn new<const D: usize>(g: &Graph<D>) -> Result<Self> {
        let n = g.vertices.len();
        let mut visited = Vec::with_capacity(n);
        let mut member = Vec::with_capacity(n);
        let full_memory = (g.elementary || g.hard_walk_groups())
            .then(|| (0..g.element_count).collect::<ElementSet<WORDS>>());
        for v in &g.vertices {
            let events: ElementSet<WORDS> = v.elements.iter().copied().collect();
            let memory =
                full_memory.unwrap_or_else(|| events.union(&v.memory.iter().copied().collect()));
            visited.push(events.elements().collect::<Vec<_>>());
            member.push(memory);
        }

        // Each incident endpoint intersection is already in the vertex's own
        // memory. Only arc-specific elements can enlarge its local coordinates.
        let mut incoming = vec![ElementSet::<WORDS>::default(); n];
        let mut outgoing = incoming.clone();
        for a in &g.arcs {
            for &id in a.memory.iter().chain(&a.elements) {
                outgoing[a.tail].insert(id);
                incoming[a.head].insert(id);
            }
        }
        let mut local_elements = Vec::with_capacity(n);
        for v in 0..n {
            let own = member[v].union(&incoming[v].intersection(&outgoing[v]));
            let ids: Vec<_> = own.elements().collect();
            if ids.len() > NG_MEMORY_CAPACITY {
                return Err(invalid(format!(
                    "native NG local memory exceeds {NG_MEMORY_CAPACITY} elements"
                )));
            }
            local_elements.push(ids);
        }
        Ok(Self {
            visited,
            member,
            local_elements,
        })
    }
}
