//! Physical arc-ID lookup. A prepared index borrows the graph it describes.
use super::{Arc, Graph};
use std::collections::HashMap;

pub(crate) struct ArcLookup<'a, const D: usize> {
    pub(super) graph: &'a Graph<D>,
    positions: Positions,
}

enum Positions {
    Direct,
    Dense,
    Sparse(HashMap<i32, usize>),
}

impl<const D: usize> Graph<D> {
    /// Prepare repeated ID lookups, preserving first-match order for sparse IDs.
    pub(crate) fn arc_lookup(&self) -> ArcLookup<'_, D> {
        let mut lookup = ArcLookup::new(self);
        lookup.prepare();
        lookup
    }

    /// Resolve a batch in first-match order. The count is a preallocation and
    /// work estimate; a missing ID rejects the whole batch.
    pub(crate) fn first_arc_positions(
        &self,
        mut ids: impl Iterator<Item = i32>,
        count: usize,
    ) -> Option<Vec<usize>> {
        let mut positions = Vec::with_capacity(count);
        // On sparse graphs a hash index costs several full linear scans.
        // Build it only when the first half of the batch already justifies it.
        let index_cost = self.arcs.len().saturating_mul(16);
        let mut inspected = 0usize;
        while let Some(id) = ids.next() {
            let position = self.arcs.iter().position(|arc| arc.id == id)?;
            positions.push(position);
            inspected = inspected.saturating_add(position + 1);
            if inspected >= index_cost && positions.len() < count / 2 {
                let lookup = self.arc_lookup();
                for id in ids {
                    positions.push(lookup.get(id)?.0);
                }
                break;
            }
        }
        Some(positions)
    }

    /// Index of the arc with this ID: the arc at index `id` when its ID
    /// matches, else the first arc carrying the ID.
    pub fn arc_position(&self, id: i32) -> Option<usize> {
        usize::try_from(id)
            .ok()
            .filter(|&index| self.arcs.get(index).is_some_and(|arc| arc.id == id))
            .or_else(|| self.arcs.iter().position(|arc| arc.id == id))
    }
}

impl<'a, const D: usize> ArcLookup<'a, D> {
    /// Start with direct lookups and no index allocation.
    pub(crate) fn new(graph: &'a Graph<D>) -> Self {
        Self {
            graph,
            positions: Positions::Direct,
        }
    }

    pub(crate) fn prepare(&mut self) {
        if !matches!(self.positions, Positions::Direct) {
            return;
        }
        self.positions = if self
            .graph
            .arcs
            .iter()
            .enumerate()
            .all(|(i, a)| usize::try_from(a.id) == Ok(i))
        {
            Positions::Dense
        } else {
            let mut positions = HashMap::with_capacity(self.graph.arcs.len());
            for (position, arc) in self.graph.arcs.iter().enumerate() {
                positions.entry(arc.id).or_insert(position);
            }
            Positions::Sparse(positions)
        };
    }

    pub(crate) fn get(&self, id: i32) -> Option<(usize, &'a Arc<D>)> {
        let position = match &self.positions {
            Positions::Direct => self.graph.arc_position(id)?,
            Positions::Dense => usize::try_from(id).ok()?,
            Positions::Sparse(positions) => *positions.get(&id)?,
        };
        Some((position, self.graph.arcs.get(position)?))
    }
}
