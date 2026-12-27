//! Replay physical routes against the current pricing relaxation.
mod search;

use super::Solver;
use crate::graph::{lookup::ArcLookup, ng::PreparedNg};
use crate::{invalid, Result};

/// Checks multiple routes against the same graph and branch restrictions.
/// NG transitions are prepared on first use. A second replay also prepares
/// an arc-ID index for graphs whose IDs differ from their storage positions.
pub struct RouteRelaxation<'a, const D: usize> {
    solver: &'a Solver<D>,
    ng: Option<PreparedNg>,
    lookup: ArcLookup<'a, D>,
}

impl<const D: usize> Solver<D> {
    /// Borrow the current relaxation to check a batch of physical routes.
    pub fn route_relaxation(&self) -> RouteRelaxation<'_, D> {
        RouteRelaxation {
            solver: self,
            ng: None,
            lookup: ArcLookup::new(&self.graph),
        }
    }

    /// Whether a route (vertices and physical arc IDs in path order) satisfies
    /// the current relaxation. For repeated calls use [`Self::route_relaxation`].
    pub fn route_satisfies_relaxation(&self, vertices: &[i32], arcs: &[i32]) -> Result<bool> {
        self.route_relaxation().accepts(vertices, arcs)
    }
}

impl<const D: usize> RouteRelaxation<'_, D> {
    /// Check the NG, branch and relaxed selection restrictions for a physical path.
    pub fn accepts(&mut self, vertices: &[i32], arcs: &[i32]) -> Result<bool> {
        self.accepts_in_domain(vertices, arcs, true)
    }

    /// Replay originally feasible fixed routes, even if a later branch contradicts them.
    #[cfg(feature = "clp")]
    pub(crate) fn accepts_without_branches(
        &mut self,
        vertices: &[i32],
        arcs: &[i32],
    ) -> Result<bool> {
        self.accepts_in_domain(vertices, arcs, false)
    }

    fn accepts_in_domain(
        &mut self,
        vertices: &[i32],
        arcs: &[i32],
        enforce_branches: bool,
    ) -> Result<bool> {
        if self
            .solver
            .graph
            .max_route_arcs()
            .is_some_and(|limit| arcs.len() > limit)
        {
            return Ok(false);
        }
        if vertices.len() != arcs.len() + 1 {
            return Err(invalid("route node/arc dimensions"));
        }
        if enforce_branches
            && self.solver.ryan_foster.iter().any(|c| {
                !c.satisfied_by(vertices.iter().map(|&v| v as usize))
                    || !c.elementary_on_pair(vertices.iter().map(|&v| v as usize))
            })
        {
            return Ok(false);
        }
        if enforce_branches
            && self
                .solver
                .arc_set_branches
                .iter()
                .any(|c| !c.satisfied_by(arcs.iter().copied()))
        {
            return Ok(false);
        }

        let graph = &self.solver.graph;
        let ng = match &self.ng {
            Some(ng) => {
                self.lookup.prepare();
                ng
            }
            None => self.ng.insert(PreparedNg::new(graph)?),
        };
        // The dimension check above guarantees at least one vertex.
        let mut bits = *usize::try_from(vertices[0])
            .ok()
            .and_then(|v| ng.vertex_bits.get(v))
            .ok_or_else(|| invalid("route vertex out of range"))?;
        let mut selection_path = graph
            .selection_relaxed()
            .then(|| Vec::with_capacity(arcs.len()));
        for (&id, nodes) in arcs.iter().zip(vertices.windows(2)) {
            let (position, arc) = self
                .lookup
                .get(id)
                .ok_or_else(|| invalid("route arc out of range"))?;
            if nodes != [arc.tail as i32, arc.head as i32] {
                return Ok(false);
            }
            let Some(next) = ng.forward[position].extend(bits, ng.vertex_bits[arc.head]) else {
                return Ok(false);
            };
            bits = next;
            if let Some(path) = &mut selection_path {
                path.push(position);
            }
        }
        if let Some(positions) = selection_path {
            let complete =
                vertices[0] == graph.source as i32 && vertices.last() == Some(&(graph.sink as i32));
            return Ok(if complete {
                graph.coupled_route_cost(&positions)?
            } else {
                graph.coupled_path_cost(&positions)?
            }
            .is_some());
        }
        Ok(true)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/pricing/route_validation.rs"]
mod tests;
