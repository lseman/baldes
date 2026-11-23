//! Exact replay of a physical arc path.
use super::*;
use crate::labeling::extend_resources;
use crate::Route;
use std::collections::HashMap;

/// Groups on the arc and its head are one visit, even if either lists a
/// group repeatedly. Seeing that group on another transition is infeasible.
#[derive(Default)]
pub(super) struct GroupVisits(HashMap<usize, usize>);

impl GroupVisits {
    pub(super) fn enter<'a>(
        &mut self,
        step: usize,
        mut elements: impl Iterator<Item = &'a usize>,
    ) -> bool {
        elements.all(|&id| *self.0.entry(id).or_insert(step) == step)
    }
}

impl<const D: usize> Graph<D> {
    /// Replay an arc-ID path from source to sink: resources and windows are
    /// extended exactly, vertices are visited once (unless routes are bounded
    /// walks) and explicit elementarity groups are respected. None means the
    /// path is infeasible in this graph.
    pub fn elementary_route(&self, ids: &[i32]) -> Result<Option<Route>> {
        self.arc_lookup().elementary_route(ids)
    }
}

impl<const D: usize> lookup::ArcLookup<'_, D> {
    pub(crate) fn elementary_route(&self, ids: &[i32]) -> Result<Option<Route>> {
        let g = self.graph;
        let Some((nodes, positions, cost, resources, resource_profile)) = (|| {
            if ids.len() > g.original_max_arcs() || g.path_excluded(ids) {
                return None;
            }
            let mut at = g.source;
            let mut nodes = vec![at as i32];
            let mut visited = HashSet::new();
            let mut groups = GroupVisits::default();
            if g.has_explicit_elementarity_groups() {
                groups.enter(0, g.vertices.get(g.source)?.elements.iter());
            }
            let mut q = crate::graph::ResourceValues::filled(g.resources.len(), 0.);
            for (r, value) in q.iter_mut().enumerate().take(g.resources.len()) {
                *value = g.root_resource(r, true)?;
                if *value < g.vertices[at].bounds[r].lower
                    || *value > g.vertices[at].bounds[r].upper
                {
                    return None;
                }
            }
            let mut resource_profile = vec![q[..g.resources.len()].to_vec()];
            let mut cost = 0.;
            let mut positions = Vec::with_capacity(ids.len());
            for (step, &id) in ids.iter().enumerate() {
                let (position, arc) = self.get(id)?;
                positions.push(position);
                if arc.tail != at || at == g.sink {
                    return None;
                }
                let head = g.vertices.get(arc.head)?;
                if g.has_explicit_elementarity_groups()
                    && !groups.enter(step + 1, arc.elements.iter().chain(&head.elements))
                {
                    return None;
                }
                q = extend_resources(g, arc, &q, true)?;
                at = arc.head;
                if at == g.source
                    || (at != g.sink && !visited.insert(at) && g.max_route_arcs().is_none())
                {
                    return None;
                }
                cost += arc.cost;
                nodes.push(at as i32);
                resource_profile.push(q[..g.resources.len()].to_vec());
            }
            if at != g.sink {
                return None;
            }
            Some((
                nodes,
                positions,
                cost,
                q[..g.resources.len()].to_vec(),
                resource_profile,
            ))
        })() else {
            return Ok(None);
        };
        let Some(coupled) = g.coupled_route_cost(&positions)? else {
            return Ok(None);
        };
        let cost = cost + coupled;
        Ok(Some(Route {
            coupled_values: g.coupled_paired_values(&positions)?,
            nodes,
            arcs: ids.to_vec(),
            cost,
            original_cost: cost,
            resources,
            resource_profile,
        }))
    }
}
