//! Exact resource feasibility and budgeted certification of physical paths.
use super::{lookup, route_replay::GroupVisits, Graph};
use crate::Route;
use std::collections::HashSet;

impl<const D: usize> Graph<D> {
    /// Exact-real scalar feasibility of a nonempty physically elementary path.
    /// Stored floating resource profiles are not used as feasibility proofs.
    /// Selected paired values match retained split joins. Other resource and
    /// physical-path proofs remain separate.
    pub fn exact_route_feasible(&self, route: &Route) -> Option<()> {
        lookup::ArcLookup::new(self).exact_route_feasible(route)
    }

    /// Distinguish a proved invalid path from unsupported arithmetic/resource rules.
    /// `None` must not be used to discard paths from an original-domain proof.
    pub fn exact_route_feasibility(&self, route: &Route) -> Option<bool> {
        lookup::ArcLookup::new(self).exact_route_feasibility_using(route, |kernel, arcs| {
            kernel.certify(arcs).map(|result| result.0)
        })
    }

    /// The same original resource check under a caller-owned proof budget.
    pub fn exact_route_feasibility_with_budget(
        &self,
        route: &Route,
        work: &mut usize,
        deadline: std::time::Instant,
    ) -> Option<bool> {
        lookup::ArcLookup::new(self).exact_route_feasibility_with_budget(route, work, deadline)
    }
}

impl<const D: usize> lookup::ArcLookup<'_, D> {
    pub(crate) fn exact_route_feasible(&self, route: &Route) -> Option<()> {
        let graph = self.graph;
        if !graph.has_coupled_resources() && !route.coupled_values.is_empty() {
            return None;
        }
        self.exact_route_feasibility_using(route, |kernel, arcs| {
            if !route.selected_values_match(graph, arcs).ok()? {
                return Some(false);
            }
            kernel
                .certify_with_budget(arcs, &mut 1_000_000, None)
                .map(|result| result.0)
        })?
        .then_some(())
    }

    pub(crate) fn exact_route_feasibility_with_budget(
        &self,
        route: &Route,
        work: &mut usize,
        deadline: std::time::Instant,
    ) -> Option<bool> {
        if std::time::Instant::now() >= deadline {
            return None;
        }
        let result = self.exact_route_feasibility_using(route, |kernel, arcs| {
            kernel
                .certify_with_budget(arcs, work, Some(deadline))
                .map(|result| result.0)
        });
        if std::time::Instant::now() >= deadline {
            None
        } else {
            result
        }
    }

    fn exact_route_feasibility_using(
        &self,
        route: &Route,
        certify: impl FnOnce(&crate::graph::coupled::CoupledKernel, &[usize]) -> Option<bool>,
    ) -> Option<bool> {
        use crate::graph::ResourceKind;
        use std::cmp::Ordering::{Greater, Less};
        let g = self.graph;
        if g.resources.len() > D {
            return None;
        }
        if g.source == g.sink
            || g.sink >= g.vertices.len()
            || route.arcs.len() > g.original_max_arcs()
            || g.path_excluded(&route.arcs)
            || route.nodes.len() != route.arcs.len().checked_add(1)?
            || route.nodes.first().copied() != Some(i32::try_from(g.source).ok()?)
        {
            return Some(false);
        }
        let source = g.vertices.get(g.source)?;
        let mut resources = crate::graph::ScalarValues::<_, D>::filled(
            g.resources.len(),
            crate::master::numerics::ExactSum::default(),
        );
        let valid_window = |w: crate::graph::Window| {
            w.lower.is_finite() && w.upper.is_finite() && w.lower <= w.upper
        };
        for (r, value) in resources.iter_mut().enumerate().take(g.resources.len()) {
            let bounds = *source.bounds.get(r)?;
            if !valid_window(bounds) {
                return None;
            }
            let Some(initial) = g.root_resource(r, true) else {
                return Some(false);
            };
            value.add(initial)?;
            if value.compare(bounds.lower)? == Less || value.compare(bounds.upper)? == Greater {
                return Some(false);
            }
        }
        let mut at = g.source;
        let mut visited = HashSet::new();
        let mut groups = GroupVisits::default();
        if g.has_explicit_elementarity_groups() {
            groups.enter(0, source.elements.iter());
        }
        let kernel = g.coupled_kernel();
        let mut coupled_path = kernel.map(|_| Vec::with_capacity(route.arcs.len()));
        for (position, &id) in route.arcs.iter().enumerate() {
            let Some((index, arc)) = self.get(id) else {
                return Some(false);
            };
            if let Some(path) = &mut coupled_path {
                path.push(index);
            }
            if arc.id != id
                || arc.tail != at
                || at == g.sink
                || arc.head == g.source
                || route.nodes[position + 1] != i32::try_from(arc.head).ok()?
            {
                return Some(false);
            }
            let head = g.vertices.get(arc.head)?;
            if g.has_explicit_elementarity_groups()
                && !groups.enter(position + 1, arc.elements.iter().chain(&head.elements))
            {
                return Some(false);
            }
            if arc.head != g.sink && !visited.insert(arc.head) && g.max_route_arcs().is_none() {
                return Some(false);
            }
            for (r, value) in resources.iter_mut().enumerate().take(g.resources.len()) {
                let mut bounds = *head.bounds.get(r)?;
                if !valid_window(bounds) {
                    return None;
                }
                if let Some(window) = *arc.bounds.get(r)? {
                    if !valid_window(window) {
                        return None;
                    }
                    bounds.lower = bounds.lower.max(window.lower);
                    bounds.upper = bounds.upper.min(window.upper);
                }
                let consumption = *arc.consumption.get(r)?;
                // Signed increments are valid on a supplied finite path. Exact
                // addition and the lower-window projection below preserve the
                // earliest feasible state for either sign of the increment.
                value.add(consumption)?;
                #[cfg(feature = "multi-time-windows")]
                if !g.time_windows(arc.head, r).is_empty() {
                    if g.resources[r] != ResourceKind::Disposable {
                        return None;
                    }
                    let mut feasible = false;
                    for window in g.time_windows(arc.head, r) {
                        let lower = window.lower.max(bounds.lower);
                        let upper = window.upper.min(bounds.upper);
                        if lower <= upper && value.compare(upper)? != Greater {
                            if value.compare(lower)? == Less {
                                *value = crate::master::numerics::ExactSum::default();
                                value.add(lower)?;
                            }
                            feasible = true;
                            break;
                        }
                    }
                    if !feasible {
                        return Some(false);
                    }
                    continue;
                }
                if value.compare(bounds.lower)? == Less {
                    if g.resources[r] == ResourceKind::Equality {
                        return Some(false);
                    }
                    *value = crate::master::numerics::ExactSum::default();
                    value.add(bounds.lower)?;
                }
                if value.compare(bounds.upper)? == Greater {
                    return Some(false);
                }
            }
            at = arc.head;
        }
        if let (Some(kernel), Some(arcs)) = (kernel, coupled_path) {
            if !certify(kernel, &arcs)? {
                return Some(false);
            }
        }
        Some(at == g.sink)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/graph/exact_replay.rs"]
mod tests;
