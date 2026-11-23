//! Physical arc insertion and lookup by ID.
use super::{Arc, Graph, ResourceValues, ScalarValues, Window};
use crate::{invalid, Result};

pub(crate) struct ArcAppender<'a, const D: usize> {
    graph: &'a mut Graph<D>,
    next_id: Option<i32>,
}

impl<const D: usize> ArcAppender<'_, D> {
    pub(crate) fn push(
        &mut self,
        tail: usize,
        head: usize,
        cost: f64,
        reduced_cost: f64,
        consumption: ResourceValues<D>,
    ) -> Result<i32> {
        let bounds = ScalarValues::filled(self.graph.resources.len(), None);
        self.push_with_bounds(tail, head, cost, reduced_cost, consumption, bounds)
    }

    pub(crate) fn push_with_bounds(
        &mut self,
        tail: usize,
        head: usize,
        cost: f64,
        reduced_cost: f64,
        consumption: ResourceValues<D>,
        bounds: ScalarValues<Option<Window>, D>,
    ) -> Result<i32> {
        let id = self
            .next_id
            .ok_or_else(|| invalid("physical arc ID overflow"))?;
        if id < 0
            || tail >= self.graph.vertices.len()
            || head >= self.graph.vertices.len()
            || !cost.is_finite()
        {
            return Err(invalid("invalid physical arc ID, endpoints, or cost"));
        }
        self.graph.edit().arcs.push(Arc {
            id,
            tail,
            head,
            cost,
            reduced_cost,
            consumption,
            bounds,
            variables: vec![],
            elements: vec![],
            memory: vec![],
        });
        self.next_id = id.checked_add(1);
        Ok(id)
    }
}

impl<const D: usize> Graph<D> {
    #[cfg(feature = "clp")]
    pub(crate) fn exclude_arcs(&mut self, excluded: impl Fn(&Arc<D>) -> bool) {
        if self.has_coupled_resources() {
            let data = self.edit();
            for arc in data.arcs.iter().filter(|arc| excluded(arc)) {
                let ids = data.excluded_arcs.get_or_insert_with(Default::default);
                std::sync::Arc::make_mut(ids).insert(arc.id);
            }
        } else {
            self.edit().arcs.retain(|arc| !excluded(arc));
        }
    }

    pub(crate) fn traversable_arcs(&self) -> impl Iterator<Item = (usize, &Arc<D>)> {
        self.arcs.iter().enumerate().filter(|(_, arc)| {
            self.excluded_arcs
                .as_ref()
                .is_none_or(|ids| !ids.contains(&arc.id))
        })
    }

    pub(super) fn path_excluded(&self, path: &[i32]) -> bool {
        self.excluded_arcs
            .as_ref()
            .is_some_and(|ids| path.iter().any(|id| ids.contains(id)))
    }

    pub fn add_arc(&mut self, tail: usize, head: usize, cost: f64) -> Result<i32> {
        let consumption = ResourceValues::filled(self.resources.len(), 0.);
        self.arc_appender()
            .push(tail, head, cost, cost, consumption)
    }

    /// Allocate consecutive IDs after the current maximum. The exclusive borrow
    /// keeps other edits from changing IDs between insertions.
    pub(crate) fn arc_appender(&mut self) -> ArcAppender<'_, D> {
        let next_id = self
            .arcs
            .iter()
            .map(|a| a.id)
            .max()
            .map_or(Some(0), |id| id.checked_add(1));
        ArcAppender {
            graph: self,
            next_id,
        }
    }

    pub fn add_arc_with_id(&mut self, id: i32, tail: usize, head: usize, cost: f64) -> Result<()> {
        if self.arcs.iter().any(|a| a.id == id) {
            return Err(invalid("invalid physical arc ID, endpoints, or cost"));
        }
        let consumption = ResourceValues::filled(self.resources.len(), 0.);
        ArcAppender {
            graph: self,
            next_id: Some(id),
        }
        .push(tail, head, cost, cost, consumption)?;
        Ok(())
    }

    pub fn arc_mut(&mut self, id: i32) -> Result<&mut Arc<D>> {
        self.edit()
            .arcs
            .iter_mut()
            .find(|a| a.id == id)
            .ok_or_else(|| invalid("unknown physical arc ID"))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/graph/arc_insertion.rs"]
mod tests;
