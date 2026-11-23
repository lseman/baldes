//! Dynamic NG and selection relaxation updates.
use super::*;

#[derive(Clone, Debug)]
pub(super) struct NgBaseline {
    vertices: Vec<Vec<usize>>,
    arcs: Vec<Vec<usize>>,
}

impl NgBaseline {
    fn capture<const D: usize>(graph: &Graph<D>) -> Self {
        Self {
            vertices: graph.vertices.iter().map(|v| v.memory.clone()).collect(),
            arcs: graph.arcs.iter().map(|a| a.memory.clone()).collect(),
        }
    }

    fn restore<const D: usize>(self, graph: &mut Graph<D>) {
        let data = graph.edit();
        for (v, memory) in data.vertices.iter_mut().zip(self.vertices) {
            v.memory = memory;
        }
        for (a, memory) in data.arcs.iter_mut().zip(self.arcs) {
            a.memory = memory;
        }
    }
}

impl<const D: usize> Solver<D> {
    pub fn strengthen_ng(
        &mut self,
        paths: &[crate::graph::relaxation::FractionalPath],
        controls: &crate::graph::relaxation::Controls,
    ) -> Result<crate::graph::relaxation::Counts> {
        // Updating NG tables may mark the graph as prepared below. Discard a
        // grid built before unrelated resource/topology edits first. In a
        // bounded-walk model, NG may only add exclusions when hard vertex
        // groups already make every feasible route physically simple.
        if self.graph.max_route_arcs().is_some() && !self.graph.bounded_walks_are_vertex_simple() {
            return Err(invalid(
                "NG strengthening is not a bounded-walk model restriction",
            ));
        }
        self.invalidate_changed_graph();
        // Native passes its symmetric flag: forward-only symmetric labeling
        // reverses half-routes, so arc memories must stay mirrored.
        let mut controls = controls.clone();
        controls.mirror |= self
            .engine
            .as_ref()
            .is_some_and(|engine| engine.consumption_joins);
        let (counts, updated) =
            crate::graph::relaxation::strengthened_graph(&self.graph, paths, &controls)?;
        if counts.columns_forbidden > 0 {
            self.ng_baseline
                .get_or_insert_with(|| Arc::new(NgBaseline::capture(&self.graph)));
            if let Some(updated) = updated {
                self.graph = updated;
            }
            // Grow the live elementarity resource: the bucket graph,
            // fixed arcs, half-way point and adaptive depths stay. Only the NG
            // tables, the labels and enumerated paths are invalidated.
            match &mut self.engine {
                Some(engine) => {
                    engine.ng = crate::graph::ng::PreparedNg::new(&self.graph)?;
                    engine.half_ready = false;
                    engine.full_ready = false;
                    self.prepared = Some(self.topology());
                }
                None => self.prepared = None,
            }
            self.enumeration = None;
            self.enumeration_snapshot = None;
        }
        Ok(counts)
    }
    /// Relaxed selection (augmentNGneighbourhoods' selection step): narrow
    /// the selection memory at the vertices of improper paths' violating
    /// windows. Returns the number of paths the stronger relaxation now
    /// excludes.
    ///
    /// `BALDESselectionTighteningSchedule` 1 follows the reference: a negative
    /// BALDESmaxNGneighbourhoodSize disables tightening, and
    /// BALDESmaxNGaverNeighbourhoodSize caps the window length, as both share
    /// the reference's relaxation parameters. The reference first sorts paths
    /// by decreasing value; windows come from the fixed masks and memory only
    /// grows, so that order cannot change the result and is not reproduced.
    /// Schedule 0 remembers every minimal violating window of every path.
    pub fn strengthen_selection(
        &mut self,
        paths: &[crate::graph::relaxation::FractionalPath],
    ) -> Result<usize> {
        if !self.graph.selection_relaxed() {
            return Ok(0);
        }
        let first_windows = self.options.get("BALDESselectionTighteningSchedule")? != 0.;
        if first_windows && self.options.get("BALDESmaxNGneighbourhoodSize")? < 0. {
            return Ok(0);
        }
        let max_length = self.options.get("BALDESmaxNGaverNeighbourhoodSize")? as i64;
        self.invalidate_changed_graph();
        if paths.is_empty() {
            return Ok(0);
        }
        // Resolve the whole batch before tightening any route.
        let positions = self
            .graph
            .first_arc_positions(
                paths.iter().flat_map(|p| p.arcs.iter().copied()),
                paths.iter().map(|p| p.arcs.len()).sum(),
            )
            .ok_or_else(|| invalid("route arc out of range"))?;
        let mut remaining = positions.as_slice();
        let routes = paths.iter().map(|path| {
            let (route, rest) = remaining.split_at(path.arcs.len());
            remaining = rest;
            route
        });
        let forbidden = self
            .graph
            .strengthen_selection_paths(routes, first_windows.then_some(max_length));
        if forbidden > 0 {
            // As for NG: labels and enumerated paths no longer hold; the
            // bucket graph, fixed arcs and half-way point stay.
            match &mut self.engine {
                Some(engine) => {
                    engine.half_ready = false;
                    engine.full_ready = false;
                    self.prepared = Some(self.topology());
                }
                None => self.prepared = None,
            }
            self.enumeration = None;
            self.enumeration_snapshot = None;
        }
        Ok(forbidden)
    }
    pub fn reset_ng(&mut self) -> bool {
        let Some(baseline) = self.ng_baseline.take() else {
            return false;
        };
        Arc::unwrap_or_clone(baseline).restore(&mut self.graph);
        self.restore_arcs();
        true
    }
}
