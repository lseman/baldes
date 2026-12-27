//! Build complete directional label tables from scratch or fresh half-labels.
use super::*;

impl<const D: usize> LabelingEngine<D> {
    /// Completion passes rebuild both directional lower-cost tables. Ordinary
    /// pricing only needs the opposite table for joins and must not be used as
    /// a substitute: an unreachable forward cell can still inherit a valid
    /// completion bound from its dominance predecessors.
    pub fn prepare_full_labels(&mut self, g: &Graph<D>, controls: &Controls) -> Result<()> {
        self.prepare_full_labels_with_completion(g, controls, None)
    }

    pub(in crate::labeling::engine) fn prepare_full_labels_with_completion(
        &mut self,
        g: &Graph<D>,
        controls: &Controls,
        completion: Option<(f64, i32)>,
    ) -> Result<()> {
        if let Some(kernel) = g.coupled_kernel() {
            kernel.validate_for(g)?;
        }
        if self.load_completion.take().is_some() {
            self.half_ready = false;
            self.full_ready = false;
        }
        self.cuts.presence.validate_engine(g.arcs.len())?;
        self.ensure_reversal_costs(g)?;
        if self.labels_match_graph(g) {
            if self.full_ready {
                return Ok(());
            }
            if self.half_ready {
                return self.continue_after_halfway_with_completion(g, controls, completion);
            }
        }
        if !self.consumption_joins {
            self.grid.ensure_backward(g)?;
        }
        let saved = self.controls.clone();
        let phase = self.phase;
        self.controls.bidirectional = !self.consumption_joins;
        self.controls.bidirectional_mode = 1;
        self.controls.direction_flags = 3;
        self.controls.sink_concatenation = false;
        self.controls.dominance_mode = 0;
        self.phase = Phase {
            check_ng: true,
            jump_arcs: true,
            labels_per_bucket: i64::MAX,
        };
        self.coupled_completion = std::array::from_fn(|_| Default::default());
        self.reset_search_state(g);
        // A fixing completion is not a new pricing call. In particular, retain
        // the pending border movement for the next actual pricing call.
        let result = (|| {
            self.root(g, true)?;
            if !self.consumption_joins {
                self.root(g, false)?;
            }
            let started = Instant::now();
            let mut pool = SolutionPool::new(g.vertices.len(), 1, 0);
            self.run_direction(g, true, controls, started, &mut pool)?;
            // The backward completion gate reads predecessor-inherited forward
            // bounds, so publish those before starting the opposite sweep.
            self.update_unreachable(true);
            if !self.consumption_joins {
                self.run_direction_with_completion(
                    g,
                    false,
                    controls,
                    started,
                    &mut pool,
                    completion.map(|(threshold, mode)| (threshold, mode == 2, true)),
                )?;
            }
            if !self.consumption_joins {
                self.update_unreachable(false);
            }
            if self.resource_error.load(Ordering::Relaxed) {
                return Err(incomplete(
                    "resource or bucket completion arithmetic failure",
                ));
            }
            self.refresh_coupled_completion(g);
            self.full_ready = true;
            Ok(())
        })();
        self.controls = saved;
        self.phase = phase;
        result
    }
    pub(in crate::labeling::engine) fn update_unreachable(&mut self, forward: bool) {
        for v in 0..self.grid.order.len() {
            for k in 0..self.grid.direction(forward).buckets[v].len() {
                let b = &self.grid.direction(forward).buckets[v][k];
                if b.reachable {
                    continue;
                }
                let lower = b
                    .predecessors
                    .iter()
                    .map(|p| self.storage(forward).buckets[v][p.bucket.bucket].lower_cost)
                    .fold(NO_ROUTE_COST, f64::min);
                let knapsack_lower = b
                    .predecessors
                    .iter()
                    .map(|p| self.storage(forward).buckets[v][p.bucket.bucket].knapsack_lower_cost)
                    .fold(NO_ROUTE_COST, f64::min);
                self.storage_mut(forward).buckets[v][k].lower_cost = lower;
                self.storage_mut(forward).buckets[v][k].knapsack_lower_cost = knapsack_lower;
            }
        }
    }

    pub fn continue_after_halfway(&mut self, g: &Graph<D>, controls: &Controls) -> Result<()> {
        self.continue_after_halfway_with_completion(g, controls, None)
    }

    pub(in crate::labeling::engine) fn continue_after_halfway_with_completion(
        &mut self,
        g: &Graph<D>,
        controls: &Controls,
        completion: Option<(f64, i32)>,
    ) -> Result<()> {
        if self.full_ready && self.labels_match_graph(g) {
            return Ok(());
        }
        if !self.half_ready || !self.labels_match_graph(g) {
            return Err(invalid("continuation requires fresh exact half-labels"));
        }
        self.half_ready = false;
        self.full_ready = false;
        self.coupled_completion = std::array::from_fn(|_| Default::default());
        let saved = self.controls.clone();
        let phase = self.phase;
        self.controls.direction_flags = 2;
        self.controls.sink_concatenation = false;
        self.phase.labels_per_bucket = i64::MAX;
        let result = (|| {
            // Native minimum-under-cost preparation is a single ordered pass.
            self.update_unreachable(true);
            self.update_unreachable(false);
            let started = Instant::now();
            for v in 0..self.forward.crossing.len() {
                // Insertion changes the label arena and buckets, not these
                // crossing IDs. End each ID borrow before mutating the engine.
                for position in 0..self.forward.crossing[v].len() {
                    let id = self.forward.crossing[v][position];
                    let mut label = self.forward.labels.view(id).to_owned();
                    if completion.is_some_and(|(threshold, mode)| {
                        !self.ctx().completion_exists_in(
                            &self.backward,
                            g,
                            true,
                            &label,
                            label.bucket,
                            threshold,
                            mode == 2,
                            false,
                            false,
                            Some((started, controls.time_limit)),
                        )
                    }) {
                        self.statistics.completion_pruned += 1;
                        continue;
                    }
                    self.vertex_step(&mut label);
                    let hot = HotLabel::of(&label);
                    self.insert(g, true, &label, hot, controls);
                }
            }
            let grid = &self.grid;
            let mut missing_coordinate = false;
            self.forward.labels.unexpand_where(|resources, state| {
                match grid.coordinates_with_paired(g, true, resources, state) {
                    Some(q) => q[0] > grid.middle + EPSILON,
                    None => {
                        missing_coordinate = true;
                        false
                    }
                }
            });
            if missing_coordinate {
                return Err(incomplete("paired continuation coordinate is unavailable"));
            }
            let mut pool = SolutionPool::new(g.vertices.len(), 1, 0);
            self.run_direction_with_completion(
                g,
                true,
                controls,
                started,
                &mut pool,
                completion.map(|(threshold, mode)| (threshold, mode == 2, false)),
            )?;
            self.update_unreachable(true);
            self.backward.labels.unexpand_where(|_, _| true);
            self.run_direction_with_completion(
                g,
                false,
                controls,
                started,
                &mut pool,
                completion.map(|(threshold, mode)| (threshold, mode == 2, true)),
            )?;
            self.update_unreachable(true);
            self.update_unreachable(false);
            if self.resource_error.load(Ordering::Relaxed) {
                return Err(incomplete(
                    "resource or bucket continuation arithmetic failure",
                ));
            }
            self.refresh_coupled_completion(g);
            self.full_ready = true;
            Ok(())
        })();
        self.controls = saved;
        self.phase = phase;
        result
    }
}
