use super::*;

impl<const D: usize> LabelingEngine<D> {
    pub fn solve(&mut self, g: &Graph<D>, controls: &Controls) -> Result<PricingResult> {
        self.solve_internal(g, controls, false)
    }

    /// Retain completed routes and statistics on label/deadline exhaustion.
    /// An interrupted result is never exact; arithmetic/state errors propagate.
    pub fn solve_partial(&mut self, g: &Graph<D>, controls: &Controls) -> Result<PricingResult> {
        self.solve_internal(g, controls, true)
    }

    fn solve_internal(
        &mut self,
        g: &Graph<D>,
        controls: &Controls,
        allow_partial: bool,
    ) -> Result<PricingResult> {
        // Completion callbacks are call-local and never change the model's
        // resource/certificate definitions. Packing cuts add nonnegative
        // penalties; unsupported cut families retain unpruned labeling.
        let started = Instant::now();
        let packing = self.cuts.kpath.is_empty()
            && !self.cuts.presence.active()
            && !self.cuts.knapsack.active
            && self.cuts.inputs.iter().all(|c| {
                !c.covering
                    && !c.type2
                    && c.dual.is_finite()
                    && c.dual >= 0.
                    && c.vertex_coefficient.iter().all(|&v| v >= 0)
                    && c.arc_coefficient.values().all(|&v| v >= 0)
            });
        let prepared = if packing
            && (controls.negative_only
                || self.controls.backward_only
                || self.controls.staged_pricing)
        {
            started
                .checked_add(controls.time_limit)
                .and_then(|deadline| g.with_pricing_plugins(controls.zero_threshold, deadline))
        } else {
            None
        };
        let mut remaining = controls.clone();
        remaining.time_limit = remaining.time_limit.saturating_sub(started.elapsed());
        let g = prepared.as_ref().unwrap_or(g);
        let controls = &remaining;
        // Completion bounds prune labels that cannot improve. A route improves
        // when its label cost is below `zero_threshold` (minus any route-level
        // offset such as a fleet dual), so the configured threshold is relative
        // to it. Pruning against 0 would discard improving routes and then
        // floor the reported minimum below the true improving threshold.
        let base = self.controls.load_completion_threshold;
        self.controls.load_completion_threshold = base + controls.zero_threshold;
        let mut result = self.solve_relative(g, controls, allow_partial);
        if prepared.is_some() {
            if let Ok(answer) = &mut result {
                answer.minimum_reduced_cost =
                    answer.minimum_reduced_cost.min(controls.zero_threshold);
            }
            self.half_ready = false;
            self.full_ready = false;
        }
        self.controls.load_completion_threshold = base;
        result
    }

    fn solve_relative(
        &mut self,
        g: &Graph<D>,
        controls: &Controls,
        allow_partial: bool,
    ) -> Result<PricingResult> {
        if let Some(kernel) = g.coupled_kernel() {
            kernel.validate_for(g)?;
        }
        let effective = controls.for_graph(g)?;
        let controls = &effective;
        self.cuts.presence.validate_engine(g.arcs.len())?;
        self.resource_error.store(false, Ordering::Relaxed);
        self.coupled_completion = std::array::from_fn(|_| Default::default());
        self.ensure_reversal_costs(g)?;
        if controls.max_columns == 0 || controls.max_labels == 0 {
            return Err(invalid("positive pricing limits required"));
        }
        if let Some(direction) = self.pending_middle.take() {
            self.grid.move_middle(g, direction);
        }
        self.reset_search_state(g);
        if self.controls.backward_only {
            self.grid.bidirectional = true;
            self.grid.ensure_backward(g)?;
            self.backward
                .reset(self.grid.backward.buckets.iter().map(Vec::len));
        } else {
            self.root(g, true)?;
        }
        if (self.runtime_bidirectional() || self.controls.backward_only) && !self.consumption_joins
        {
            self.root(g, false)?;
        }
        let started = Instant::now();
        self.load_completion = self.prepare_load_completion(g, started, controls.time_limit);
        let completion_setup = started.elapsed().as_secs_f64();
        if controls.time_limit.is_zero() {
            return Err(incomplete("pricing hard time limit exceeded"));
        }
        let mut pool = SolutionPool::new(
            g.vertices.len(),
            controls.max_columns,
            self.controls.group_limit,
        );
        let mut concatenation_tests = 0;
        let outcome = self.search(g, controls, started, &mut pool, &mut concatenation_tests);
        let interrupted = match outcome {
            Ok(()) => false,
            Err(error)
                if allow_partial
                    && matches!(
                        error.message.as_str(),
                        "pricing label limit exceeded"
                            | "pricing column batch limit reached"
                            | "pricing hard time limit exceeded"
                            | "pricing concatenation time limit exceeded"
                    ) =>
            {
                self.half_ready = false;
                self.full_ready = false;
                true
            }
            Err(error) => return Err(error),
        };
        self.statistics.concatenation_tests = concatenation_tests;
        self.statistics.forward_labels = self.forward.active_count();
        self.statistics.backward_labels = self.backward.active_count();
        self.statistics.elapsed = started.elapsed().as_secs_f64();
        let (mut minimum, columns) = self.collect_routes(g, controls, pool)?;
        if self.resource_error.load(Ordering::Relaxed) {
            return Err(incomplete("resource or bucket arithmetic or state failure"));
        }
        if self.statistics.completion_pruned > 0 {
            minimum = minimum.min(self.controls.load_completion_threshold);
            // Pruned pricing labels cannot serve as full-domain fixing or
            // enumeration completion labels at a larger incumbent cutoff.
            self.half_ready = false;
            self.full_ready = false;
        }
        if std::env::var_os("BALDES_DEBUG_COMPLETION").is_some() && self.load_completion.is_some() {
            eprintln!(
                "load completion: setup={completion_setup:.6} pruned={} generated={} expanded={} subset={}",
                self.statistics.completion_pruned,
                self.statistics.generated,
                self.statistics.expanded,
                self.load_completion.as_ref().map_or(0, |b| b.subset_size())
            );
        }
        self.load_completion = None;
        Ok(PricingResult {
            columns,
            minimum_reduced_cost: minimum,
            exact: self.phase.exact() && !interrupted,
            statistics: self.statistics.clone(),
        })
    }

    fn search(
        &mut self,
        g: &Graph<D>,
        controls: &Controls,
        started: Instant,
        pool: &mut RoutePool,
        concatenation_tests: &mut usize,
    ) -> Result<()> {
        let parallel = self.runtime_bidirectional() && !self.consumption_joins;
        if parallel {
            (self.statistics.forward_time, self.statistics.backward_time) =
                self.run_both_directions(g, controls, started, pool)?;
        } else {
            self.run_direction(g, !self.controls.backward_only, controls, started, pool)?;
            self.statistics.forward_time = started.elapsed().as_secs_f64();
        }
        self.refresh_coupled_completion(g);
        // Schedule the midpoint move before concatenation so it survives a timeout.
        if parallel && self.phase.exact() {
            let f = self.forward.active_count() as f64;
            let b = self.backward.active_count() as f64;
            if f / b > 1.2 {
                self.pending_middle = Some(false);
            } else if b / f > 1.2 {
                self.pending_middle = Some(true);
            }
        }
        // Small heuristic sweeps may perform fewer than 64 extensions and
        // have no concatenation pass. They still consume the call deadline.
        if started.elapsed() >= controls.time_limit {
            return Err(incomplete("pricing hard time limit exceeded"));
        }
        if self.runtime_bidirectional() {
            if !parallel {
                self.statistics.backward_time =
                    started.elapsed().as_secs_f64() - self.statistics.forward_time;
            }
            let concatenation_started = Instant::now();
            self.update_unreachable(self.consumption_joins);
            self.concatenate_crossings(g, controls, started, pool, concatenation_tests)?;
            self.statistics.concatenation_time = concatenation_started.elapsed().as_secs_f64();
            if self.phase.exact() && !self.consumption_joins {
                self.half_ready = self.controls.direction_flags == 1;
            }
        }
        if self.phase.exact() && self.controls.filter_other_buckets {
            for v in 0..self.grid.order.len() {
                if self.grid.forward.depth[v] > 0
                    && self.filter_checks[v] > self.extension_checks[v].wrapping_mul(3)
                {
                    self.grid.forward.depth[v] =
                        (self.grid.forward.depth[v] as f64 * 0.9).floor() as i32;
                    if self.grid.bidirectional {
                        self.grid.backward.depth[v] =
                            (self.grid.backward.depth[v] as f64 * 0.9).floor() as i32;
                    }
                }
            }
        }
        Ok(())
    }
}
