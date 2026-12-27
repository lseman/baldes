//! Coordinate directional sweeps and merge their terminal candidates.
use super::*;

// Expand at the borrow site so the sweep can mutably borrow storage and
// scratch while sharing only the read-only fields with the other direction.
macro_rules! sweep_context {
    ($engine:ident) => {
        Context {
            grid: &$engine.grid,
            ng: &$engine.ng,
            branching: &$engine.branching,
            forbidden_arcs: &$engine.forbidden_arcs,
            cuts: &$engine.cuts,
            controls: &$engine.controls,
            phase: $engine.phase,
            consumption_joins: $engine.consumption_joins,
            symmetric_costs: &$engine.symmetric_costs,
            coupled_costs: $engine.coupled_costs,
            coupled_completion: &$engine.coupled_completion,
            resource_error: &$engine.resource_error,
            load_completion: $engine.load_completion.as_ref(),
        }
    };
}

/// Replays a sweep's terminal candidates into the pool, in recorded order.
fn insert_terminals(pool: &mut RoutePool, forward: bool, terminals: &[(usize, f64, usize)]) {
    for &(group, cost, target) in terminals {
        pool.insert(
            group,
            cost,
            0.,
            if forward {
                (Some(target), None)
            } else {
                (None, Some(target))
            },
        );
    }
}

// A standalone caller runs the forward sweep itself. Reuse one helper per
// calling thread instead of starting the global Rayon pool for a single task.
// Inside a tree worker, share the existing pool and its concurrency budget.
fn join_sweeps<A: Send, B: Send>(
    forward: impl FnOnce() -> A + Send,
    backward: impl FnOnce() -> B + Send,
) -> (A, B) {
    if rayon::current_thread_index().is_some() {
        return rayon::join(forward, backward);
    }
    thread_local! {
        static HELPER: Option<rayon::ThreadPool> = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .thread_name(|_| "baldes-backward".into())
            .build().ok();
    }
    HELPER.with(|pool| {
        let Some(pool) = pool else {
            return (forward(), backward());
        };
        let mut result = None;
        let first = pool.in_place_scope(|scope| {
            scope.spawn(|_| result = Some(backward()));
            forward()
        });
        (first, result.expect("backward sweep completed"))
    })
}

impl<const D: usize> LabelingEngine<D> {
    pub(in crate::labeling::engine) fn ctx(&self) -> Context<'_, D> {
        sweep_context!(self)
    }

    pub(in crate::labeling::engine) fn vertex_step(&self, label: &mut StoredLabel<D>) {
        self.ctx().vertex_step(label)
    }

    pub(in crate::labeling::engine) fn root_cut_state(
        &self,
        vertex: usize,
    ) -> ([u32; LIMITED_WORDS], f64) {
        self.ctx().root_cut_state(vertex)
    }

    pub fn join_cost(
        &self,
        g: &Graph<D>,
        vertex: usize,
        f: &StoredLabel<D>,
        b: &StoredLabel<D>,
    ) -> Option<f64> {
        self.ctx().join_cost(g, vertex, f.into(), b.into())
    }

    /// A sweep of one direction on this engine's own counters; `other` holds
    /// the opposite direction's label count for the combined label limit.
    pub(in crate::labeling::engine) fn sweep<'a>(
        &'a mut self,
        forward: bool,
        terminals: &'a mut Vec<(usize, f64, usize)>,
        counts: &'a (AtomicUsize, AtomicUsize),
    ) -> Sweep<'a, D> {
        self.sweep_with_completion(forward, terminals, counts, None)
    }

    fn sweep_with_completion<'a>(
        &'a mut self,
        forward: bool,
        terminals: &'a mut Vec<(usize, f64, usize)>,
        counts: &'a (AtomicUsize, AtomicUsize),
        completion: Option<(f64, bool, bool)>,
    ) -> Sweep<'a, D> {
        let ctx = sweep_context!(self);
        let (storage, other, scratch) = if forward {
            (&mut self.forward, &self.backward, &mut self.forward_scratch)
        } else {
            (
                &mut self.backward,
                &self.forward,
                &mut self.backward_scratch,
            )
        };
        scratch.reset();
        counts.1.store(other.labels.len(), Ordering::Relaxed);
        Sweep {
            ctx,
            storage,
            fixing_completion: completion.map(|(threshold, scan, complete)| FixingCompletion {
                opposite: other,
                threshold,
                scan,
                complete,
            }),
            statistics: &mut self.statistics,
            extension_checks: &mut self.extension_checks,
            filter_checks: &mut self.filter_checks,
            filter_scratch: &mut scratch.filter,
            coupled_workspace: &mut scratch.coupled,
            label_scratch: &mut scratch.labels,
            pending: &mut scratch.pending,
            terminals,
            labels: (&counts.0, &counts.1),
        }
    }

    pub(in crate::labeling::engine) fn insert(
        &mut self,
        g: &Graph<D>,
        forward: bool,
        label: &StoredLabel<D>,
        hot: HotLabel<D>,
        controls: &Controls,
    ) -> bool {
        let mut terminals = vec![];
        let counts = Default::default();
        self.sweep(forward, &mut terminals, &counts)
            .insert::<true, StoredLabel<D>, _>(g, forward, label, hot, controls)
    }

    pub(in crate::labeling::engine) fn run_direction(
        &mut self,
        g: &Graph<D>,
        forward: bool,
        controls: &Controls,
        started: Instant,
        pool: &mut RoutePool,
    ) -> Result<()> {
        self.run_direction_with_completion(g, forward, controls, started, pool, None)
    }

    pub(in crate::labeling::engine) fn run_direction_with_completion(
        &mut self,
        g: &Graph<D>,
        forward: bool,
        controls: &Controls,
        started: Instant,
        pool: &mut RoutePool,
        completion: Option<(f64, bool, bool)>,
    ) -> Result<()> {
        let scratch = if forward {
            &mut self.forward_scratch
        } else {
            &mut self.backward_scratch
        };
        let mut terminals = std::mem::take(&mut scratch.terminals);
        terminals.clear();
        let counts = Default::default();
        let result = self
            .sweep_with_completion(forward, &mut terminals, &counts, completion)
            .run_direction(g, forward, controls, started);
        insert_terminals(pool, forward, &terminals);
        terminals.clear();
        if forward {
            self.forward_scratch.terminals = terminals;
        } else {
            self.backward_scratch.terminals = terminals;
        }
        if result.is_ok() {
            self.update_knapsack_bounds(g, forward);
        }
        result
    }

    /// The forward and backward sweeps of `solve` on two threads. The
    /// backward sweep counts into scratch statistics merged afterwards, and
    /// the pool receives the forward candidates, then the backward ones, as
    /// in sequential order. Only the combined label limit can trip at a
    /// different point; it ends pricing either way. Returns the sweep times.
    pub(in crate::labeling::engine) fn run_both_directions(
        &mut self,
        g: &Graph<D>,
        controls: &Controls,
        started: Instant,
        pool: &mut RoutePool,
    ) -> Result<(f64, f64)> {
        let ctx = sweep_context!(self);
        let vertices = self.extension_checks.len();
        let mut statistics = Statistics::default();
        self.backward_checks.0.resize(vertices, 0);
        self.backward_checks.1.resize(vertices, 0);
        self.backward_checks.0.fill(0);
        self.backward_checks.1.fill(0);
        self.forward_scratch.reset();
        self.backward_scratch.reset();
        let mut forward_terminals = std::mem::take(&mut self.forward_scratch.terminals);
        let mut backward_terminals = std::mem::take(&mut self.backward_scratch.terminals);
        forward_terminals.clear();
        backward_terminals.clear();
        let forward_count = AtomicUsize::new(self.forward.labels.len());
        let backward_count = AtomicUsize::new(self.backward.labels.len());
        let mut forward = Sweep {
            ctx,
            storage: &mut self.forward,
            fixing_completion: None,
            statistics: &mut self.statistics,
            extension_checks: &mut self.extension_checks,
            filter_checks: &mut self.filter_checks,
            filter_scratch: &mut self.forward_scratch.filter,
            coupled_workspace: &mut self.forward_scratch.coupled,
            label_scratch: &mut self.forward_scratch.labels,
            pending: &mut self.forward_scratch.pending,
            terminals: &mut forward_terminals,
            labels: (&forward_count, &backward_count),
        };
        let mut backward = Sweep {
            ctx,
            storage: &mut self.backward,
            fixing_completion: None,
            statistics: &mut statistics,
            extension_checks: &mut self.backward_checks.0,
            filter_checks: &mut self.backward_checks.1,
            filter_scratch: &mut self.backward_scratch.filter,
            coupled_workspace: &mut self.backward_scratch.coupled,
            label_scratch: &mut self.backward_scratch.labels,
            pending: &mut self.backward_scratch.pending,
            terminals: &mut backward_terminals,
            labels: (&backward_count, &forward_count),
        };
        let timed = |sweep: &mut Sweep<D>, forward: bool| {
            let begin = Instant::now();
            let result = sweep.run_direction(g, forward, controls, started);
            (result, begin.elapsed().as_secs_f64())
        };
        let ((forward_result, forward_time), (backward_result, backward_time)) =
            join_sweeps(|| timed(&mut forward, true), || timed(&mut backward, false));
        self.statistics.absorb(&statistics);
        for (total, part) in self
            .extension_checks
            .iter_mut()
            .zip(&self.backward_checks.0)
        {
            *total = total.wrapping_add(*part);
        }
        for (total, part) in self.filter_checks.iter_mut().zip(&self.backward_checks.1) {
            *total = total.wrapping_add(*part);
        }
        // Complete terminal paths survive a work/deadline interruption. The
        // caller still propagates arithmetic errors and marks partial pricing
        // inexact; retaining candidates never proves a minimum.
        insert_terminals(pool, true, &forward_terminals);
        insert_terminals(pool, false, &backward_terminals);
        forward_terminals.clear();
        backward_terminals.clear();
        self.forward_scratch.terminals = forward_terminals;
        self.backward_scratch.terminals = backward_terminals;
        forward_result?;
        backward_result?;
        self.update_knapsack_bounds(g, true);
        self.update_knapsack_bounds(g, false);
        Ok((forward_time, backward_time))
    }
}
