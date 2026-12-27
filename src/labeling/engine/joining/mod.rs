//! Feasibility and reduced cost for one label pair or terminal.
mod concatenation;
mod reconstruction;

use super::*;

impl<const D: usize> Context<'_, D> {
    /// Join of two labels at `vertex`: resources, then the
    /// cost (forward + backward reduced cost) + 0, then NG, then the cut join.
    /// The cost is 0 when resources reject and has no cut part when NG does.
    #[inline(always)]
    pub(super) fn concatenate(
        &self,
        g: &Graph<D>,
        vertex: usize,
        f: LabelRef<'_, D>,
        b: LabelRef<'_, D>,
    ) -> (bool, f64) {
        match (f, b) {
            (LabelRef::Ordinary(f, _), LabelRef::Ordinary(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::Extended(f, _), LabelRef::Extended(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::Branched(f, _), LabelRef::Branched(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::Compact2(f, _), LabelRef::Compact2(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::Compact4(f, _), LabelRef::Compact4(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::Compact8(f, _), LabelRef::Compact8(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::Auxiliary2(f, _), LabelRef::Auxiliary2(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::Auxiliary4(f, _), LabelRef::Auxiliary4(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::Auxiliary8(f, _), LabelRef::Auxiliary8(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::AuxiliaryFull(f, _), LabelRef::AuxiliaryFull(b, _)) => {
                self.concatenate_records(g, vertex, f, b)
            }
            (LabelRef::Full(f), LabelRef::Full(b)) => self.concatenate_records(g, vertex, f, b),
            _ => self.concatenate_records(g, vertex, &f, &b),
        }
    }
    #[inline(always)]
    pub(super) fn concatenate_records<F: LabelData, B: LabelData>(
        &self,
        g: &Graph<D>,
        vertex: usize,
        f: &F,
        b: &B,
    ) -> (bool, f64) {
        self.join_records(g, vertex, f, b, || self.resources_join(g, f, b))
    }

    #[inline(always)]
    fn join_records<F: LabelData, B: LabelData>(
        &self,
        g: &Graph<D>,
        vertex: usize,
        f: &F,
        b: &B,
        scalar_feasible: impl Fn() -> bool,
    ) -> (bool, f64) {
        let paired_first = g
            .coupled_kernel()
            .is_some_and(|kernel| kernel.machine_paired_join_complete());
        if !self.branching.joins(f.branch_state(), b.branch_state())
            || (!paired_first && !scalar_feasible())
        {
            return (false, 0.);
        }
        let coupled_cost = if let Some(kernel) = g.coupled_kernel() {
            let (Some(f), Some(b)) = (f.coupled_state(), b.coupled_state()) else {
                self.resource_error.store(true, Ordering::Relaxed);
                return (false, 0.);
            };
            match if kernel.has_costs() && !self.consumption_joins {
                kernel.join_resource_objective(f, b)
            } else if self.consumption_joins {
                kernel.join_reversed(f, b)
            } else {
                kernel.join(f, b)
            } {
                Ok(Some(cost)) => cost,
                Ok(None) => return (false, 0.),
                Err(_) => {
                    self.resource_error.store(true, Ordering::Relaxed);
                    return (false, 0.);
                }
            }
        } else {
            0.
        };
        if paired_first && !scalar_feasible() {
            return (false, 0.);
        }
        // Scalar arc sums and resource objectives have distinct rounding
        // histories. Never recover the scalar base by subtracting minima from
        // mixed keys, or combine independently minimized halves before replay.
        let scalar_cost = if let Some(kernel) = g
            .coupled_kernel()
            .filter(|kernel| kernel.has_costs() && !self.consumption_joins)
        {
            let (Some(f_state), Some(b_state)) = (f.coupled_state(), b.coupled_state()) else {
                self.resource_error.store(true, Ordering::Relaxed);
                return (false, 0.);
            };
            let Some(mut base) = f_state.scalar_reduced_cost() else {
                self.resource_error.store(true, Ordering::Relaxed);
                return (false, 0.);
            };
            if kernel.machine_paired_join_complete() {
                let Some(backward) = b_state.scalar_reduced_cost() else {
                    self.resource_error.store(true, Ordering::Relaxed);
                    return (false, 0.);
                };
                base += backward;
            } else {
                for arc in kernel.suffix_arcs(b_state) {
                    base += g.arcs[arc].reduced_cost;
                    if !base.is_finite() {
                        self.resource_error.store(true, Ordering::Relaxed);
                        return (false, 0.);
                    }
                }
            }
            base
        } else {
            f.cost() + b.cost()
        };
        let mut cost = scalar_cost + coupled_cost;
        if self.cuts.knapsack.active
            || !g
                .coupled_kernel()
                .is_some_and(|kernel| kernel.machine_paired_join_complete())
        {
            cost += self.cuts.knapsack.join_cost(
                g,
                f.resources(),
                b.resources(),
                self.consumption_joins,
            );
        }
        if g.has_coupled_resources() && !cost.is_finite() {
            self.resource_error.store(true, Ordering::Relaxed);
            return (false, 0.);
        }
        let mut overlap = f.ng() & b.ng();
        if self.consumption_joins {
            for (bit, e) in self.ng.local_elements[vertex].iter().enumerate() {
                if g.vertices[g.source].elements.contains(e)
                    || g.vertices[g.sink].elements.contains(e)
                {
                    overlap &= !(1 << bit);
                }
            }
        }
        if overlap != 0 {
            return (false, cost);
        }
        let cost = if self.has_cuts() {
            state::concatenation_cost(
                &self.cuts.info,
                vertex,
                (f.cut_words(), f.additional_cost()),
                (b.cut_words(), b.additional_cost()),
                cost,
            )
        } else if self.cuts.presence.active() {
            cost + f.additional_cost() + b.additional_cost()
        } else {
            cost
        };
        if !cost.is_finite() {
            self.resource_error.store(true, Ordering::Relaxed);
            return (false, f64::INFINITY);
        }
        if self.cuts.presence.active() {
            let Ok(correction) = self
                .cuts
                .presence
                .join_cost(f.presence_state(), b.presence_state())
            else {
                self.resource_error.store(true, Ordering::Relaxed);
                return (false, f64::INFINITY);
            };
            let joined = cost + correction;
            if !joined.is_finite() {
                self.resource_error.store(true, Ordering::Relaxed);
                return (false, f64::INFINITY);
            }
            return (true, joined);
        }
        (true, cost)
    }
    pub fn join_cost(
        &self,
        g: &Graph<D>,
        vertex: usize,
        f: LabelRef<'_, D>,
        b: LabelRef<'_, D>,
    ) -> Option<f64> {
        match self.concatenate(g, vertex, f, b) {
            (true, cost) => Some(cost),
            _ => None,
        }
    }
    /// Join of a label reaching its end vertex with the opposite root (forward:
    /// the backward root, or the forward one for symmetric joins; backward: the
    /// forward root at the source). The join's result is not tested.
    pub(super) fn terminal_cost(&self, g: &Graph<D>, forward: bool, label: &StoredLabel<D>) -> f64 {
        if !g.has_coupled_resources()
            && !self.has_cuts()
            && !self.cuts.knapsack.active
            && !self.cuts.presence.active()
        {
            return label.cost;
        }
        let root_forward = !forward || self.consumption_joins;
        let root_vertex = if root_forward { g.source } else { g.sink };
        let (cut_words, additional_cost) = self.root_cut_state(root_vertex);
        // Root state replaces every owning payload. Copy only scalar metadata
        // instead of cloning the terminal's boxes immediately before dropping them.
        let mut root = StoredLabel {
            id: label.id,
            local_id: label.local_id,
            bucket: label.bucket,
            vertex: root_vertex,
            cost: 0.,
            original_cost: label.original_cost,
            resources: label.resources,
            ng: self.ng.vertex_bits[root_vertex],
            branch_state: None,
            presence_state: self.cuts.presence.empty_state(),
            coupled_state: g.coupled_kernel().map(|k| k.root(root_forward)),
            parent: label.parent,
            arc: label.arc,
            hops: label.hops,
            expanded: label.expanded,
            cut_words,
            additional_cost,
            half_potential: label.half_potential,
        };
        for (r, _) in g.resources.iter().enumerate() {
            root.resources[r] = g
                .root_resource(r, root_forward)
                .expect("validated terminal resource");
        }
        let (feasible, cost) = if forward && g.has_ranged_equality_sink() {
            // The meeting state is the arrival in the sink domain. The empty
            // suffix still uses the sink upper bound for knapsack cost.
            self.join_records(g, g.sink, label, &root, || {
                g.resources.iter().enumerate().all(|(r, _)| {
                    let value = label.resources[r];
                    let bounds = g.vertices[g.sink].bounds[r];
                    g.project_resource(g.sink, r, bounds, value, true) == Some(value)
                })
            })
        } else if forward {
            self.concatenate_records(g, g.sink, label, &root)
        } else {
            self.concatenate_records(g, g.source, &root, label)
        };
        if feasible {
            cost
        } else {
            f64::INFINITY
        }
    }
    pub(super) fn resources_join<F: LabelData, B: LabelData>(
        &self,
        g: &Graph<D>,
        f: &F,
        b: &B,
    ) -> bool {
        crate::labeling::standard_resources_join(
            g,
            f.resources(),
            b.resources(),
            self.consumption_joins,
        )
    }
}
