use super::*;
/// The read-only engine state a labeling sweep reads; both directions can
/// share it across threads.
#[derive(Clone, Copy)]
pub(super) struct Context<'a, const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    pub(super) grid: &'a BucketGraph,
    pub(super) ng: &'a PreparedNg,
    pub(super) branching: &'a crate::pricing::restrictions::RyanFosterResources,
    pub(super) forbidden_arcs: &'a [bool],
    pub(super) cuts: &'a EngineCuts,
    pub(super) controls: &'a EngineControls<D>,
    pub(super) phase: Phase,
    pub(super) consumption_joins: bool,
    pub(super) symmetric_costs: &'a [f64],
    pub(super) coupled_costs: bool,
    pub(super) coupled_completion: &'a [CoupledCompletion; 2],
    pub(super) resource_error: &'a AtomicBool,
    pub(super) load_completion: Option<&'a super::load_completion::LoadCompletion>,
}
impl<'a, const D: usize> Context<'a, D> {
    /// A paired piece's first/last endpoint determines its indexing axis.
    pub(in crate::labeling::engine) fn label_coordinates<L: LabelData>(
        &self,
        g: &Graph<D>,
        forward: bool,
        label: &L,
    ) -> Option<[f64; 2]> {
        self.coordinates_with_coupled(g, forward, label.resources(), label.coupled_state())
    }

    #[inline(always)]
    fn coordinates_with_coupled(
        &self,
        g: &Graph<D>,
        forward: bool,
        resources: &[f64],
        state: Option<&crate::graph::coupled::CoupledLabelState>,
    ) -> Option<[f64; 2]> {
        self.grid
            .coordinates_with_paired(g, forward, resources, state)
    }
    pub(super) fn split_paired_label(
        &self,
        g: &Graph<D>,
        forward: bool,
        mut label: StoredLabel<D>,
    ) -> Result<Vec<StoredLabel<D>>> {
        if !matches!(self.controls.paired_split_strategy, 1 | 2) {
            return Ok(vec![label]);
        }
        let kernel = g
            .coupled_kernel()
            .ok_or_else(|| invalid("missing paired split kernel"))?;
        let base = self.grid.resource_slots.first().copied();
        let vertex = self.grid.internal[label.vertex];
        let mut ends: Vec<_> = self.grid.direction(forward).corners[vertex]
            .iter()
            .map(|point| point[0])
            .collect();
        ends.push(self.grid.upper[vertex][0]);
        ends.sort_by(f64::total_cmp);
        ends.dedup_by(|a, b| *a == *b);
        let state = label
            .coupled_state
            .take()
            .ok_or_else(|| invalid("missing paired split state"))?;
        let pieces = kernel.split_paired_label(
            state,
            self.controls.paired_split_strategy,
            self.grid.middle,
            &ends,
            [
                self.grid.lower[vertex][0],
                self.grid.upper[vertex][0],
                self.grid.step[0],
            ],
        )?;
        let mut output = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let mut next = label.clone();
            next.coupled_state = Some(piece.state);
            next.cost = piece.cost;
            next.original_cost = piece.original_cost;
            if let Some(base) = base {
                next.resources[base] = piece.coordinate;
            }
            let q = self
                .label_coordinates(g, forward, &next)
                .ok_or_else(|| incomplete("paired split coordinate is unavailable"))?;
            let bucket = self
                .grid
                .bucket_id_checked(forward, vertex, q)
                .map_err(|_| incomplete("paired split bucket coordinate is unrepresentable"))?
                .ok_or_else(|| incomplete("paired split bucket coordinate is outside the grid"))?;
            next.bucket = BucketId { vertex, bucket };
            output.push(next);
        }
        Ok(output)
    }
    pub(super) fn has_cuts(&self) -> bool {
        !self.cuts.inputs.is_empty() || !self.cuts.kpath.is_empty()
    }
    pub(super) fn runtime_bidirectional(&self) -> bool {
        self.controls.bidirectional
            && !self.controls.backward_only
            && (self.controls.bidirectional_mode == 1
                || (self.controls.bidirectional_mode == 2 && self.phase.exact()))
    }
    /// The meeting vertex's NG bits and cut supports.
    pub(super) fn vertex_step(&self, label: &mut StoredLabel<D>) {
        self.vertex_step_with_branching::<true>(label);
    }
    #[inline(always)]
    pub(super) fn vertex_step_with_branching<const BRANCHING: bool>(
        &self,
        label: &mut StoredLabel<D>,
    ) {
        if let Some(state) = &mut label.coupled_state {
            state.custom_machine_enter_vertex();
        }
        label.ng |= self.ng.vertex_bits[label.vertex];
        if BRANCHING {
            let valid = self.branching.visit(&mut label.branch_state, label.vertex);
            debug_assert!(valid, "extension checked the target's branch resource");
        }
        if let Some(v) = self.cuts.info.vertices.get(label.vertex) {
            state::apply_vertex_support(
                &mut label.cut_words,
                &mut label.additional_cost,
                &v.support,
            );
        }
    }
    /// Cut state of a root label at its terminal vertex.
    pub(super) fn root_cut_state(&self, vertex: usize) -> ([u32; LIMITED_WORDS], f64) {
        let mut words = [0; LIMITED_WORDS];
        let mut additional = 0.;
        if let Some(v) = self.cuts.info.vertices.get(vertex) {
            state::apply_vertex_support(&mut words, &mut additional, &v.support);
        }
        (words, additional)
    }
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
    #[inline(always)]
    pub(super) fn extend(
        &self,
        g: &Graph<D>,
        forward: bool,
        arc: &BucketArc,
        from: LabelRef<'_, D>,
    ) -> Option<StoredLabel<D>> {
        self.extend_resources_kept::<true>(g, forward, arc, from)
            .map(|(label, _)| label)
    }
    /// `extend`, also returning the label's resources as a value: reading
    /// them back from the new label (two 8-byte stores, one 16-byte load)
    /// stalls on store forwarding.
    #[inline(always)]
    pub(super) fn extend_resources_kept<const BRANCHING: bool>(
        &self,
        g: &Graph<D>,
        forward: bool,
        arc: &BucketArc,
        from: LabelRef<'_, D>,
    ) -> Option<(StoredLabel<D>, crate::graph::ResourceValues<D>)> {
        match from {
            LabelRef::Ordinary(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::Extended(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::Branched(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::Compact2(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::Compact4(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::Compact8(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::Auxiliary2(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::Auxiliary4(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::Auxiliary8(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::AuxiliaryFull(label, id) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, id)
            }
            LabelRef::Full(label) => {
                self.extend_record::<BRANCHING, _>(g, forward, arc, label, label.id)
            }
        }
    }
    #[inline(always)]
    pub(super) fn extend_record<const BRANCHING: bool, L: LabelData>(
        &self,
        g: &Graph<D>,
        forward: bool,
        arc: &BucketArc,
        from: &L,
        id: usize,
    ) -> Option<(StoredLabel<D>, crate::graph::ResourceValues<D>)> {
        if self.has_cuts() {
            self.extend_record_with_cuts::<BRANCHING, true, L>(g, forward, arc, from, id)
        } else {
            self.extend_record_with_cuts::<BRANCHING, false, L>(g, forward, arc, from, id)
        }
    }
    #[inline(always)]
    pub(super) fn extend_record_with_cuts<const BRANCHING: bool, const CUTS: bool, L: LabelData>(
        &self,
        g: &Graph<D>,
        forward: bool,
        arc: &BucketArc,
        from: &L,
        id: usize,
    ) -> Option<(StoredLabel<D>, crate::graph::ResourceValues<D>)> {
        self.extend_record_with_workspace::<BRANCHING, CUTS, L>(
            g,
            forward,
            arc,
            from,
            id,
            &mut Default::default(),
        )
    }
    /// Target vertex and resources after an admissible arc.
    #[inline(always)]
    fn extend_resources<L: LabelData>(
        &self,
        g: &Graph<D>,
        forward: bool,
        arc: &BucketArc,
        from: &L,
    ) -> Option<(usize, crate::graph::ResourceValues<D>)> {
        let physical = &g.arcs[arc.physical];
        if g.max_route_arcs().is_some() && (physical.head == g.source || physical.tail == g.sink) {
            return None;
        }
        if self
            .forbidden_arcs
            .get(arc.physical)
            .copied()
            .unwrap_or(false)
            || physical.reduced_cost >= NO_ROUTE_COST
        {
            return None;
        }
        let vertex = if forward {
            physical.head
        } else {
            physical.tail
        };
        let mut q = crate::graph::ResourceValues::<D>::from_slice(from.resources());
        if self.phase.jump_arcs {
            if let Some(jump) = arc.jump {
                let point = self.grid.direction(forward).corners[arc.from.vertex][jump];
                let mut raised = q;
                for (axis, &slot) in self.grid.resource_slots.iter().enumerate() {
                    if g.resources[slot] == ResourceKind::Equality {
                        continue;
                    }
                    raised[slot] = if forward {
                        raised[slot].max(point[axis])
                    } else {
                        raised[slot].min(point[axis])
                    };
                }
                q = raised;
            }
        }
        let mut resources: crate::graph::ResourceValues<D> =
            crate::labeling::ScalarResourceKernel::<D>::extend_active(g, physical, q.0, forward)?
                .into();
        if !forward {
            self.grid
                .restrict_backward_arrival(g, vertex, &mut resources)?;
        }
        Some((vertex, resources))
    }

    /// Whether a sweep without cuts or branching can decide insertion from
    /// scalar values alone, before building a label record.
    pub(super) fn scalar_extensions(&self, g: &Graph<D>) -> bool {
        !self.has_cuts()
            && self.branching.resources == 0
            && !g.has_coupled_resources()
            && self.grid.paired_vertices.is_none()
            && !self.cuts.presence.active()
            && self.cuts.info.vertices.is_empty()
            && self.load_completion.is_none()
    }

    /// `extend_record` under `scalar_extensions`, without the label record.
    #[inline(always)]
    pub(super) fn extend_scalar<L: LabelData>(
        &self,
        g: &Graph<D>,
        forward: bool,
        arc: &BucketArc,
        from: &L,
    ) -> Option<ScalarExtension<D>> {
        let physical = &g.arcs[arc.physical];
        let (vertex, resources) = self.extend_resources(g, forward, arc, from)?;
        let transition = if forward {
            &self.ng.forward[arc.physical]
        } else {
            &self.ng.backward[arc.physical]
        };
        let ng = transition.extend(from.ng(), 0)?;
        let internal = self.grid.internal[vertex];
        let coordinate = self.grid.coordinate(resources.as_ref());
        let bucket = match self.grid.bucket_id_checked(forward, internal, coordinate) {
            Ok(bucket) => bucket?,
            Err(()) => {
                self.resource_error.store(true, Ordering::Relaxed);
                return None;
            }
        };
        let reduced_increment = self
            .symmetric_costs
            .get(arc.physical)
            .copied()
            .unwrap_or(physical.reduced_cost);
        Some(ScalarExtension {
            vertex,
            bucket: BucketId {
                vertex: internal,
                bucket,
            },
            axis: coordinate[0],
            // The added zero is the coupled cost of the general extension;
            // keep its effect on signed zeros.
            cost: reduced_increment + from.cost() + 0.,
            original_cost: physical.cost + from.original_cost() + 0.,
            resources,
            ng,
            hops: from.hops() + 1,
            additional_cost: from.additional_cost(),
            half_potential: self
                .cuts
                .info
                .vertex_cut_potential
                .get(vertex)
                .map_or(0.0, |&p| 0.5 * p),
        })
    }

    /// Hot sweeps retain one private workspace across physical extensions.
    #[inline(always)]
    pub(super) fn extend_record_with_workspace<
        const BRANCHING: bool,
        const CUTS: bool,
        L: LabelData,
    >(
        &self,
        g: &Graph<D>,
        forward: bool,
        arc: &BucketArc,
        from: &L,
        id: usize,
        workspace: &mut crate::graph::coupled::CoupledWorkspace,
    ) -> Option<(StoredLabel<D>, crate::graph::ResourceValues<D>)> {
        let physical = &g.arcs[arc.physical];
        let (vertex, mut resources) = self.extend_resources(g, forward, arc, from)?;
        let arc_branch_state = if BRANCHING && !self.branching.arcs.is_empty() {
            let mut state = from.branch_state().clone();
            if !self.branching.traverse_arc(&mut state, arc.physical)
                || !self.branching.can_visit(&state, vertex)
            {
                return None;
            }
            Some(state)
        } else {
            if BRANCHING && !self.branching.can_visit(from.branch_state(), vertex) {
                return None;
            }
            None
        };
        let (mut coupled_state, coupled_cost) = if let Some(kernel) = g.coupled_kernel() {
            let Some(state) = from.coupled_state() else {
                self.resource_error.store(true, Ordering::Relaxed);
                return None;
            };
            match if self.consumption_joins {
                kernel.extend_reversal_with_workspace(state, arc.physical, forward, workspace)
            } else {
                kernel.extend_with_workspace(state, arc.physical, forward, workspace)
            } {
                Ok(Some((state, cost))) => (Some(state), cost),
                Ok(None) => return None,
                Err(_) => {
                    self.resource_error.store(true, Ordering::Relaxed);
                    return None;
                }
            }
        } else {
            (None, 0.)
        };
        if self.grid.paired_vertices.is_some() {
            let coordinate = self
                .coordinates_with_coupled(g, forward, resources.as_ref(), coupled_state.as_deref())
                .map(|q| q[0]);
            let Some(coordinate) = coordinate else {
                self.resource_error.store(true, Ordering::Relaxed);
                return None;
            };
            if let Some(&base) = self.grid.resource_slots.first() {
                let mut paired = resources;
                paired[base] = coordinate;
                resources = paired;
            }
        }
        let transition = if forward {
            &self.ng.forward[arc.physical]
        } else {
            &self.ng.backward[arc.physical]
        };
        let ng = transition.extend(from.ng(), 0)?;
        let internal = self.grid.internal[vertex];
        let bucket = match self.grid.bucket_id_checked(
            forward,
            internal,
            self.coordinates_with_coupled(
                g,
                forward,
                resources.as_ref(),
                coupled_state.as_deref(),
            )?,
        ) {
            Ok(bucket) => bucket?,
            Err(()) => {
                self.resource_error.store(true, Ordering::Relaxed);
                return None;
            }
        };
        let mut additional_cost = from.additional_cost();
        let cut_words = if CUTS {
            let table = if forward {
                &self.cuts.info.forward
            } else {
                &self.cuts.info.backward
            };
            state::changed_along_arc(
                from.cut_words(),
                &mut additional_cost,
                &table[arc.physical].ordinary,
            )
        } else {
            let mut words = [0; LIMITED_WORDS];
            words[..from.cut_words().len()].copy_from_slice(from.cut_words());
            words
        };
        let presence_state = if self.cuts.presence.active() {
            let (next, increment) = self
                .cuts
                .presence
                .extend(from.presence_state(), arc.physical)
                .expect("validated engine presence state and cost range");
            additional_cost += increment;
            next
        } else {
            from.presence_state().clone()
        };
        let reduced_increment = self
            .symmetric_costs
            .get(arc.physical)
            .copied()
            .unwrap_or(physical.reduced_cost);
        let (cost, original_cost) = if let Some(next) = coupled_state.as_mut() {
            let Some(previous) = from.coupled_state() else {
                self.resource_error.store(true, Ordering::Relaxed);
                return None;
            };
            // Arc/cut support changes above retain their separate additional
            // accumulator. Only physical scalar costs enter this baseline.
            match next.account_extension(previous, reduced_increment, physical.cost) {
                Ok(costs) => costs,
                Err(_) => {
                    self.resource_error.store(true, Ordering::Relaxed);
                    return None;
                }
            }
        } else {
            (
                reduced_increment + from.cost() + coupled_cost,
                physical.cost + from.original_cost() + coupled_cost,
            )
        };
        if g.has_coupled_resources() && (!cost.is_finite() || !original_cost.is_finite()) {
            self.resource_error.store(true, Ordering::Relaxed);
            return None;
        }
        Some((
            StoredLabel {
                id: 0,
                local_id: 0,
                bucket: BucketId {
                    vertex: internal,
                    bucket,
                },
                vertex,
                cost,
                original_cost,
                resources,
                ng,
                // Like NG state, a crossing label excludes its meeting vertex.
                branch_state: if BRANCHING {
                    arc_branch_state.unwrap_or_else(|| from.branch_state().clone())
                } else {
                    None
                },
                presence_state,
                coupled_state,
                parent: Some(id),
                arc: Some(arc.physical),
                hops: from.hops() + 1,
                expanded: false,
                cut_words,
                additional_cost,
                half_potential: self
                    .cuts
                    .info
                    .vertex_cut_potential
                    .get(vertex)
                    .map_or(0.0, |&p| 0.5 * p),
            },
            resources,
        ))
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

/// An extension's scalar values, enough to test dominance. The much larger
/// `StoredLabel` is built only for the minority of extensions that are kept.
#[derive(Clone, Copy)]
pub(super) struct ScalarExtension<const D: usize> {
    pub(super) vertex: usize,
    pub(super) bucket: BucketId,
    /// First bucket coordinate, compared with the bidirectional midpoint.
    pub(super) axis: f64,
    pub(super) resources: crate::graph::ResourceValues<D>,
    cost: f64,
    original_cost: f64,
    /// Before the target vertex itself enters the NG set.
    ng: NgMask,
    hops: usize,
    additional_cost: f64,
    half_potential: f64,
}
impl<const D: usize> ScalarExtension<D> {
    /// The dominance fields once `vertex_bits` have entered the NG set.
    #[inline(always)]
    pub(super) fn hot(&self, vertex_bits: NgMask) -> HotLabel<D> {
        HotLabel {
            key: (self.half_potential + self.additional_cost) + (0.0 + self.cost),
            cost: self.cost,
            additional_cost: self.additional_cost,
            resources: self.resources.0,
            hops: self.hops,
            ng: self.ng | vertex_bits,
        }
    }
    #[inline(always)]
    pub(super) fn label(&self, parent: usize, arc: usize) -> StoredLabel<D> {
        StoredLabel {
            id: 0,
            local_id: 0,
            bucket: self.bucket,
            vertex: self.vertex,
            cost: self.cost,
            original_cost: self.original_cost,
            resources: self.resources,
            ng: self.ng,
            branch_state: None,
            presence_state: None,
            coupled_state: None,
            parent: Some(parent),
            arc: Some(arc),
            hops: self.hops,
            expanded: false,
            cut_words: [0; LIMITED_WORDS],
            additional_cost: self.additional_cost,
            half_potential: self.half_potential,
        }
    }
}
