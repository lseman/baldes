//! Arc extension and deferred materialization of scalar labels.
use super::*;

impl<const D: usize> Context<'_, D> {
    #[inline(always)]
    pub(in crate::labeling::engine) fn extend(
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
    pub(in crate::labeling::engine) fn extend_resources_kept<const BRANCHING: bool>(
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
    pub(in crate::labeling::engine) fn extend_record<const BRANCHING: bool, L: LabelData>(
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
    pub(in crate::labeling::engine) fn extend_record_with_cuts<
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
        let transition = if forward {
            &self.ng.forward[arc.physical]
        } else {
            &self.ng.backward[arc.physical]
        };
        let ng = transition.extend(from.ng(), 0)?;
        let physical = &g.arcs[arc.physical];
        let (vertex, resources) = self.extend_resources(g, forward, arc, from)?;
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
