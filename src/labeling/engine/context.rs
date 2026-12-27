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
    pub(super) fn coordinates_with_coupled(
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
}
