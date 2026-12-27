//! Custom callback joins and physical path recording.
use super::*;

impl CoupledKernel {
    pub(crate) fn has_single_custom_machine_resource(&self) -> bool {
        self.custom_indices.len() == 1
    }
    pub(crate) fn has_custom_machine_resource(&self) -> bool {
        !self.custom_indices.is_empty()
    }
    /// Replay the native custom solution recorder over a physical arc path
    /// and compare it with the supplied joined label states. The retained
    /// suffix program and both raw callback states must match the path.
    /// The returned value is raw machine output, not a source certificate.
    pub fn record_custom_machine_path(
        &self,
        arcs: &[usize],
        forward: &CoupledLabelState,
        backward: &CoupledLabelState,
    ) -> Result<Option<f64>> {
        let [resource] = self.custom_indices.as_slice() else {
            return Err(invalid(
                "custom machine recorder requires one custom resource",
            ));
        };
        self.record_custom_machine_resource_path(*resource, arcs, forward, backward)
    }

    /// Replay one custom-resource recorder, selected by coupled-resource index.
    pub fn record_custom_machine_resource_path(
        &self,
        resource: usize,
        arcs: &[usize],
        forward: &CoupledLabelState,
        backward: &CoupledLabelState,
    ) -> Result<Option<f64>> {
        self.check_state(forward)?;
        self.check_state(backward)?;
        if forward.suffix.is_some() || backward.suffix.is_none() {
            return Err(invalid("custom machine recorder direction mismatch"));
        }
        let index = self.custom_machine_index(resource)?;
        let (left, right) = (
            &forward.custom_machine[index],
            &backward.custom_machine[index],
        );
        if !left.accepted || !right.accepted {
            return Ok(None);
        }
        let Some(CoupledResource::CustomResource {
            increments,
            weights,
            ..
        }) = self.definitions.get(resource)
        else {
            return Err(invalid("custom machine resource unavailable"));
        };
        if arcs.iter().any(|&arc| arc >= increments.len()) {
            return Err(invalid("unknown custom machine path arc"));
        }
        let suffix: Vec<_> = backward.suffix.as_ref().unwrap().program.iter().collect();
        if !arcs.ends_with(&suffix) {
            return Ok(None);
        }
        let prefix_len = arcs.len() - suffix.len();
        let mut prefix_state = crate::graph::coupled::CustomMachineState::default();
        for &arc in &arcs[..prefix_len] {
            prefix_state.extend_forward(increments[arc], weights[arc]);
        }
        let mut suffix_state = crate::graph::coupled::CustomMachineState::default();
        for &arc in suffix.iter().rev() {
            suffix_state.extend_backward(increments[arc], weights[arc]);
        }
        let same_state = |a: &crate::graph::coupled::CustomMachineState,
                          b: &crate::graph::coupled::CustomMachineState| {
            a.cost.to_bits() == b.cost.to_bits() && a.value.to_bits() == b.value.to_bits()
        };
        if !same_state(&prefix_state, &left.state) || !same_state(&suffix_state, &right.state) {
            return Ok(None);
        }
        let replay = |backward: bool| {
            let mut state = crate::graph::coupled::CustomMachineState::default();
            let mut total = 0.;
            let mut step = |arc: usize| {
                let value = if backward {
                    state.extend_backward(increments[arc], weights[arc])
                } else {
                    state.extend_forward(increments[arc], weights[arc])
                };
                total = if value == 1e12 { 1e12 } else { total + value };
                total = state.extend_vertex() + total;
            };
            if backward {
                arcs.iter().rev().copied().for_each(&mut step);
            } else {
                arcs.iter().copied().for_each(&mut step);
            }
            total
        };
        let forward_total = replay(false);
        let backward_total = replay(true);
        if (forward_total - backward_total).abs() > 1e-6 {
            return Ok(None);
        }
        // The recorder adds the two label accumulators first, then adds the
        // callback cross term. Its tolerance check observes this exact order.
        let joined =
            left.state.concatenate(&right.state) + (left.wrapper_cost + right.wrapper_cost);
        if (joined - forward_total).abs() > 1e-6 {
            return Ok(None);
        }
        Ok(Some(forward_total))
    }

    /// Evaluate the recovered single-custom-resource wrapper for two retained
    /// labels. This raw machine cost is not a source-model join certificate.
    pub fn custom_machine_join(
        &self,
        forward: &CoupledLabelState,
        backward: &CoupledLabelState,
        previous: f64,
    ) -> Result<Option<f64>> {
        let [resource] = self.custom_indices.as_slice() else {
            return Err(invalid("custom machine join requires one custom resource"));
        };
        self.custom_machine_resource_join(*resource, forward, backward, previous)
    }

    /// Evaluate one custom callback and wrapper by coupled-resource index.
    pub fn custom_machine_resource_join(
        &self,
        resource: usize,
        forward: &CoupledLabelState,
        backward: &CoupledLabelState,
        previous: f64,
    ) -> Result<Option<f64>> {
        self.check_state(forward)?;
        self.check_state(backward)?;
        if forward.suffix.is_some() || backward.suffix.is_none() {
            return Err(invalid("custom machine join direction mismatch"));
        }
        let index = self.custom_machine_index(resource)?;
        let (left, right) = (
            &forward.custom_machine[index],
            &backward.custom_machine[index],
        );
        if !left.accepted || !right.accepted {
            return Ok(None);
        }
        let cross = left.state.concatenate(&right.state);
        Ok(
            crate::graph::coupled::CustomMachineState::contribution_accepted(cross)
                .then(|| ((cross + left.wrapper_cost) + right.wrapper_cost) + previous),
        )
    }

    /// Evaluate the forward/forward custom wrapper for a selected resource.
    /// The callback returns zero; its ordered additions remain observable.
    pub fn custom_machine_resource_forward_join(
        &self,
        resource: usize,
        first: &CoupledLabelState,
        second: &CoupledLabelState,
        previous: f64,
    ) -> Result<Option<f64>> {
        self.check_state(first)?;
        self.check_state(second)?;
        if first.suffix.is_some() || second.suffix.is_some() {
            return Err(invalid("custom machine forward join direction mismatch"));
        }
        let index = self.custom_machine_index(resource)?;
        let (left, right) = (&first.custom_machine[index], &second.custom_machine[index]);
        if !left.accepted || !right.accepted {
            return Ok(None);
        }
        Ok(Some(
            ((0.0 + left.wrapper_cost) + right.wrapper_cost) + previous,
        ))
    }

    fn custom_machine_index(&self, resource: usize) -> Result<usize> {
        self.custom_indices
            .iter()
            .position(|&entry| entry == resource)
            .ok_or_else(|| invalid("custom machine resource unavailable"))
    }
}
