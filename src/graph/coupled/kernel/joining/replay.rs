//! Reconstruct paired objectives at the splits of a physical path.
type JoinRecorder<'a> =
    dyn FnMut(&CoupledLabelState, &CoupledLabelState) -> Result<Option<f64>> + 'a;

use super::*;

impl CoupledKernel {
    // Keep completed suffixes available if an earlier extension fails.
    // Matching can still succeed at a later split, while bounds require every split.
    fn build_path_suffixes(
        &self,
        arcs: &[usize],
        suffixes: &mut [Option<Box<CoupledLabelState>>],
        workspace: &mut CoupledWorkspace,
        mut charge: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        suffixes[arcs.len()] = Some(self.root(false));
        for index in (0..arcs.len()).rev() {
            charge()?;
            let Some(suffix) = suffixes[index + 1].as_deref() else {
                break;
            };
            let Some((next, _)) =
                self.extend_internal(suffix, arcs[index], false, false, false, workspace)?
            else {
                break;
            };
            suffixes[index] = Some(next);
        }
        Ok(())
    }

    /// Reconstruct a paired join of a physical path.
    /// A route exported from enumeration no longer carries its split states,
    /// so check every split using the same resource extensions and join.
    pub(in super::super) fn joined_machine_path(
        &self,
        arcs: &[usize],
    ) -> Result<Option<(f64, Option<f64>)>> {
        self.joined_machine_path_matching(arcs, None)
    }

    /// Enclose the paired contribution of all successful split joins of a
    /// physical path. Other resource charges are certified independently.
    pub(in super::super) fn joined_machine_path_bounds(
        &self,
        arcs: &[usize],
        work: &mut usize,
        deadline: Option<std::time::Instant>,
        coefficient: f64,
    ) -> Option<Option<[f64; 2]>> {
        if !self.machine_paired_join_complete() {
            return None;
        }
        let mut take = |amount: usize| {
            if deadline.is_some_and(|end| std::time::Instant::now() >= end) {
                return None;
            }
            *work = work.checked_sub(amount)?;
            Some(())
        };
        take(arcs.len().checked_add(1)?)?;
        if !self.paired_path_is_complete(arcs).ok()? {
            return Some(None);
        }
        let mut suffixes = vec![None; arcs.len() + 1];
        let mut workspace = CoupledWorkspace::default();
        self.build_path_suffixes(arcs, &mut suffixes, &mut workspace, || {
            take(1).ok_or_else(|| incomplete("paired path bound budget exhausted"))
        })
        .ok()?;
        let mut prefix = self.root(true);
        let mut bounds: Option<[f64; 2]> = None;
        for index in 0..=arcs.len() {
            take(1)?;
            if let Some(suffix) = suffixes[index].as_deref() {
                if let Some(cost) = self
                    .join_original_objective_using(&prefix, suffix, Some(coefficient))
                    .ok()?
                {
                    match &mut bounds {
                        Some([lower, upper]) => {
                            *lower = lower.min(cost);
                            *upper = upper.max(cost);
                        }
                        None => bounds = Some([cost, cost]),
                    }
                }
            }
            if index == arcs.len() {
                break;
            }
            let Some((next, _)) = self
                .extend_internal(&prefix, arcs[index], true, false, false, &mut workspace)
                .ok()?
            else {
                break;
            };
            prefix = next;
        }
        take(0)?;
        Some(bounds)
    }

    pub(crate) fn joined_machine_path_matching(
        &self,
        arcs: &[usize],
        selected: Option<f64>,
    ) -> Result<Option<(f64, Option<f64>)>> {
        self.joined_machine_path_matching_using(arcs, selected, None, None)
    }

    /// Recompose the original resource charge with an owner-associated paired
    /// coefficient, without subtracting an already rounded mixed total.
    pub(crate) fn joined_machine_path_matching_with_paired_coefficient(
        &self,
        arcs: &[usize],
        selected: Option<f64>,
        coefficient: f64,
    ) -> Result<Option<(f64, Option<f64>)>> {
        if !coefficient.is_finite() {
            return Err(invalid("nonfinite paired associated objective coefficient"));
        }
        self.joined_machine_path_matching_using(arcs, selected, Some(coefficient), None)
    }

    fn joined_machine_path_matching_using(
        &self,
        arcs: &[usize],
        selected: Option<f64>,
        coefficient: Option<f64>,
        mut recorder: Option<&mut JoinRecorder<'_>>,
    ) -> Result<Option<(f64, Option<f64>)>> {
        if !self.machine_paired_join_complete() {
            return Err(invalid("paired machine path unavailable"));
        }
        if !self.paired_path_is_complete(arcs)? {
            return Ok(None);
        }
        let mut suffixes = vec![None; arcs.len() + 1];
        let mut workspace = CoupledWorkspace::default();
        let mut unresolved = self
            .build_path_suffixes(arcs, &mut suffixes, &mut workspace, || Ok(()))
            .err();
        let mut prefix = self.root(true);
        for index in 0..=arcs.len() {
            if let Some(suffix) = suffixes[index].as_deref() {
                match self.join_original_objective_using(&prefix, suffix, coefficient) {
                    Ok(Some(cost)) => match self.paired_machine_join_checked(
                        0,
                        &prefix,
                        suffix,
                        descriptor::FrontierBudget::default(),
                    ) {
                        descriptor::FrontierOutcome::Complete(selection) => {
                            // Enumeration publishes raw join values; ordinary pricing
                            // publishes recorder values. Preserve the raw interpretation
                            // when it matches, then validate the recorded interpretation.
                            if selected.is_none_or(|value| selection.dependent == Some(value)) {
                                return Ok(Some((cost, selection.dependent)));
                            }
                            if selection.dependent.is_some() {
                                if let Some(record) = recorder.as_mut() {
                                    match record(&prefix, suffix) {
                                        Ok(Some(value)) if selected == Some(value) => {
                                            let cost = finite(
                                                self.cost_scale
                                                    * finite(
                                                        coefficient.unwrap_or(
                                                            self.paired_associated_coefficient(),
                                                        ) * value,
                                                    )?,
                                            )?;
                                            return Ok(Some((cost, Some(value))));
                                        }
                                        Ok(_) => {}
                                        Err(error) => {
                                            if unresolved.is_none() {
                                                unresolved = Some(error);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        descriptor::FrontierOutcome::Empty => {}
                        descriptor::FrontierOutcome::Unknown(reason) => {
                            if unresolved.is_none() {
                                unresolved = Some(incomplete(format!(
                                    "paired machine selection unavailable: {reason:?}"
                                )));
                            }
                        }
                    },
                    Ok(None) => {}
                    Err(error) => {
                        if unresolved.is_none() {
                            unresolved = Some(error);
                        }
                    }
                }
            }
            if index == arcs.len() {
                break;
            }
            let next = match self.extend_internal(
                &prefix,
                arcs[index],
                true,
                false,
                false,
                &mut workspace,
            ) {
                Ok(Some((next, _))) => next,
                Ok(None) => break,
                Err(error) => {
                    if unresolved.is_none() {
                        unresolved = Some(error);
                    }
                    break;
                }
            };
            prefix = next;
        }
        if let Some(error) = unresolved {
            return Err(error);
        }
        Ok(None)
    }
}

impl<const D: usize> Graph<D> {
    /// Replay exported recorder coordinates against every retained physical split.
    #[cfg(feature = "clp")]
    pub(crate) fn recorded_paired_path_matching(
        &self,
        arcs: &[usize],
        selected: Option<f64>,
    ) -> Result<Option<(f64, Option<f64>)>> {
        let kernel = self
            .coupled_kernel()
            .ok_or_else(|| invalid("paired kernel unavailable"))?;
        let resource = kernel
            .retained_paired_machine_resource()
            .ok_or_else(|| invalid("paired recorder resource unavailable"))?;
        let mut record = |forward: &CoupledLabelState, backward: &CoupledLabelState| match self
            .reconstruct_paired_machine_join_for_path(
                resource,
                forward,
                backward,
                arcs,
                0,
                descriptor::FrontierBudget::default(),
            ) {
            descriptor::FrontierOutcome::Complete(value) => value
                .path
                .dependent
                .last()
                .copied()
                .map(Some)
                .ok_or_else(|| incomplete("paired recorder terminal unavailable")),
            descriptor::FrontierOutcome::Empty => Ok(None),
            descriptor::FrontierOutcome::Unknown(reason) => Err(incomplete(format!(
                "paired recorder replay unavailable: {reason:?}"
            ))),
        };
        kernel.joined_machine_path_matching_using(
            arcs,
            selected,
            Some(kernel.paired_associated_coefficient()),
            Some(&mut record),
        )
    }
}
