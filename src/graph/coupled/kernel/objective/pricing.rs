//! Pricing-only accumulated activities; original resource programs stay intact.
#[cfg(feature = "clp")]
use super::super::bounds;
use super::super::{
    finite, invalid, CoupledKernel, CoupledLabelState, CoupledResource, Graph, PreparedTransitions,
    Result,
};

impl CoupledLabelState {
    pub(in super::super) fn pricing_objective(&self) -> Result<f64> {
        self.pricing_activities
            .as_ref()
            .map_or(Ok(self.resource_objective), |states| {
                states
                    .iter()
                    .try_fold(self.resource_objective, |cost, state| {
                        finite(cost + state.resource_objective)
                    })
            })
    }
}

impl CoupledKernel {
    fn prepare_pricing_activity<const D: usize>(
        &self,
        graph: &Graph<D>,
        resource: usize,
        coefficient: f64,
    ) -> Result<Self> {
        if let Ok(index) = self
            .pricing_adjustments
            .binary_search_by_key(&resource, |&(r, _)| r)
        {
            let mut activity = self.pricing_activities[index].clone();
            if activity.cost_scale != coefficient {
                activity.cost_scale = coefficient;
                activity.transitions = PreparedTransitions::new(
                    &activity.definitions,
                    &activity.slots,
                    activity.initial.len(),
                    activity.arc_count,
                    coefficient,
                    &activity.objective_coefficients,
                );
            }
            // Bounds depend on the physical graph and descriptor. Pricing
            // coefficients and reduced arc costs can change independently.
            if graph.activity_bounds_revision == Some(graph.revision) {
                activity.identity = std::sync::Arc::new(());
            } else {
                activity.refresh_bounds(graph);
            }
            activity.machine_identity = std::sync::Arc::new(());
            return Ok(activity);
        }
        let mut definition = self.definitions[resource].clone();
        match &mut definition {
            CoupledResource::CustomResource {
                forward_bound,
                backward_bound,
                ..
            } => {
                *forward_bound = None;
                *backward_bound = None;
            }
            CoupledResource::CumulativeCost {
                sink_upper,
                source_upper,
                ..
            } => {
                *sink_upper = None;
                *source_upper = None;
            }
            _ => unreachable!("validated pricing activity"),
        }
        Self::prepare_scaled(graph, vec![definition].into(), coefficient)
    }

    /// Original resource charge plus explicit pricing-only activity adjustments.
    /// Unlike `replay`, this value is not the original model objective.
    pub fn replay_pricing(&self, arcs: &[usize]) -> Result<Option<f64>> {
        if self.machine_paired_join_complete() && self.paired_path_is_complete(arcs)? {
            let Some((mut cost, _)) = self.joined_machine_path(arcs)? else {
                return Ok(None);
            };
            for activity in self.pricing_activities.iter() {
                let Some(extra) = activity.replay(arcs)? else {
                    return Ok(None);
                };
                cost = finite(cost + extra)?;
            }
            return Ok(Some(cost));
        }
        self.replay_state(arcs)?
            .map(|(state, _)| state.pricing_objective())
            .transpose()
    }

    pub fn join(&self, f: &CoupledLabelState, b: &CoupledLabelState) -> Result<Option<f64>> {
        let Some(mut cost) = self.join_original(f, b)? else {
            return Ok(None);
        };
        if let (Some(front), Some(back)) = (&f.pricing_activities, &b.pricing_activities) {
            for ((kernel, front), back) in self
                .pricing_activities
                .iter()
                .zip(front.iter())
                .zip(back.iter())
            {
                let Some(extra) = kernel.join_original(front, back)? else {
                    return Ok(None);
                };
                cost = finite(cost + extra)?;
            }
        }
        Ok(Some(cost))
    }

    pub(crate) fn join_resource_objective(
        &self,
        f: &CoupledLabelState,
        b: &CoupledLabelState,
    ) -> Result<Option<f64>> {
        Ok(self.join_objective_costs(f, b)?.map(|(pricing, _)| pricing))
    }

    pub(crate) fn join_objective_costs(
        &self,
        f: &CoupledLabelState,
        b: &CoupledLabelState,
    ) -> Result<Option<(f64, f64)>> {
        let Some(original) = self.join_associated_objective(f, b)? else {
            return Ok(None);
        };
        let Some(mut pricing) = self.join_original_objective(f, b)? else {
            return Ok(None);
        };
        if let (Some(front), Some(back)) = (&f.pricing_activities, &b.pricing_activities) {
            for ((kernel, front), back) in self
                .pricing_activities
                .iter()
                .zip(front.iter())
                .zip(back.iter())
            {
                let Some(extra) = kernel.join_original_objective(front, back)? else {
                    return Ok(None);
                };
                pricing = finite(pricing + extra)?;
            }
        }
        Ok(Some((pricing, original)))
    }

    /// Enclose the pricing objective separately from the original objective.
    /// Every component uses directed replay and the same cooperative budget.
    #[cfg(feature = "clp")]
    pub fn certify_pricing_with_budget(
        &self,
        arcs: &[usize],
        work: &mut usize,
        deadline: Option<std::time::Instant>,
    ) -> Option<(bool, [f64; 2])> {
        let (valid, mut cost) = self.certify_with_paired_coefficient(arcs, work, deadline, 1.)?;
        if !valid {
            return Some((false, [0.; 2]));
        }
        for &(resource, coefficient) in self.pricing_adjustments.iter() {
            let (valid, activity) =
                self.certify_accumulated_activity(resource, arcs, work, deadline)?;
            if !valid {
                return Some((false, [0.; 2]));
            }
            *work = work.checked_sub(1)?;
            let extra = bounds::Range {
                lo: activity[0],
                hi: activity[1],
            }
            .multiply(bounds::Range::point(coefficient));
            cost = [
                crate::core::rounding::add_down(cost[0], extra.lo)?,
                crate::core::rounding::add_up(cost[1], extra.hi)?,
            ];
        }
        if deadline.is_some_and(|limit| std::time::Instant::now() >= limit) {
            None
        } else {
            Some((true, cost))
        }
    }
}

impl<const D: usize> Graph<D> {
    /// Replace pricing-only charges on deterministic custom/cumulative activities.
    /// Each pair is (original descriptor index, additive pricing coefficient).
    /// Original charges, feasibility and descriptor identities remain unchanged.
    /// Zero coefficients clear an adjustment. Duplicate indices and other
    /// resource families are errors; failure leaves the graph untouched.
    ///
    /// This is a numerical pricing objective. Multiplication and accumulation
    /// retain ordered binary64 arithmetic; the separate pricing certificate
    /// encloses the corresponding source expression. Updating these charges
    /// invalidates old prepared pricing states, including cached raw forks.
    pub fn set_coupled_pricing_adjustments(&mut self, adjustments: &[(usize, f64)]) -> Result<()> {
        let Some(original) = self.coupled_kernel() else {
            return if adjustments.is_empty() {
                Ok(())
            } else {
                Err(invalid("pricing activity requires coupled resources"))
            };
        };
        let mut ordered = std::borrow::Cow::Borrowed(adjustments);
        if !adjustments.is_sorted_by_key(|&(resource, _)| resource) {
            ordered.to_mut().sort_by_key(|&(resource, _)| resource);
        }
        let mut previous = None;
        for &(resource, coefficient) in ordered.iter() {
            if previous == Some(resource) || !coefficient.is_finite() {
                return Err(invalid("invalid or duplicate pricing activity"));
            }
            previous = Some(resource);
            let definition = original
                .definitions
                .get(resource)
                .ok_or_else(|| invalid("unknown pricing activity descriptor"))?;
            if !matches!(
                definition,
                CoupledResource::CustomResource { .. } | CoupledResource::CumulativeCost { .. }
            ) {
                return Err(invalid(
                    "pricing activity requires a deterministic accumulated resource",
                ));
            }
            // Installed quantities are immutable. An unchecked arc edit can
            // change their required length, including on an otherwise identical update.
            if coefficient != 0. && original.arc_count != self.arcs.len() {
                definition.validate(self, resource, &original.definitions)?;
            }
        }
        let active = ordered.iter().filter(|(_, coefficient)| *coefficient != 0.);
        if active.clone().eq(original.pricing_adjustments.iter()) {
            return Ok(());
        }

        let activities = active
            .map(|&(resource, coefficient)| {
                original.prepare_pricing_activity(self, resource, coefficient)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ordered = ordered.into_owned();
        ordered.retain(|(_, coefficient)| *coefficient != 0.);
        let kernel = self
            .edit()
            .coupled
            .as_deref_mut()
            .expect("installed coupled kernel");
        kernel.identity = std::sync::Arc::new(());
        kernel.pricing_adjustments = ordered.into();
        kernel.pricing_activities = activities.into();
        self.activity_bounds_revision = Some(self.revision);
        Ok(())
    }

    /// Replay the pricing resource objective; original charges use
    /// `coupled_path_cost`. Arguments are physical arc positions.
    pub fn coupled_pricing_path_cost(&self, arcs: &[usize]) -> Result<Option<f64>> {
        // A complete feasibility-only paired route is decided by joining
        // directional states. Replaying only its forward state can disagree
        // with the retained enumeration split. Partial paths keep the
        // forward-replay contract.
        if self.coupled_kernel().is_some_and(|kernel| {
            kernel.machine_paired_join_complete()
                && kernel.has_complete_machine_inspection_contribution()
        }) && arcs
            .first()
            .and_then(|&index| self.arcs.get(index))
            .is_some_and(|arc| arc.tail == self.source)
            && arcs
                .last()
                .and_then(|&index| self.arcs.get(index))
                .is_some_and(|arc| arc.head == self.sink)
        {
            return self.coupled_kernel().unwrap().replay_pricing(arcs);
        }
        self.coupled_kernel()
            .map_or(Ok(Some(0.)), |kernel| kernel.replay_pricing(arcs))
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/graph/coupled/kernel/activity_pricing_tests.rs"]
mod tests;
