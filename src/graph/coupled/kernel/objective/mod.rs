//! Absolute model coefficients, separate from intrinsic resource activities.
use super::*;

mod accounting;
mod activities;
#[cfg(feature = "clp")]
mod lower;
mod pricing;

pub(super) use accounting::ScalarCosts;
pub use activities::CoupledPathCosts;

impl CoupledKernel {
    pub fn objective_coefficient(&self, resource: usize) -> Option<f64> {
        self.paired_associated_cost
            .filter(|&(index, _)| index == resource)
            .map(|(_, coefficient)| coefficient)
            .or_else(|| self.objective_coefficients.get(resource).copied())
    }
}

impl<const D: usize> Graph<D> {
    /// Replace model objective coefficients for accumulated resources.
    /// For paired fronts these register the original associated-variable charge;
    /// raw label pricing and selection retain their unit paired resource cost.
    /// All finite signs are accepted without negating or maximizing a front.
    /// Omitted descriptors have coefficient one. Intrinsic activities, numeric
    /// dependencies and feasibility remain unchanged.
    pub fn set_coupled_objective_coefficients(
        &mut self,
        coefficients: &[(usize, f64)],
    ) -> Result<()> {
        let Some(original) = self.coupled_kernel() else {
            return if coefficients.is_empty() {
                Ok(())
            } else {
                Err(invalid("objective coefficient requires coupled resources"))
            };
        };
        // A paired program is installed as a single descriptor. Its owner
        // coefficient affects original-variable accounting only.
        if let [CoupledResource::PairedFront { mode }] = original.definitions.as_ref() {
            let association = match coefficients {
                [] => None,
                &[(0, value)] if *mode != PairedResourceMode::Feasibility && value.is_finite() => {
                    Some((0, value))
                }
                _ => return Err(invalid("invalid accumulated objective coefficient")),
            };
            if association != original.paired_associated_cost {
                let kernel = self
                    .edit()
                    .coupled
                    .as_deref_mut()
                    .expect("installed coupled kernel");
                kernel.paired_associated_cost = association;
                kernel.identity = std::sync::Arc::new(());
            }
            return Ok(());
        }
        let mut values = vec![1.; original.definitions.len()];
        let mut seen = std::collections::HashSet::new();
        for &(resource, coefficient) in coefficients {
            if !coefficient.is_finite()
                || !seen.insert(resource)
                || !matches!(
                    original.definitions.get(resource),
                    Some(
                        CoupledResource::CustomResource { .. }
                            | CoupledResource::CumulativeCost { .. }
                    )
                )
            {
                return Err(invalid("invalid accumulated objective coefficient"));
            }
            values[resource] = coefficient;
        }
        if values.as_slice() == original.objective_coefficients.as_ref() {
            return Ok(());
        }
        let kernel = self
            .edit()
            .coupled
            .as_deref_mut()
            .expect("installed coupled kernel");
        kernel.identity = std::sync::Arc::new(());
        kernel.weighted_objective = values.iter().any(|&value| value != 1.);
        kernel.objective_coefficients = values.into();
        kernel.transitions = PreparedTransitions::new(
            &kernel.definitions,
            &kernel.slots,
            kernel.initial.len(),
            kernel.arc_count,
            kernel.cost_scale,
            &kernel.objective_coefficients,
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/graph/coupled/kernel/activity_objective_tests.rs"]
mod tests;

impl CoupledKernel {
    #[cfg(feature = "clp")]
    pub(crate) fn paired_associated_cost(&self) -> Option<(usize, f64)> {
        self.paired_associated_cost
    }
}

impl CoupledKernel {
    #[cfg(feature = "clp")]
    pub(crate) fn owner_registration_bound_is_unsupported([lower, upper]: [f64; 2]) -> bool {
        let active = upper == f64::INFINITY || upper - (1e-10 * upper.abs() + 1e-6) > 0.;
        active && lower - (1e-10 * lower.abs().max(1e-6) + 1e-6) > 1e-6
    }

    /// Explicit owner registration bounds, separate from graph resource windows.
    pub fn paired_owner_registration_bounds(&self) -> &[(usize, [f64; 2])] {
        &self.paired_owner_registration_bounds
    }
}
impl<const D: usize> Graph<D> {
    /// Retain owner-variable input bounds for preprocessing and callback admission.
    /// These do not truncate individual paired paths or add shared master rows.
    /// Missing registrations have an unbounded owner relaxation. Infinite ends
    /// are accepted; bounds from verified graph envelopes are not substituted.
    pub fn set_paired_owner_registration_bounds(
        &mut self,
        bounds: &[(usize, [f64; 2])],
    ) -> Result<()> {
        let original = self
            .coupled_kernel()
            .ok_or_else(|| invalid("owner registration bounds require paired resources"))?;
        let mut values = bounds.to_vec();
        values.sort_by_key(|&(resource, _)| resource);
        for (position, &(resource, [lower, upper])) in values.iter().enumerate() {
            if lower.is_nan()
                || upper.is_nan()
                || lower == f64::INFINITY
                || upper == f64::NEG_INFINITY
                || lower > upper
                || position > 0 && values[position - 1].0 == resource
                || !matches!(
                    original.definitions.get(resource),
                    Some(CoupledResource::PairedFront {
                        mode: PairedResourceMode::CostBounded | PairedResourceMode::CostUnbounded
                    })
                )
            {
                return Err(invalid("invalid paired owner registration bounds"));
            }
        }
        let mut kernel = original.clone();
        kernel.identity = std::sync::Arc::new(());
        kernel.paired_owner_registration_bounds = values.into();
        self.edit().coupled = Some(Box::new(kernel));
        Ok(())
    }
}
