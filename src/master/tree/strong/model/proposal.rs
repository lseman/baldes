//! Construct child restrictions and generate mapped proposals.
use super::*;

impl Proposal {
    /// Only explicit mapped payloads own mapped selection metadata. Display
    /// names may intentionally overlap generators from other producers.
    pub(super) fn mapped_registration_name(&self) -> Option<&str> {
        if self.origin.is_some() {
            return None;
        }
        match &self.restriction {
            Restriction::Mapped(variable) | Restriction::Aggregate { variable, .. } => {
                Some(variable.name.as_str())
            }
            _ => None,
        }
    }

    pub(super) fn history_exclusion_key(&self) -> &str {
        match self.restriction {
            // A class family can publish many sequences with one display name.
            // Only the same logical generator is already supplied by history.
            Restriction::Component(_) | Restriction::GeneratedComponent { .. } => &self.history_key,
            _ => &self.name,
        }
    }

    pub(super) fn lower_fraction(&self) -> f64 {
        if let Restriction::Component(class) | Restriction::GeneratedComponent { class, .. } =
            &self.restriction
        {
            component::split_bounds(self.value, !class.sequence.bounds.is_empty())
                .map_or(f64::NAN, |(lower, _)| self.value - lower)
        } else if matches!(self.restriction, Restriction::Aggregate { .. }) {
            crate::master::model::aggregate_projection::fractional_distances(self.value)
                .map_or(f64::NAN, |distances| distances.0)
        } else {
            self.value - self.value.floor()
        }
    }

    pub(super) fn distance(&self, side: usize) -> f64 {
        if let Restriction::Component(class) | Restriction::GeneratedComponent { class, .. } =
            &self.restriction
        {
            component::split_bounds(self.value, !class.sequence.bounds.is_empty()).map_or(
                f64::NAN,
                |(lower, upper)| {
                    if side == 0 {
                        self.value - lower
                    } else {
                        upper - self.value
                    }
                },
            )
        } else {
            let fraction = self.lower_fraction();
            if side == 0 {
                fraction
            } else {
                1. - fraction
            }
        }
    }

    pub(super) fn children<const D: usize>(
        &self,
        node: &NodeSnapshot<D>,
    ) -> Result<Vec<NodeSnapshot<D>>> {
        use crate::master::preprocessing::Bounds;
        let bounds = [
            Bounds {
                lower: f64::NEG_INFINITY,
                upper: self.value.floor(),
            },
            Bounds {
                lower: self.value.ceil(),
                upper: f64::INFINITY,
            },
        ];
        let mut children: Vec<_> = match &self.restriction {
            Restriction::Component(class) | Restriction::GeneratedComponent { class, .. } => {
                class.branching_children(node, self.value)
            }
            Restriction::Mapped(variable) => bounds
                .into_iter()
                .map(|b| variable.apply(node, b))
                .collect(),
            Restriction::Aggregate {
                variable,
                fixed_activity,
            } => {
                let (lower, upper) =
                    crate::master::model::aggregate_projection::split_bounds(self.value)
                        .ok_or_else(|| invalid("aggregate split activity"))?;
                [
                    Bounds {
                        lower: f64::NEG_INFINITY,
                        upper: lower,
                    },
                    Bounds {
                        lower: upper,
                        upper: f64::INFINITY,
                    },
                ]
                .into_iter()
                .map(|b| variable.apply_residual(node, b, *fixed_activity))
                .collect()
            }
            Restriction::Resource(candidate) => [false, true]
                .into_iter()
                .map(|up| candidate.apply(node, up))
                .collect(),
            Restriction::Assignment {
                shared_row,
                network,
            } => [false, true]
                .into_iter()
                .map(|up| node.branch_assignment(*shared_row, *network, up))
                .collect(),
            Restriction::Master { id } => bounds
                .into_iter()
                .map(|b| node.with_master_variable_bounds(*id, b))
                .collect(),
            Restriction::Multiplicity { network } | Restriction::PathCount { network } => bounds
                .into_iter()
                .map(|mut b| {
                    b.lower = b.lower.max(0.);
                    node.with_multiplicity(*network, b)
                })
                .collect(),
            Restriction::Activity { network, arcs } => {
                let oracle = node
                    .state
                    .oracles
                    .iter()
                    .find(|o| o.network.id == *network)
                    .ok_or_else(|| invalid("unknown proposal activity network"))?;
                let mut coefficients = vec![0.; oracle.network.graph.arcs.len()];
                for &(id, coefficient) in arcs {
                    let &position = oracle
                        .index
                        .get(&id)
                        .ok_or_else(|| invalid("unknown proposal activity arc"))?;
                    coefficients[position] = coefficient;
                }
                let coefficients = [RowCoefficients {
                    network: *network,
                    arcs: coefficients,
                    per_route: 0.,
                }];
                bounds
                    .into_iter()
                    .map(|mut b| {
                        b.lower = b.lower.max(0.);
                        node.with_activity_bounds(b, &coefficients)
                    })
                    .collect()
            }
            Restriction::RyanFoster { members } => [false, true]
                .into_iter()
                .map(|together| node.with_ryan_foster(members, together))
                .collect(),
            Restriction::ArcSetRyanFoster { members } => [false, true]
                .into_iter()
                .map(|together| node.with_arc_set_branch(members, together))
                .collect(),
        }?;
        component::inherit_branch_rows(node, &mut children);
        Ok(children)
    }
    /// Generators whose children may be rejected (resource schedules, or the
    /// pricing limit of 512 Ryan–Foster resource bits); try the next one.
    pub(super) fn unsupported_resource(&self) -> bool {
        matches!(
            self.restriction,
            Restriction::Resource(_)
                | Restriction::RyanFoster { .. }
                | Restriction::ArcSetRyanFoster { .. }
        )
    }
}

/// Native `GenVar` admission: the distance to the nearest integer must
/// exceed the 1e-8 integrality parameter by the native comparison band
/// (`1e-6 + 1e-10 * max(|x|, |y|)`), and also the tree tolerance.
fn mapped_fractional(value: f64, tolerance: f64) -> bool {
    const INTEGRALITY: f64 = 1e-8;
    let fraction = (value - value.round()).abs();
    fraction > tolerance && fraction - (1e-6 + 1e-10 * fraction.max(INTEGRALITY)) > INTEGRALITY
}

/// A generator family's own child order, independent of the tree policy.
/// Packing-set Ryan–Foster generators are created with native direction `U`.
pub(super) fn family_direction(
    proposal: &Proposal,
    _options: &ModelTreeOptions,
) -> Option<NetworkBranchDirection> {
    matches!(
        proposal.restriction,
        Restriction::Aggregate { .. }
            | Restriction::RyanFoster { .. }
            | Restriction::ArcSetRyanFoster { .. }
            | Restriction::PathCount { .. }
    )
    .then_some(NetworkBranchDirection::UpperFirst)
}

pub(in crate::master::model) fn mapped_proposals<const D: usize>(
    output: &Output<D>,
    options: &ModelTreeOptions,
) -> Result<Vec<Proposal>> {
    let variables = &options.branching_registry().mapped_variables;
    let mut proposals = vec![];
    let ordinary_values = if options.branching_registry().aggregate_projection.is_empty() {
        crate::master::model::model_mapping::values(variables, output)
    } else {
        crate::master::model::model_mapping::values_except(variables, output, |variable| {
            options
                .branching_registry()
                .aggregate_projection
                .contains_key(&variable.name)
        })
    };
    for (variable, ordinary_value) in variables.iter().zip(ordinary_values) {
        let projection = options
            .branching_registry()
            .aggregate_projection
            .get(&variable.name);
        let (value, restriction) = if let Some(projection) = projection {
            if options.branching_registry().strong_branching.is_none() {
                continue;
            }
            let (Some(value), Some(fixed_activity)) = (
                projection.full_value(output),
                variable.fixed_activity(output),
            ) else {
                continue;
            };
            (
                value,
                Restriction::Aggregate {
                    variable: variable.clone(),
                    fixed_activity,
                },
            )
        } else {
            let Some(value) = ordinary_value else {
                continue;
            };
            (value, Restriction::Mapped(variable.clone()))
        };
        let fresh = match projection {
            Some(projection) => projection
                .value(
                    output,
                    options.branching_registry().strong_branching.is_some(),
                )
                .is_some_and(|projected| {
                    crate::master::model::model_mapping::aggregate_fractional(
                        projected,
                        options
                            .branching_registry()
                            .aggregate_admission
                            .get(&variable.name)
                            .copied()
                            .unwrap_or(1e-8),
                    )
                }),
            None => match options
                .branching_registry()
                .aggregate_admission
                .get(&variable.name)
            {
                Some(&threshold) => {
                    crate::master::model::model_mapping::aggregate_fractional(value, threshold)
                }
                None => mapped_fractional(value, options.tolerance),
            },
        };
        let fraction = if projection.is_some() {
            crate::master::model::aggregate_projection::fractional_distances(value)
                .map_or(f64::NAN, |distances| distances.0)
        } else {
            value - value.floor()
        };
        let refreshable = projection.is_some()
            && options.branching_registry().strong_branching.is_some()
            && options.branching_registry().use_branching_history
            && output.snapshot.state.node_depth > 0
            && fraction.abs() > 1e-6;
        if !value.is_finite() || value.abs() >= 9_007_199_254_740_992. || !(fresh || refreshable) {
            continue;
        }
        proposals.push(Proposal {
            name: variable.name.clone(),
            history_key: format!("mapped:{}", variable.name),
            priority: variable.priority,
            value,
            restriction,
            history_eligible: true,
            fresh,
            origin: None,
            component_admission: None,
        });
    }
    Ok(proposals)
}

pub(super) fn proposal_direction(
    proposal: &Proposal,
    options: &ModelTreeOptions,
) -> Option<NetworkBranchDirection> {
    options
        .branching_registry()
        .branch_directions
        .get(&proposal.name)
        .copied()
        .or_else(|| family_direction(proposal, options))
}
