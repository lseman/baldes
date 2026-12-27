//! Compile original variable associations into the physical pricing model.
type RecordedMatch = Arc<dyn Fn(&[usize], f64) -> Result<bool> + Send + Sync>;

mod reporting;

use crate::master::model::*;
use crate::master::preprocessing::Bounds;
use std::collections::BTreeSet;

/// One original variable, scoped by its pricing network and model ID.
/// Graph resources define its per-pattern feasibility. This registration does
/// not silently add bounds, resource dimensions, or global master restrictions.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OriginalPricingVariable {
    pub network: i32,
    pub id: i32,
    pub cost: f64,
    #[serde(default)]
    pub entries: Vec<(usize, f64)>,
    /// Physical arc IDs and association coefficients. The last setter for an
    /// arc replaces its previous coefficient; different variables add.
    #[serde(default)]
    pub arcs: Vec<(i32, f64)>,
    /// Intrinsic custom/cumulative activity or a selected absolute paired value
    /// instead of fixed arc associations. Paired bindings retain the owner
    /// coefficient separately from the unit-charge paired pricing program.
    /// Its objective coefficient replaces the descriptor's implicit unit cost;
    /// the JSON network cannot also assign a graph cost to this resource.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accumulated_resource: Option<usize>,
    /// Register the original activity for integer branching. This requires a
    /// proof of integer contribution on every complete graph walk, except for
    /// paired associations: their integer flag is retained as registration
    /// metadata and does not enforce projected activity integrality.
    #[serde(default)]
    pub integer: bool,
    #[serde(default)]
    pub priority: f64,
}

/// One term of a branching expression: an original pricing variable of a
/// network, or a static master variable when `network` is absent.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchingTerm {
    #[serde(default)]
    pub network: Option<i32>,
    pub id: i32,
    pub coefficient: f64,
}

/// A registered linear branching expression over original variables
/// (native `registerBranchingExpression`/`addBranchingExpression`). It is
/// branched on as one integer mapped variable, so its value must be integer
/// on every integer solution; registration rejects expressions without that
/// proof.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchingExpression {
    pub name: String,
    #[serde(default)]
    pub priority: f64,
    pub terms: Vec<BranchingTerm>,
}

/// Branch on an original variable ID summed over every network copy that
/// registers it, or over `networks` when given (native
/// `addAggrSubProbVarBranching`). Named `AGG_<id>`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AggregateVariableBranching {
    pub id: i32,
    #[serde(default)]
    pub priority: f64,
    #[serde(default)]
    pub networks: Vec<i32>,
}

/// Captured intrinsic program and its original physical arc identities.
#[derive(Clone)]
struct ActivitySource {
    kernel: Arc<crate::graph::coupled::CoupledKernel>,
    recorded_match: RecordedMatch,
}
impl std::fmt::Debug for ActivitySource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActivitySource")
            .field("kernel", &self.kernel)
            .finish_non_exhaustive()
    }
}

/// Retained original identities and expressions, independent of column tags.
#[derive(Clone, Debug)]
pub struct PricingVariableRegistry {
    variables: Vec<OriginalPricingVariable>,
    registration_order: HashMap<(i32, i32), usize>,
    branches: Vec<MappedBranchVariable>,
    arc_positions: HashMap<i32, HashMap<i32, usize>>,
    costs: Arc<Vec<OriginalVariableCosts>>,
    activity_sources: HashMap<i32, ActivitySource>,
}

/// A generated/restored column expression for original-variable reporting.
/// Selected values are required for paired bindings; deterministic activities
/// can be reconstructed from arcs alone. This is not a pricing certificate.
#[derive(Clone, Copy, Debug)]
pub struct OriginalColumn<'a> {
    pub network: i32,
    pub arcs: &'a [i32],
    pub coupled_values: Option<&'a [(usize, f64)]>,
    pub quantity: f64,
}

/// Expand variable costs and shared-row coefficients once, before solving.
/// Base arc costs/entries remain additive. Expansion uses finite binary64
/// products and sums; the returned physical coefficients define the compiled
/// model. Original variable bounds must be encoded by the caller's graph.
/// Definition order is retained as original-variable registration order for
/// aggregate candidate projection; reported variables remain canonically sorted.
/// The input is owned, so failed compilation never edits a retained snapshot.
pub fn compile_pricing_variables<const D: usize>(
    mut problem: Problem<D>,
    definitions: &[OriginalPricingVariable],
) -> Result<(Problem<D>, PricingVariableRegistry)> {
    problem.validate()?;
    let registered: HashSet<_> = definitions.iter().map(|v| v.network).collect();
    let mut costs: Vec<_> = problem
        .networks
        .iter()
        .filter(|n| registered.contains(&n.id))
        .map(|n| OriginalVariableCosts {
            network: n.id,
            variables: vec![],
            arcs: n
                .graph
                .arcs
                .iter()
                .zip(&n.arc_entries)
                .map(|(arc, entries)| {
                    (
                        arc.id,
                        original_costs::ArcCost {
                            base: arc.cost,
                            entries: entries.clone(),
                            compiled: arc.cost,
                            compiled_entries: entries.clone(),
                        },
                    )
                })
                .collect(),
        })
        .collect();
    let positions: HashMap<_, _> = problem
        .networks
        .iter()
        .enumerate()
        .map(|(p, n)| (n.id, p))
        .collect();
    let mut variables = definitions.to_vec();
    let registration_order = definitions
        .iter()
        .enumerate()
        .map(|(index, variable)| ((variable.network, variable.id), index))
        .collect();
    variables.sort_by_key(|v| (v.network, v.id));
    let mut seen = HashSet::new();
    let mut branches = vec![];
    let mut arc_positions = HashMap::new();
    let mut activity_bindings = HashSet::new();
    let mut resource_costs = HashMap::<i32, BTreeMap<usize, f64>>::new();
    for variable in &mut variables {
        let &position = positions
            .get(&variable.network)
            .ok_or_else(|| invalid("unknown original-variable network"))?;
        if variable.id < 0
            || !seen.insert((variable.network, variable.id))
            || !variable.cost.is_finite()
            || !variable.priority.is_finite()
            || variable
                .entries
                .iter()
                .any(|&(row, a)| row >= problem.rows.len() || !a.is_finite())
        {
            return Err(invalid("invalid or duplicate original pricing variable"));
        }
        let network = &mut problem.networks[position];
        let arcs = arc_positions.entry(variable.network).or_insert_with(|| {
            network
                .graph
                .arcs
                .iter()
                .enumerate()
                .map(|(position, arc)| (arc.id, position))
                .collect::<HashMap<_, _>>()
        });
        if let Some(resource) = variable.accumulated_resource {
            if !variable.arcs.is_empty() || !activity_bindings.insert((variable.network, resource))
            {
                return Err(invalid(
                    "an accumulated resource needs one original variable and no arc associations",
                ));
            }
            if matches!(
                network
                    .graph
                    .coupled_kernel()
                    .and_then(|kernel| kernel.definitions().get(resource)),
                Some(crate::graph::coupled::CoupledResource::PairedFront {
                    mode: crate::graph::coupled::PairedResourceMode::Feasibility,
                })
            ) {
                return Err(invalid("a feasibility-only paired resource cannot have an associated original variable"));
            }
            let paired = matches!(
                network
                    .graph
                    .coupled_kernel()
                    .and_then(|kernel| kernel.definitions().get(resource)),
                Some(crate::graph::coupled::CoupledResource::PairedFront {
                    mode: crate::graph::coupled::PairedResourceMode::CostBounded
                        | crate::graph::coupled::PairedResourceMode::CostUnbounded,
                })
            );
            if !paired {
                activity_rows::validate(
                    &network.graph,
                    &AccumulatedActivityCoefficients {
                        network: variable.network,
                        resource,
                        coefficient: 1.,
                    },
                )?;
            }
            // Paired owner registration accepts I even for fractional selected
            // values. Preserve that flag without inventing a mapped integer
            // activity or a proof that every selected value is integral.
            if variable.integer && !paired {
                let branch = MappedBranchVariable {
                    name: format!("X_{}_{}", variable.network, variable.id),
                    priority: 1.,
                    networks: vec![MappedNetworkVariable {
                        network: variable.network,
                        arcs: vec![],
                        activities: vec![(resource, 1.)],
                        per_route: 0.,
                    }],
                    masters: vec![],
                };
                branch.validate(std::iter::once((network.id, &network.graph)), &[])?;
                branches.push(branch);
            }
            for &(row, coefficient) in &variable.entries {
                network.activity_entries.push(AccumulatedActivityEntry {
                    row,
                    resource,
                    coefficient,
                });
            }
            resource_costs
                .entry(variable.network)
                .or_default()
                .insert(resource, variable.cost);
            continue;
        }
        let setters: BTreeMap<_, _> = variable.arcs.iter().copied().collect();
        for (&id, &coefficient) in &setters {
            if !arcs.contains_key(&id) || !coefficient.is_finite() {
                return Err(invalid("invalid original-variable arc association"));
            }
        }
        variable.arcs = setters.into_iter().filter(|(_, a)| *a != 0.).collect();
        if variable.integer && !variable.arcs.is_empty() {
            let branch = MappedBranchVariable {
                name: format!("X_{}_{}", variable.network, variable.id),
                priority: 1.,
                networks: vec![MappedNetworkVariable {
                    network: variable.network,
                    activities: vec![],
                    arcs: variable.arcs.clone(),
                    per_route: 0.,
                }],
                masters: vec![],
            };
            branch.validate(std::iter::once((network.id, &network.graph)), &[])?;
            branches.push(branch);
        }
        for &(id, coefficient) in &variable.arcs {
            let position = arcs[&id];
            let cost = network.graph.arcs[position].cost + coefficient * variable.cost;
            if !cost.is_finite() {
                return Err(invalid("original-variable arc cost overflow"));
            }
            network.graph.edit().arcs[position].cost = cost;
            for &(row, value) in &variable.entries {
                let value = coefficient * value;
                if !value.is_finite() {
                    return Err(invalid("original-variable row coefficient overflow"));
                }
                network.arc_entries[position].push((row, value));
            }
        }
    }
    for (network, assignments) in resource_costs {
        let graph = &mut problem.networks[positions[&network]].graph;
        let kernel = graph.coupled_kernel().unwrap();
        let mut coefficients: BTreeMap<_, _> = (0..kernel.definitions().len())
            .filter_map(|resource| {
                let coefficient = kernel.objective_coefficient(resource).unwrap();
                (coefficient != 1.).then_some((resource, coefficient))
            })
            .collect();
        coefficients.extend(assignments);
        graph.set_coupled_objective_coefficients(&coefficients.into_iter().collect::<Vec<_>>())?;
    }
    problem.validate()?;
    for cost in &mut costs {
        let network = &problem.networks[positions[&cost.network]];
        cost.variables = variables
            .iter()
            .filter(|v| v.network == network.id)
            .cloned()
            .collect();
        for (arc, entries) in network.graph.arcs.iter().zip(&network.arc_entries) {
            let saved = cost.arcs.get_mut(&arc.id).unwrap();
            saved.compiled = arc.cost;
            saved.compiled_entries = entries.clone();
        }
    }
    costs.retain(|c| !c.variables.is_empty());
    let activity_sources = problem
        .networks
        .iter()
        .filter(|network| {
            variables.iter().any(|variable| {
                variable.network == network.id && variable.accumulated_resource.is_some()
            })
        })
        .map(|network| {
            (
                network.id,
                ActivitySource {
                    kernel: Arc::new(network.graph.coupled_kernel().unwrap().clone()),
                    recorded_match: {
                        let graph = network.graph.clone();
                        Arc::new(move |arcs, value| {
                            Ok(graph
                                .recorded_paired_path_matching(arcs, Some(value))?
                                .is_some())
                        })
                    },
                },
            )
        })
        .collect();
    Ok((
        problem,
        PricingVariableRegistry {
            variables,
            registration_order,
            branches,
            arc_positions,
            costs: Arc::new(costs),
            activity_sources,
        },
    ))
}

impl PricingVariableRegistry {
    /// Retain original-space cost rounding for fresh or resumed pricing.
    /// Replaces this option's decomposition with the compiler's canonical one.
    pub fn configure_pricing(&self, options: &mut Options) {
        options.original_variable_costs.clone_from(&self.costs);
    }
    pub fn variables(&self) -> &[OriginalPricingVariable] {
        &self.variables
    }

    fn variable(&self, network: i32, id: i32) -> Option<&OriginalPricingVariable> {
        let position = self
            .variables
            .binary_search_by_key(&(network, id), |v| (v.network, v.id))
            .ok()?;
        Some(&self.variables[position])
    }

    /// Resolve original identities into verified grouped-box requests. Bounds
    /// remain envelopes; preparation checks them against the recipient graph.
    pub fn configure_boxes(
        &self,
        options: &mut Options,
        bounds: &[OriginalVariableBound],
    ) -> Result<()> {
        let mut seen: HashSet<_> = options
            .grouped_variable_boxes
            .iter()
            .map(|b| (b.variable.network, b.variable.id))
            .collect();
        let mut additions = vec![];
        for bound in bounds {
            if !seen.insert((bound.network, bound.id)) {
                return Err(invalid("duplicate original-variable box"));
            }
            let variable = self
                .variable(bound.network, bound.id)
                .ok_or_else(|| invalid("unknown original-variable box identity"))?;
            additions.push(GroupedVariableBound {
                variable: variable.clone(),
                lower: bound.lower,
                upper: bound.upper,
            });
        }
        options.grouped_variable_boxes.extend(additions);
        self.configure_pricing(options);
        Ok(())
    }

    pub fn branch_variables(&self) -> &[MappedBranchVariable] {
        &self.branches
    }

    /// Compile a branching expression into one mapped integer variable.
    /// Arc associations and accumulated activities of the same network are
    /// summed; paired associations have no integer activity and are rejected.
    pub fn expression(&self, expression: &BranchingExpression) -> Result<MappedBranchVariable> {
        if expression.name.trim().is_empty()
            || !expression.priority.is_finite()
            || expression.terms.is_empty()
        {
            return Err(invalid(
                "branching expression requires a name, finite priority and terms",
            ));
        }
        let mut arcs = BTreeMap::<i32, BTreeMap<i32, f64>>::new();
        let mut activities = BTreeMap::<i32, BTreeMap<usize, f64>>::new();
        let mut masters = BTreeMap::<i32, f64>::new();
        for term in &expression.terms {
            if !term.coefficient.is_finite() {
                return Err(invalid("branching expression coefficient"));
            }
            let Some(network) = term.network else {
                *masters.entry(term.id).or_default() += term.coefficient;
                continue;
            };
            let variable = self
                .variable(network, term.id)
                .ok_or_else(|| invalid("unknown branching expression variable"))?;
            if let Some(resource) = variable.accumulated_resource {
                let paired = self.activity_sources.get(&network).is_some_and(|source| {
                    matches!(
                        source.kernel.definitions().get(resource),
                        Some(crate::graph::coupled::CoupledResource::PairedFront { .. })
                    )
                });
                if paired {
                    return Err(invalid(
                        "a paired original variable has no integer branching activity",
                    ));
                }
                *activities
                    .entry(network)
                    .or_default()
                    .entry(resource)
                    .or_default() += term.coefficient;
            } else {
                let entry = arcs.entry(network).or_default();
                for &(arc, value) in &variable.arcs {
                    *entry.entry(arc).or_default() += term.coefficient * value;
                }
            }
        }
        let ids: BTreeSet<i32> = arcs.keys().chain(activities.keys()).copied().collect();
        let networks = ids
            .into_iter()
            .map(|network| MappedNetworkVariable {
                network,
                arcs: arcs
                    .remove(&network)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|(_, a)| *a != 0.)
                    .collect(),
                activities: activities
                    .remove(&network)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|(_, a)| *a != 0.)
                    .collect(),
                per_route: 0.,
            })
            .collect();
        Ok(MappedBranchVariable {
            name: expression.name.clone(),
            priority: expression.priority,
            networks,
            masters: masters.into_iter().filter(|(_, a)| *a != 0.).collect(),
        })
    }

    /// Compile the child expression of an aggregated subproblem-variable branch.
    /// `BranchingRegistry::register_with_pricing` also installs its candidate projection.
    pub fn aggregate(
        &self,
        aggregate: &AggregateVariableBranching,
    ) -> Result<MappedBranchVariable> {
        let terms: Vec<_> = self
            .variables
            .iter()
            .filter(|v| {
                v.id == aggregate.id
                    && (aggregate.networks.is_empty() || aggregate.networks.contains(&v.network))
            })
            .map(|v| BranchingTerm {
                network: Some(v.network),
                id: v.id,
                coefficient: 1.,
            })
            .collect();
        if terms.is_empty()
            || aggregate
                .networks
                .iter()
                .any(|n| !terms.iter().any(|t| t.network == Some(*n)))
        {
            return Err(invalid("aggregated branching variable is not registered"));
        }
        self.expression(&BranchingExpression {
            name: format!("AGG_{}", aggregate.id),
            priority: aggregate.priority,
            terms,
        })
    }

    /// Compile original-variable entries into the branching registry.
    pub(in crate::master::model) fn compile_branching(
        &self,
        registry: &mut BranchingRegistry,
        expressions: &[BranchingExpression],
        aggregates: &[AggregateVariableBranching],
    ) -> Result<()> {
        let mut compiled = expressions
            .iter()
            .map(|e| self.expression(e))
            .collect::<Result<Vec<_>>>()?;
        for aggregate in aggregates {
            compiled.push(self.aggregate(aggregate)?);
        }
        let mut names: HashSet<_> = registry
            .mapped_variables
            .iter()
            .map(|v| v.name.clone())
            .collect();
        if compiled.iter().any(|v| !names.insert(v.name.clone())) {
            return Err(invalid("branching expression name conflict"));
        }
        let mut admission = registry.aggregate_admission.clone();
        let mut projections = registry.aggregate_projection.clone();
        let mut defaulted_admission = Vec::new();
        for aggregate in aggregates {
            let name = format!("AGG_{}", aggregate.id);
            let mut members: Vec<_> = self
                .variables
                .iter()
                .filter(|variable| {
                    variable.id == aggregate.id
                        && (aggregate.networks.is_empty()
                            || aggregate.networks.contains(&variable.network))
                })
                .cloned()
                .collect();
            members
                .sort_by_key(|variable| self.registration_order[&(variable.network, variable.id)]);
            projections.insert(name.clone(), AggregateProjection::new(members));
            if !admission.contains_key(&name) {
                admission.insert(name.clone(), 1e-8);
                defaulted_admission.push(name);
            }
        }
        // Other admission registrations may refer to expressions that occur
        // later in the same batch. Validate their values here and resolve all
        // names once the complete registry is prepared for the tree.
        if admission
            .values()
            .any(|&threshold| !model_mapping::valid_aggregate_threshold(threshold))
        {
            return Err(invalid(
                "aggregate admission requires finite thresholds in (0, 0.5]",
            ));
        }
        // Publish all registrations together only after the expressions and
        // their admission controls have been validated. Existing aggregate
        // projections are intentionally replaced by the compiled projection.
        let mut updated = registry.clone();
        let mut registrations: Vec<_> = compiled
            .into_iter()
            .map(BranchingRegistration::Mapped)
            .collect();
        for (name, threshold) in admission {
            if !updated.aggregate_admission.contains_key(&name) {
                registrations.push(BranchingRegistration::AggregateAdmission { name, threshold });
            }
        }
        for (name, projection) in projections {
            updated.aggregate_projection.remove(&name);
            registrations.push(BranchingRegistration::AggregateProjection { name, projection });
        }
        updated.register_batch(registrations)?;
        updated
            .defaulted_aggregate_admission
            .extend(defaulted_admission);
        *registry = updated;
        Ok(())
    }

    /// Add registered integer activities to a tree without replacing explicit
    /// registrations. Name conflicts fail before publishing any edits.
    pub fn configure_tree(&self, options: &mut ModelTreeOptions) -> Result<()> {
        let names: HashSet<_> = options
            .branching_registry
            .mapped_variables
            .iter()
            .map(|v| &v.name)
            .collect();
        if self.branches.iter().any(|v| names.contains(&v.name)) {
            return Err(invalid(
                "original-variable branch registration name conflict",
            ));
        }
        let priorities: HashMap<_, _> = self
            .variables
            .iter()
            .map(|v| (format!("X_{}_{}", v.network, v.id), v.priority))
            .collect();
        let mut registrations = Vec::new();
        for branch in &self.branches {
            let priority = priorities[&branch.name];
            registrations.push(BranchingRegistration::Mapped(branch.clone()));
            if !options
                .branching_registry
                .branch_selection
                .contains_key(&branch.name)
            {
                registrations.push(BranchingRegistration::Selection {
                    name: branch.name.clone(),
                    selection: BranchSelection {
                        family: "original-variables".into(),
                        rule: BranchSelectionRule::MostFractional,
                        variable_priority: priority,
                        default_factor: priority,
                    },
                });
            }
        }
        options.branching_registry.register_batch(registrations)?;
        self.configure_pricing(&mut options.node);
        Ok(())
    }
}

impl BranchingRegistry {
    /// Register a sequence against original pricing identities atomically.
    pub fn register_batch_with_pricing(
        &mut self,
        pricing: &PricingVariableRegistry,
        registrations: impl IntoIterator<Item = BranchingRegistration>,
    ) -> Result<()> {
        let mut updated = self.clone();
        for registration in registrations {
            updated.register_with_pricing(pricing, registration)?;
        }
        *self = updated;
        Ok(())
    }

    /// Register any branching entry, compiling original-variable expressions
    /// against the supplied pricing-variable identities when necessary.
    pub fn register_with_pricing(
        &mut self,
        pricing: &PricingVariableRegistry,
        registration: BranchingRegistration,
    ) -> Result<()> {
        match registration {
            BranchingRegistration::Expression(expression) => {
                pricing.compile_branching(self, &[expression], &[])
            }
            BranchingRegistration::AggregateVariable(aggregate) => {
                pricing.compile_branching(self, &[], &[aggregate])
            }
            other => self.register(other),
        }
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/master/model/original_variable_tests.rs"]
mod tests;
