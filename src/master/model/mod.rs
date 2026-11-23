//! Shared master with independently priced networks and immutable node snapshots.
//!
//! Arc entries refer to shared rows. Each network also receives its own
//! multiplicity rows. Additive rows and assignment branches survive node forks.
//! Complete all-network enumeration can feed an optional HiGHS integer copy.
mod background_ils;
mod controller;
pub use background_ils::BackgroundIlsOptions;
use controller::ColumnGenerationController;
mod feasibility;
mod fixing;
mod pricing;
pub use crate::master::pricing::NetworkPricingSchedule;
use crate::master::pricing::Scheduler;
#[cfg(test)]
#[path = "../../../tests/unit/master/model/scheduling_tests.rs"]
mod scheduling_tests;
mod solve;
use crate::master::{cg, clp::ClpMaster, formulation::Row, RowSense};
use crate::{graph::Window, incomplete, invalid, pricing::Solver, Graph, Result, Route};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet},
    rc::Rc,
    sync::Arc,
    time::Instant,
};

mod bounds;
mod column_pool;
mod component;
mod enumeration;
pub mod format;
mod gap_enumeration;
pub mod imported;
mod warm_start;
use warm_start::{RetainedWarmStart, WarmMetadata};
mod lifecycle;
mod nonlinear;
mod presence_rows;
mod retirement;
pub use component::{
    ComponentBound, ComponentClassBranching, ComponentClassGenerator, ComponentCoordinate,
    ComponentGeneratorCoordinate, ComponentPriorityRule, ComponentSense, ComponentSequence,
    ComponentVariableKind,
};
mod resource_groups;
mod ryan_foster;
pub use ryan_foster::{RyanFosterBranching, RyanFosterMember};
mod synchronization;
pub use synchronization::{SynchronizedService, SynchronizedServiceMember};
mod activity_rows;
mod resource_rows;
pub use activity_rows::{AccumulatedActivityCoefficients, AccumulatedActivityEntry};
pub use presence_rows::PresenceCoefficients;
pub use resource_groups::{ResourceGroupCandidate, ResourceGroupMember};
pub use resource_rows::ResourceKnapsackCoefficients;
#[path = "../preprocessing/flow/model/mod.rs"]
mod flow_adapter;
#[path = "../preprocessing/model.rs"]
mod preprocessing_adapter;
mod route_bounds;
pub mod separation;
mod set_partitioning;
pub use preprocessing_adapter::{NetworkActivityBounds, PreprocessingOptions, PreprocessingReport};
pub use separation::{RankOneIncidenceConfig, SeparationOptions};
mod aggregate_projection;
mod master_variables;
mod model_mapping;
mod original_costs;
mod original_variables;
pub use aggregate_projection::AggregateProjection;
pub use original_costs::OriginalVariableCosts;
pub use original_variables::{
    compile_pricing_variables, AggregateVariableBranching, BranchingExpression, BranchingTerm,
    OriginalColumn, OriginalPricingVariable, PricingVariableRegistry,
};
mod grouped_boxes;
mod variable_boxes;
pub use grouped_boxes::{GroupedVariableBound, OriginalVariableBound};
pub use variable_boxes::{ArcVariableBound, VariableBox};
mod clusters;
mod packing;
pub(super) mod path_counts;
pub use clusters::NetworkClusterBranching;
pub use packing::{NetworkPackingAssignment, PackingBranching};
pub use path_counts::PathsPerNetworkBranching;
#[path = "../tree/strong/model.rs"]
mod model_strong;
mod variables;
pub use enumeration::{
    CutoffCostBound, CutoffEnumeration, EnumeratedMipOutput, EnumerationOptions, EnumerationReport,
};
pub use master_variables::MasterVariable;
pub use model_mapping::{
    BranchSelection, BranchSelectionRule, MappedBranchVariable, MappedNetworkVariable,
};
pub use model_strong::{MappedBranchEvaluation, MappedEvaluationKind};
pub use nonlinear::{RankOneCoefficients, RegisteredCutCoefficients};
#[path = "../tree/adapters/model/mod.rs"]
pub(crate) mod tree_adapter;
pub use lifecycle::{Assignment, FixedRoute, NodeSnapshot, RowCoefficients};
use tree_adapter::{
    IntegerBoundRounding, ModelTreeOptions, ModelTreeOutput, NetworkBranchDirection,
    NetworkBranchPriorities, NetworkBranchingPolicy, TreeSearchPolicy,
};

#[derive(Clone, Debug)]
pub struct Network<const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    pub id: i32,
    pub graph: Graph<D>,
    pub multiplicity: Window,
    /// Shared-row coefficients, aligned with `graph.arcs`.
    pub arc_entries: Vec<Vec<(usize, f64)>>,
    /// Shared-row coefficients charged once per route.
    pub route_entries: Vec<(usize, f64)>,
    /// Intrinsic custom/cumulative contributions to shared rows. These are
    /// model data, retained without an optional pricing registry sidecar.
    pub activity_entries: Vec<AccumulatedActivityEntry>,
}

#[derive(Clone, Debug)]
pub struct Problem<const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    pub rows: Vec<Row>,
    pub networks: Vec<Network<D>>,
}

impl<const D: usize> Problem<D> {
    /// Validate every network and shared coefficient, even before a zero-budget run.
    pub fn validate(&self) -> Result<()> {
        let mut ids = HashSet::new();
        for network in &self.networks {
            network.graph.validate()?;
            for entry in &network.activity_entries {
                if entry.row >= self.rows.len() {
                    return Err(invalid("unknown activity shared row"));
                }
                activity_rows::validate(
                    &network.graph,
                    &AccumulatedActivityCoefficients {
                        network: network.id,
                        resource: entry.resource,
                        coefficient: entry.coefficient,
                    },
                )?;
            }
            if network.id < 0
                || !ids.insert(network.id)
                || network.arc_entries.len() != network.graph.arcs.len()
                || !network.multiplicity.lower.is_finite()
                || network.multiplicity.upper.is_nan()
                || network.multiplicity.upper == f64::NEG_INFINITY
                || network.multiplicity.lower < 0.
                || network.multiplicity.upper < network.multiplicity.lower
                || network
                    .arc_entries
                    .iter()
                    .flatten()
                    .chain(&network.route_entries)
                    .any(|&(row, value)| row >= self.rows.len() || !value.is_finite())
            {
                return Err(invalid("network identity, multiplicity or coefficients"));
            }
        }
        if self.rows.iter().any(|row| !row.rhs.is_finite()) {
            return Err(invalid("network master row RHS"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Optional shared AILS-II search on an independent worker. Candidates are
    /// revalidated and repriced before entering a later pricing batch.
    pub background_ils: Option<BackgroundIlsOptions>,
    /// Retain original integer primals and close their valid bound gap before
    /// pricing. Trees enable this automatically; root LP solves default off.
    pub integer_primal_termination: bool,
    /// Scan retained inactive columns for improving reduced costs before pricing.
    /// Disabled by default; retention itself is independent of this scan.
    pub search_inactive_columns: bool,
    pub variable_boxes: Vec<VariableBox>,
    pub grouped_variable_boxes: Vec<GroupedVariableBound>,
    pub original_variable_costs: Arc<Vec<OriginalVariableCosts>>,
    pub network_pricing_schedule: NetworkPricingSchedule,
    /// Budget for unpromising networks in native queue scheduling modes.
    pub network_unpromising_limit: usize,
    /// Native promising-status visit budget (default one million).
    pub network_promising_limit: usize,
    /// Optional integer-time, simultaneous service by distinct route copies.
    pub synchronized_services: Vec<SynchronizedService>,
    /// Column-generation controls. Model defaults use an effective ordinary/branch
    /// artificial setup cost of 1,200,000; explicit costs are used directly.
    pub cg: cg::Options,
    pub pricing_options: Vec<(String, f64)>,
    pub enumeration: Option<EnumerationOptions>,
    /// Enumerate routes within the incumbent gap after exact pricing.
    pub gap_enumeration: bool,
    /// Permit incumbent-dependent reduced-cost fixing and gap enumeration.
    /// Strong screens disable this independently of retained feasible witnesses.
    pub reduced_cost_fixing: bool,
    /// Known feasible objective of the original integer model, possibly outside
    /// this node's branch. Used only for objective-dependent pricing restrictions,
    /// never as a node-local witness or a published primal solution.
    pub fixing_upper_bound: Option<f64>,
    /// Feasible objective of the original integer model, possibly outside this
    /// node. Used only to close a valid bound gap, independently of pricing
    /// restrictions. It never supplies a node-local witness or primal solution.
    pub objective_cutoff: Option<f64>,
    /// Integer solve immediately after a retained gap pool is installed.
    pub gap_mip: Option<crate::master::solvers::mip::MipOptions>,
    pub preprocessing: PreprocessingOptions,
    /// LP backend of the restricted master. IPM disables dual stabilization.
    pub master_solver: crate::master::clp::MasterSolver,
    /// HiGHS/Gurobi worker budget. Zero uses all CPUs available to the process.
    pub master_threads: usize,
    /// Clp-only scaling and reoptimization storage policy.
    pub clp_options: crate::master::clp::ClpOptions,
    /// Initial bucket widths in resource order for every network (each must
    /// have exactly this many resources). An implicit paired base also accepts
    /// a single width for its own bucket axis. Empty or zero entries keep
    /// automatic standard-resource sizing; paired splitting requires a positive
    /// configured base width.
    pub bucket_steps: Vec<f64>,
    /// Cut families separated between column-generation rounds.
    pub separation: SeparationOptions,
    /// Initial columns of a fresh solve (for example heuristic routes).
    /// Their costs are replayed from the network graph.
    pub seed_routes: Vec<NetworkRoute>,
}
impl Default for Options {
    fn default() -> Self {
        let mut cg = cg::Options::default();
        cg.artificial_cost = 1_200_000.;
        Self {
            background_ils: None,
            integer_primal_termination: false,
            search_inactive_columns: false,
            variable_boxes: vec![],
            grouped_variable_boxes: vec![],
            original_variable_costs: Arc::new(vec![]),
            network_pricing_schedule: NetworkPricingSchedule::default(),
            network_unpromising_limit: 1,
            network_promising_limit: 1_000_000,
            synchronized_services: vec![],
            cg,
            pricing_options: vec![],
            enumeration: None,
            gap_enumeration: true,
            reduced_cost_fixing: true,
            fixing_upper_bound: None,
            objective_cutoff: None,
            gap_mip: None,
            preprocessing: PreprocessingOptions::default(),
            master_solver: crate::master::clp::MasterSolver::Clp,
            master_threads: 0,
            clp_options: crate::master::clp::ClpOptions::default(),
            bucket_steps: vec![],
            separation: SeparationOptions::default(),
            seed_routes: vec![],
        }
    }
}

#[derive(Clone, Debug)]
pub struct NetworkRoute {
    pub network: i32,
    pub route: Route,
}

impl NetworkRoute {
    fn same_path_and_selection(&self, other: &Self) -> bool {
        self.network == other.network
            && self.route.arcs == other.route.arcs
            && self.route.coupled_values == other.route.coupled_values
    }
}

#[derive(Debug)]
pub struct Output<const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    pub master: cg::Output,
    pub snapshot: NodeSnapshot<D>,
    /// Fixed contribution, separate from the remaining master quantities.
    pub fixed_routes: Vec<FixedRoute>,
    pub routes: Vec<NetworkRoute>,
    /// Restricted-master quantity for each registered route.
    pub values: Vec<f64>,
    pub duals: Vec<f64>,
    pub master_values: Vec<(i32, f64)>,
    /// Actual network pricing calls, rather than aggregate pricing batches.
    pub oracle_calls: Vec<(i32, usize)>,
    /// Automatically separated cut rows in this node's master.
    pub cuts: usize,
    /// LP value when separation first ran in this solve (NaN without it).
    pub lp_before_cuts: f64,
}

struct Oracle<const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    network: OracleNetwork<D>,
    total_multiplicity: Window,
    solver: Solver<D>,
    index: Arc<HashMap<i32, usize>>,
    costs: Vec<f64>,
    route_entries: Vec<(usize, f64)>,
    calls: usize,
    enumerated: Arc<HashSet<Vec<i32>>>,
    nonlinear_rows: Vec<(usize, usize)>,
    knapsack_rows: Vec<(usize, usize)>,
    presence_rows: Vec<(usize, usize)>,
    activity_rows: Vec<AccumulatedActivityEntry>,
    resource_groups: Vec<(
        usize,
        crate::master::branching::AccumulatedResourceGroupBranch,
    )>,
    /// Packing-set Ryan–Foster branch rows: coefficient one exactly for paths
    /// violating the constraint, which pricing also excludes.
    ryan_foster_rows: Vec<(usize, crate::pricing::restrictions::RyanFosterConstraint)>,
    arc_set_branch_rows: Vec<(usize, crate::pricing::restrictions::ArcSetConstraint)>,
    synchronized_windows: Vec<(usize, usize, Window)>,
    proved_zero_arcs: Vec<bool>,
    proved_multiplicity_upper: Option<f64>,
}
/// Immutable input topology and row definitions are shared across node forks.
/// Row edits copy only the coefficient arrays; multiplicity is node-local.
#[derive(Clone)]
struct OracleNetwork<const D: usize> {
    id: i32,
    graph: Arc<Graph<D>>,
    multiplicity: Window,
    arc_entries: Arc<Vec<Vec<(usize, f64)>>>,
    route_entries: Arc<Vec<(usize, f64)>>,
}
impl<const D: usize> From<Network<D>> for OracleNetwork<D> {
    fn from(network: Network<D>) -> Self {
        Self {
            id: network.id,
            graph: Arc::new(network.graph),
            multiplicity: network.multiplicity,
            arc_entries: Arc::new(network.arc_entries),
            route_entries: Arc::new(network.route_entries),
        }
    }
}
impl<const D: usize> Oracle<D> {
    fn multiplicity_upper(&self) -> f64 {
        self.network
            .multiplicity
            .upper
            .min(self.proved_multiplicity_upper.unwrap_or(f64::INFINITY))
    }
}
type IntegerWitness = (f64, Vec<FixedRoute>, Vec<(i32, f64)>);

struct State<const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    /// Ordered logical component branches, retained independently of physical
    /// row retirement so later class generation preserves its inherited tree.
    component_branches: Vec<ComponentClassBranching>,
    component_count_bounds: HashMap<i32, crate::master::preprocessing::Bounds>,
    component_local_rows: Arc<Vec<component::BranchRow>>,
    component_branch_exclusions: Arc<Vec<component::BranchRow>>,
    /// Original-model primal retained during this solve, separate from LP state.
    pricing_witness: Option<IntegerWitness>,
    /// Global feasible objective used only for objective-dependent fixing.
    tree_incumbent: f64,
    integer_primal_termination: bool,
    witness_tolerance: f64,
    /// Native unstabilized variable-bound pricing admission.
    box_pricing_admission: bool,
    /// Direct effective setup cost of ordinary and branch-row artificials.
    /// Retained independently of penalties raised during an LP continuation.
    ordinary_artificial_cost: f64,
    /// Immutable creation costs for separated-row artificial columns.
    cut_artificial_bases: HashMap<usize, f64>,
    variable_boxes: HashMap<i32, Vec<crate::master::preprocessing::Bounds>>,
    grouped_variable_boxes: HashMap<i32, grouped_boxes::PreparedBox>,
    original_variable_costs: Arc<Vec<OriginalVariableCosts>>,
    pricing_master: Option<(f64, f64)>,
    /// Reusable per-solve scratch; forks start with empty work buffers.
    pricing_duals: Vec<f64>,
    pricing_rhs: Vec<f64>,
    pricing_order_scratch: Vec<usize>,
    pricing_gap: (f64, f64),
    previous_fixing_gap: f64,
    gap_enumeration: bool,
    /// Tree-only lower bound for an unsolved child: min(parent bound, tree
    /// incumbent). Never read by column generation or warm starts.
    tree_bound_floor: f64,
    fixing_bound: Option<f64>,
    fixing_cutoffs: Option<Vec<Option<f64>>>,
    gap_checkpoint: Option<Box<gap_enumeration::GapCheckpoint<D>>>,
    enumerated_routes: usize,
    gap_pool_cutoff: Option<f64>,
    gap_mip: Option<crate::master::solvers::mip::MipOptions>,
    fixing_calls: usize,
    objective_fixed: bool,
    /// Directed original-domain phase-I proof for this model or a restriction.
    phase_one_infeasible: bool,
    mapped_subtree_size: f64,
    mapped_subtree_priority: f64,
    mapped_lineage: usize,
    branch_history_origin: Option<model_strong::BranchHistoryOrigin>,
    node_depth: usize,
    scheduler: Scheduler,
    synchronized_services: Vec<synchronization::Service>,
    oracles: Vec<Oracle<D>>,
    shared_offset: usize,
    // Node forks share registry metadata until a child appends or replays a
    // route. Route objects themselves remain independently copy-on-write.
    routes: Arc<Vec<Arc<NetworkRoute>>>,
    // Maintained schedule-identity index; coalesced schedules retain the first tag.
    tags: Arc<HashMap<(i32, String), i32>>,
    correction: Option<f64>,
    gradient: Option<Vec<f64>>,
    rhs: Vec<f64>,
    deadline: Instant,
    shared_rows: Vec<Row>,
    /// Physical zero-row slots; original row identities and replay data survive.
    retired_rows: HashSet<usize>,
    curvature_rows: Vec<cg::CurvatureRow>,
    fixed_routes: Vec<FixedRoute>,
    universe: Option<Vec<usize>>,
    enumeration_report: EnumerationReport,
    preprocessing: PreprocessingReport,
    master_variables: Vec<MasterVariable>,
    /// Declared P/N/F domains, unaffected by inferred bound tightening.
    master_variable_signs: Vec<i8>,
    /// Physical rows representing static bounds rather than shared constraints.
    master_variable_bound_rows: HashSet<usize>,
    route_upper_bounds: HashMap<usize, f64>,
    /// Automatic cut separation state, inherited by descendants.
    cuts: Option<separation::CutState>,
}
struct SavedNodePoint<const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    master: ClpMaster,
    output: cg::Output,
    state: State<D>,
}

struct AutoRankOneCapture<const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    pre_rank_one: Option<SavedNodePoint<D>>,
    rank_one_started_at: Instant,
    node_elapsed: std::time::Duration,
}

struct CheckpointStore<const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    prior_cg: Option<cg::Output>,
    rollback: Option<SavedNodePoint<D>>,
    auto_rank_one: Option<AutoRankOneCapture<D>>,
}
impl<const D: usize> Default for CheckpointStore<D> {
    fn default() -> Self {
        Self {
            prior_cg: None,
            rollback: None,
            auto_rank_one: None,
        }
    }
}

/// `*map.entry(row).or_insert(zero) += value` on a row-sorted vector. Route
/// rows are few and cut rows arrive ascending, so most updates append.
fn accumulate<T: Copy + std::ops::AddAssign>(
    values: &mut Vec<(usize, T)>,
    row: usize,
    zero: T,
    value: T,
) -> &mut T {
    let at = if values.last().is_none_or(|&(last, _)| last < row) {
        values.push((row, zero));
        values.len() - 1
    } else {
        match values.binary_search_by_key(&row, |&(row, _)| row) {
            Ok(at) => at,
            Err(at) => {
                values.insert(at, (row, zero));
                at
            }
        }
    };
    let slot = &mut values[at].1;
    *slot += value;
    slot
}

/// Row-sorted coefficients, including explicit zeros.
fn entries_base<const D: usize>(
    oracle: &Oracle<D>,
    route: &Route,
    offset: usize,
) -> Result<Vec<(usize, f64)>> {
    let mut values = Vec::new();
    for &(row, value) in &oracle.route_entries {
        accumulate(&mut values, row, 0., value);
    }
    for &(row, value) in oracle.network.route_entries.iter() {
        accumulate(&mut values, offset + row, 0., value);
    }
    for id in &route.arcs {
        let index = *oracle
            .index
            .get(id)
            .ok_or_else(|| invalid("unknown network route arc"))?;
        for &(row, value) in &oracle.network.arc_entries[index] {
            accumulate(&mut values, offset + row, 0., value);
        }
    }
    if values.iter().any(|(_, value)| !value.is_finite()) {
        return Err(invalid("network route coefficient overflow"));
    }
    for (row, coefficient) in nonlinear::deterministic_entries(oracle, route)? {
        accumulate(&mut values, offset + row, 0., coefficient);
    }
    Ok(values)
}
fn entries<const D: usize>(
    oracle: &Oracle<D>,
    route: &Route,
    offset: usize,
) -> Result<Vec<(usize, f64)>> {
    let mut values = entries_base(oracle, route, offset)?;
    for (row, coefficient) in activity_rows::paired_entries(oracle, route)? {
        accumulate(&mut values, offset + row, 0., coefficient);
    }
    if values.iter().any(|(_, value)| !value.is_finite()) {
        return Err(invalid("paired row accumulation overflow"));
    }
    values.retain(|(_, value)| *value != 0.);
    Ok(values)
}

#[cfg(test)]
#[path = "../../../tests/unit/master/model/multiplicity_tests.rs"]
mod multiplicity_tests;

#[cfg(test)]
#[path = "../../../tests/unit/master/model/sharing_tests.rs"]
mod sharing_tests;

use solve::{run, validate_options};
pub use solve::{solve, solve_master, solve_with_master_variables};

#[cfg(test)]
#[path = "../../../tests/unit/master/model/bounded_walk_tests.rs"]
mod bounded_walk_tests;

mod family_registration;
pub use family_registration::{BranchFamilyRegistration, BranchingRegistration, BranchingRegistry};
