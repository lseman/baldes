//! Branching policy, tree budgets and stopping tolerances.
use super::*;

const DEFAULT_OPEN_NODE_LIMIT: usize = 1000;

/// Family/child ordering only; it never changes a disjunction or a proof bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NetworkBranchingPolicy {
    /// Prefer fractional route counts, then use shared-resource/assignment fallback;
    /// commit count children upward first, matching the recovered native control.
    #[default]
    MultiplicityFirst,
    /// Existing shared-resource/assignment-first policy with lower children first.
    ResourceFirst,
    /// Evaluate registered original generators and fallback families together
    /// through the recovered phased scoring/history mechanisms.
    Phased,
}

impl NetworkBranchingPolicy {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "resource-first" => Ok(Self::ResourceFirst),
            "multiplicity-first" => Ok(Self::MultiplicityFirst),
            "phased" => Ok(Self::Phased),
            _ => Err(invalid(
                "network branching must be resource-first, multiplicity-first or phased",
            )),
        }
    }
}

pub use crate::master::tree::{IntegerBoundRounding, TreeSearchPolicy};
/// Explicit model-family registration priorities. Defaults reuse the routing
/// adapter preset; native models can register other priorities.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NetworkBranchPriorities {
    pub multiplicity: f64,
    pub resource: f64,
    pub assignment: f64,
    pub master_variable: f64,
    pub arc: f64,
    pub window: f64,
}
impl Default for NetworkBranchPriorities {
    fn default() -> Self {
        Self {
            multiplicity: 11.,
            resource: 10.,
            assignment: 3.,
            master_variable: 1.5,
            arc: 1.,
            window: 1.5,
        }
    }
}
impl NetworkBranchPriorities {
    pub(super) fn validate(&self) -> Result<()> {
        if [
            self.multiplicity,
            self.resource,
            self.assignment,
            self.master_variable,
            self.arc,
            self.window,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            Ok(())
        } else {
            Err(invalid("finite network branch family priorities required"))
        }
    }
}

/// Constructor/trial order for a named integer branch generator. This does
/// not override the frontier's subsequent bound/depth comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NetworkBranchDirection {
    UpperFirst,
    LowerFirst,
}

impl NetworkBranchDirection {
    pub(in crate::master::model) fn sides(self) -> [usize; 2] {
        match self {
            Self::UpperFirst => [1, 0],
            Self::LowerFirst => [0, 1],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelTreeOptions {
    /// Unified configuration and registration of all branching families.
    pub branching_registry: crate::master::model::BranchingRegistry,
    pub node: Options,
    pub tree_search: TreeSearchPolicy,
    /// Rounding mode for strategy-2's integer-valued dual-bound queue key.
    pub strategy2_bound_rounding: IntegerBoundRounding,
    /// Number of nodes held in the native primary frontier before overflow.
    pub open_node_limit: usize,
    /// Native absolute optimality-gap control for continuous-objective branch
    /// scoring. This margin does not change published proof bounds.
    pub scoring_gap_tolerance: f64,
    /// Diving primal heuristic; disabled by default, as in the native solver.
    pub diving: Option<DivingOptions>,
    /// Construct an initial residual solution by shifted-cost network pricing.
    pub greedy: bool,
    /// Application-defined primal candidates, replayed before acceptance.
    pub primal_heuristics: Vec<PrimalHeuristic>,
    /// Residual master candidate before dive child cuts and column generation.
    pub master_heuristic: Option<MasterHeuristic>,
    /// User presence cuts separated before a dive child evaluates its fixed solution.
    pub fixed_solution_separators: Vec<FixedSolutionSeparator>,
    /// Random incumbent partial-column fixing and child diving; disabled by default.
    pub local_search: Option<LocalSearchOptions>,
    /// Restricted-master integer heuristic; disabled by default, as in native.
    pub restricted_master_mip: Option<RestrictedMasterMip>,
    /// Native `optimalityGapTolerance`: a node closes when its bound is within
    /// this absolute gap of the incumbent.
    pub absolute_gap: f64,
    /// Native `relOptimalityGapTolerance`, relative to the incumbent.
    pub relative_gap: f64,
    /// Every integer solution has an integer objective, so node bounds are
    /// rounded up before pruning (native `integerValuedBound`). Validated.
    pub integer_objective: bool,
    /// Worker threads evaluating a batch of open nodes concurrently. One keeps
    /// the sequential native search; more change the trajectory, never proofs.
    pub threads: usize,
    /// Reprice paths discovered in other tree nodes/trials in this recipient.
    /// Disabled by default; the retained native inactive-search gate is zero.
    pub share_inactive_columns: bool,
    pub node_limit: usize,
    pub time_limit: Duration,
    pub tolerance: f64,
    pub enumerated_mip: Option<crate::master::solvers::mip::MipOptions>,
    /// Branch on how often each time window of a network vertex is selected,
    /// on this disposable resource (multi-time-windows builds, fresh problems
    /// only). Arcs into multi-window vertices are copied once per window;
    /// reported routes use the input arc IDs.
    pub time_window_selection: Option<usize>,
    /// Caller-validated integer solution (for example a heuristic one) and
    /// its full objective, including any recourse paid by master variables.
    /// Search derives synchronized service decisions from the selected routes
    /// and uses the replayed objective. A zero search budget returns the supplied
    /// objective after checking route quantities, physical paths and the copies
    /// already fixed in a resumed snapshot.
    pub initial_solution: Option<(f64, Vec<FixedRoute>)>,
}
/// Native `RestrictedMasterIpHeuristic` controls.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RestrictedMasterMip {
    /// Run at every `frequency`-th selected node; zero runs at the root only.
    pub frequency: usize,
    /// Seconds per MIP solve.
    pub time_limit: f64,
    pub node_limit: usize,
}
impl Default for RestrictedMasterMip {
    fn default() -> Self {
        Self {
            frequency: 0,
            time_limit: 10.,
            node_limit: 100_000,
        }
    }
}
impl RestrictedMasterMip {
    pub(in crate::master::model) fn due(&self, depth: usize, selected: usize) -> bool {
        if self.frequency == 0 {
            depth == 0
        } else {
            selected.saturating_sub(1).is_multiple_of(self.frequency)
        }
    }
}

impl ModelTreeOptions {
    /// Whether a node bound closes it against the incumbent: integer-valued
    /// objectives round the bound up first, and the gap is the largest of
    /// the tree tolerance, the scale-dependent comparison band, and the absolute
    /// and relative gaps. These comparisons do not raise published proof bounds.
    pub(in crate::master::model) fn closes(&self, bound: f64, incumbent: f64) -> bool {
        let bound = if self.integer_objective && bound.is_finite() {
            (bound - (1e-6 + 1e-10 * bound.abs())).ceil()
        } else {
            bound
        };
        let comparison_band = if bound.is_finite() && incumbent.is_finite() {
            1e-6 + 1e-10 * bound.abs().max(incumbent.abs())
        } else {
            0.
        };
        let gap = if incumbent.is_finite() {
            self.tolerance
                .max(comparison_band)
                .max(self.absolute_gap)
                .max(self.relative_gap * incumbent.abs())
        } else {
            self.tolerance
        };
        bound >= incumbent - gap
    }
}

impl Default for ModelTreeOptions {
    fn default() -> Self {
        Self {
            branching_registry: crate::master::model::BranchingRegistry::default(),
            node: Options::default(),
            tree_search: TreeSearchPolicy::default(),
            strategy2_bound_rounding: IntegerBoundRounding::default(),
            open_node_limit: DEFAULT_OPEN_NODE_LIMIT,
            scoring_gap_tolerance: 1e-6,
            diving: None,
            greedy: false,
            primal_heuristics: vec![],
            master_heuristic: None,
            fixed_solution_separators: vec![],
            local_search: None,
            restricted_master_mip: None,
            absolute_gap: 1e-6,
            relative_gap: 1e-9,
            integer_objective: false,
            threads: 1,
            share_inactive_columns: false,
            node_limit: 10000,
            time_limit: Duration::from_secs(120),
            tolerance: 1e-6,
            enumerated_mip: None,
            time_window_selection: None,
            initial_solution: None,
        }
    }
}
