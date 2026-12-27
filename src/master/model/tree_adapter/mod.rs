//! Shared-network tree over assignment, integer master and original activities.
//! Unsupported fractional domains remain open rather than claiming optimality.
use super::*;
mod adapter;
mod branching;
mod diving;
mod fixed_solution_cuts;
mod greedy;
mod integer_objective;
mod local_search;
mod master_heuristic;
mod parallel;
mod primal_callbacks;
pub use diving::DivingOptions;
pub use fixed_solution_cuts::{FixedSolutionCut, FixedSolutionInput, FixedSolutionSeparator};
pub use local_search::LocalSearchOptions;
pub use master_heuristic::{
    MasterHeuristic, MasterHeuristicInput, ResidualMasterCoordinate, ResidualMasterSolution,
};
pub use primal_callbacks::{
    PrimalHeuristic, PrimalHeuristicInput, PrimalHeuristicSolution, PrimalHeuristicSource,
};
pub(super) mod proposals;
mod time_windows;
mod witness;
use crate::master::{tree::TreeStatus, LpMaster};
use std::time::Duration;
pub(super) use witness::{replay_integer_witness, validate_routes};

mod settings;
mod setup;
pub use settings::{
    IntegerBoundRounding, ModelTreeOptions, NetworkBranchDirection, NetworkBranchPriorities,
    NetworkBranchingPolicy, RestrictedMasterMip, TreeSearchPolicy,
};

#[derive(Debug)]
pub struct ModelTreeOutput {
    pub status: TreeStatus,
    pub bound_mode: cg::BoundMode,
    /// Selected-channel lower bound, including proofs of gap-closed nodes.
    /// `Optimal` within the requested gap does not imply equality to the incumbent.
    pub bound: f64,
    pub incumbent: f64,
    /// Integer route quantities, retaining their network identities.
    pub routes: Vec<FixedRoute>,
    pub master_values: Vec<(i32, f64)>,
    pub nodes: usize,
    /// Dispatches containing two or more concurrently evaluated fresh nodes.
    /// Prepared results, singleton dispatches and heuristic solves are excluded.
    pub parallel_batches: usize,
    /// Fresh node work, including exact-pricing trials and bound-pruned fresh nodes.
    /// Reusing a completed exact trial does not count it a second time.
    pub processed_nodes: usize,
    pub strong_branching_trials: usize,
    pub mapped_history_ranked: usize,
    pub mapped_branch_evaluations: Vec<MappedBranchEvaluation>,
    pub open_nodes: usize,
    pub iterations: usize,
    pub pricing_calls: usize,
    pub oracle_calls: Vec<(i32, usize)>,
    pub enumerated_mip_calls: usize,
    pub enumerated_mip_nodes: usize,
    pub enumerated_mip_failures: usize,
    pub enumeration_reports: Vec<EnumerationReport>,
    /// Column-generation solves inside diving heuristics (not tree nodes).
    pub diving_nodes: usize,
    pub greedy_nodes: usize,
    /// Restricted-master integer heuristic solves.
    pub restricted_mip_calls: usize,
}

type TreeFrontier<const D: usize> = crate::master::tree::TreeFrontier<NodeSnapshot<D>, Output<D>>;
pub(super) use crate::master::tree::queue_bound;
#[cfg(test)]
use crate::master::tree::{
    bound_priority_bound, bound_priority_less, bound_priority_values, BoundPriorityKey,
};
impl<const D: usize> crate::master::tree::NodeInfo for NodeSnapshot<D> {
    fn depth(&self) -> usize {
        self.state.node_depth
    }
    fn numerical_bound(&self) -> f64 {
        self.warm.numerical_bound
    }
}
impl<const D: usize> crate::master::tree::Evaluation for Output<D> {
    fn proven_infeasible(&self) -> bool {
        model_strong::proven_infeasible(self)
    }
    fn primal_bound(&self) -> f64 {
        if self.master.iterations == 0 {
            f64::INFINITY
        } else {
            self.master.lp
        }
    }
}

impl<const D: usize> NodeSnapshot<D> {
    /// Bound used by the tree to prune and report an open node. A fork can
    /// drop incumbent-justified warm bounds; the tree floor keeps
    /// min(parent bound, incumbent), valid for every solution of the child.
    pub(super) fn tree_bound(&self) -> f64 {
        self.warm.bound.max(self.state.tree_bound_floor)
    }
    // Replay rounded columns and fixed routes in the original graph and rows,
    // using exact sums and an upward objective bound.
    pub(super) fn integer_witness(&self, tolerance: f64) -> Result<Option<IntegerWitness>> {
        let current = replay_integer_witness(
            &self.state,
            &self.master,
            |column| {
                self.warm
                    .columns
                    .get(column)
                    .and_then(|m| m.as_ref())
                    .map(|m| m.tag)
            },
            tolerance,
        )?;
        let retained = witness::retained_witness(self)?;
        Ok(match (current, retained) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (a, b) => a.or(b),
        })
    }
}

/// Best-bound assignment tree. Each child prices all its networks and carries
/// inherited rows/fixed routes. A selected lower bound that rules out improving
/// an original-model incumbent closes the node even if its LP is unfinished.
/// Otherwise incomplete pricing or lack of an assignment candidate leaves an
/// open node; finite artificial penalties alone never prove infeasibility.
fn evaluate_model<const D: usize>(
    problem: Problem<D>,
    options: ModelTreeOptions,
) -> Result<ModelTreeOutput> {
    evaluate_with_variables(problem, vec![], options)
}

fn evaluate_with_variables<const D: usize>(
    problem: Problem<D>,
    variables: Vec<MasterVariable>,
    options: ModelTreeOptions,
) -> Result<ModelTreeOutput> {
    solve(Start::Fresh(problem, variables), options)
}

impl<const D: usize> NodeSnapshot<D> {
    /// Run a tree from this restricted model, preserving shared cuts, fixed
    /// routes, static variables and complete universes. The parent is reusable.
    pub fn solve_tree(&self, options: ModelTreeOptions) -> Result<ModelTreeOutput> {
        crate::master::tree::solve(self, options)
    }
}

enum Start<const D: usize> {
    Fresh(Problem<D>, Vec<MasterVariable>),
    Snapshot(Box<NodeSnapshot<D>>),
}

fn phased_fallback_selection<const D: usize>(
    children: Option<(Vec<NodeSnapshot<D>>, branching::ChildOrder)>,
) -> Option<model_strong::Selection<D>> {
    children.map(|(nodes, order)| {
        let mut selection = model_strong::Selection::fresh(nodes);
        if order == branching::ChildOrder::LowerThenUpper {
            selection.reverse();
        }
        selection
    })
}

fn solve<const D: usize>(
    start: Start<D>,
    mut options: ModelTreeOptions,
) -> Result<ModelTreeOutput> {
    // Rebuild lookup tables after caller edits or a change of problem.
    options.invalidate_branching_cache();
    let Some(resource) = options.time_window_selection else {
        return solve_split(start, options, &[]);
    };
    let Start::Fresh(mut problem, variables) = start else {
        return Err(invalid(
            "time-window selection branching requires a fresh network problem",
        ));
    };
    #[cfg(not(feature = "multi-time-windows"))]
    {
        let _ = (resource, &mut problem, variables);
        Err(invalid(
            "time-window selection branching requires multi-time-windows",
        ))
    }
    #[cfg(feature = "multi-time-windows")]
    {
        let mut options = options;
        problem.validate()?;
        let component_positions: HashMap<_, HashMap<_, _>> = problem
            .networks
            .iter()
            .map(|n| {
                (
                    n.id,
                    n.graph
                        .arcs
                        .iter()
                        .enumerate()
                        .map(|(i, a)| (a.id, i))
                        .collect(),
                )
            })
            .collect();
        let windows = time_windows::split(&mut problem, resource)?;
        for class in &mut options.branching_registry.component_classes {
            if let Some(w) = windows.iter().find(|w| w.network == class.network) {
                let positions = &component_positions[&class.network];
                for coordinate in &mut class.coordinates {
                    if coordinate.arc_values.len() != positions.len() {
                        return Err(invalid("component coordinate mapping"));
                    }
                    let original = coordinate.arc_values.clone();
                    for copy in w.split.arcs.iter().filter(|a| a.arc != a.original) {
                        coordinate
                            .arc_values
                            .push(original[positions[&copy.original]]);
                    }
                }
            }
        }
        for generator in &mut options.branching_registry.component_generators {
            if let Some(w) = windows.iter().find(|w| w.network == generator.network) {
                let positions = &component_positions[&generator.network];
                let copies: Vec<_> = w
                    .split
                    .arcs
                    .iter()
                    .filter(|a| a.arc != a.original)
                    .map(|a| (positions.len(), positions[&a.original]))
                    .enumerate()
                    .map(|(i, (base, original))| (base + i, original))
                    .collect();
                generator.remap_arcs(&copies)?;
            }
        }
        for variable in &mut options.branching_registry.mapped_variables {
            for contribution in &mut variable.networks {
                if let Some(w) = windows.iter().find(|w| w.network == contribution.network) {
                    let original = contribution.arcs.clone();
                    for copy in w.split.arcs.iter().filter(|a| a.arc != a.original) {
                        if let Some(&(_, coefficient)) =
                            original.iter().find(|(id, _)| *id == copy.original)
                        {
                            contribution.arcs.push((copy.arc, coefficient));
                        }
                    }
                }
            }
        }
        for model in Arc::make_mut(&mut options.node.original_variable_costs) {
            if let Some(w) = windows.iter().find(|w| w.network == model.network) {
                model.copy_arcs(
                    w.split
                        .arcs
                        .iter()
                        .filter(|a| a.arc != a.original)
                        .map(|a| (a.arc, a.original)),
                );
            }
        }
        for group in &mut options.node.grouped_variable_boxes {
            if let Some(w) = windows.iter().find(|w| w.network == group.variable.network) {
                let original = group.variable.arcs.clone();
                for copy in w.split.arcs.iter().filter(|a| a.arc != a.original) {
                    if let Some(&(_, coefficient)) =
                        original.iter().find(|(id, _)| *id == copy.original)
                    {
                        group.variable.arcs.push((copy.arc, coefficient));
                    }
                }
            }
        }
        let mut output = solve_split(Start::Fresh(problem, variables), options, &windows)?;
        for fixed in &mut output.routes {
            time_windows::restore(&windows, &mut fixed.route);
        }
        Ok(output)
    }
}

fn solve_split<const D: usize>(
    start: Start<D>,
    mut options: ModelTreeOptions,
    windows: &[time_windows::NetworkWindows],
) -> Result<ModelTreeOutput> {
    let networks = setup::prepare(&start, &mut options)?;
    let initial_bound = match &start {
        Start::Fresh(..) => f64::NEG_INFINITY,
        Start::Snapshot(node) => {
            let selected = match options.node.cg.bound_mode {
                cg::BoundMode::Numerical => node.warm.numerical_bound,
                cg::BoundMode::Certified => node.warm.certified_bound,
            };
            if node.warm.bound_mode == options.node.cg.bound_mode {
                selected.max(node.state.tree_bound_floor)
            } else {
                selected
            }
        }
    };
    if !options.scoring_gap_tolerance.is_finite() || options.scoring_gap_tolerance < 0. {
        return Err(invalid("scoring gap tolerance"));
    }
    if !options.tolerance.is_finite() || options.tolerance <= 0. || options.tolerance >= 0.5 {
        return Err(invalid(
            "assignment tree tolerance must be between zero and one half",
        ));
    }
    let deadline = Instant::now()
        .checked_add(options.time_limit)
        .ok_or_else(|| invalid("assignment tree time limit"))?;
    let mut result = ModelTreeOutput {
        status: TreeStatus::Incomplete,
        bound_mode: options.node.cg.bound_mode,
        bound: initial_bound,
        incumbent: f64::INFINITY,
        routes: vec![],
        master_values: vec![],
        nodes: 0,
        parallel_batches: 0,
        processed_nodes: 0,
        strong_branching_trials: 0,
        mapped_history_ranked: 0,
        mapped_branch_evaluations: vec![],
        open_nodes: 1,
        iterations: 0,
        pricing_calls: 0,
        oracle_calls: networks.into_iter().map(|id| (id, 0)).collect(),
        enumerated_mip_calls: 0,
        enumerated_mip_nodes: 0,
        enumerated_mip_failures: 0,
        enumeration_reports: vec![],
        diving_nodes: 0,
        greedy_nodes: 0,
        restricted_mip_calls: 0,
    };
    let mut initial_solution = options.initial_solution.take();
    if let Some((cost, routes)) = &mut initial_solution {
        witness::prepare_initial_routes(&start, *cost, routes)?;
    }
    if options.node_limit == 0 || options.time_limit.is_zero() {
        result.status = if options.node_limit == 0 {
            TreeStatus::NodeLimit
        } else {
            TreeStatus::TimeLimit
        };
        // With no search, return the caller-validated witness and its supplied
        // objective. A running search installs an incumbent only after replay.
        if let Some((cost, routes)) = initial_solution {
            result.incumbent = cost;
            result.routes = routes;
        }
        return Ok(result);
    }
    let node_options = |remaining: Duration| {
        let mut node = options.node.clone();
        node.search_inactive_columns |= options.share_inactive_columns;
        // Caller-supplied initial routes are validated against the prepared
        // root before their objective authorizes any pricing exclusions.
        node.fixing_upper_bound = None;
        node.cg.time_limit = node.cg.time_limit.min(remaining);
        node
    };
    let configured = node_options(deadline.saturating_duration_since(Instant::now()));
    let root = match start {
        Start::Fresh(problem, variables) => {
            if options.greedy {
                let (master, state, configured) =
                    solve::prepare_with_seed_routes(problem, variables, configured, &[], &[], &[])?;
                greedy::run(
                    &master,
                    &state,
                    &configured,
                    None,
                    &options,
                    &mut result,
                    deadline,
                )?;
                solve::run(master, state, configured)?
            } else {
                solve_with_master_variables(problem, variables, configured)?
            }
        }
        Start::Snapshot(mut node) => {
            node.state.mapped_lineage = 0;
            if options.greedy {
                let prepared = configured.clone();
                greedy::run(
                    &node.master,
                    &node.state,
                    &prepared,
                    Some(&node.warm),
                    &options,
                    &mut result,
                    deadline,
                )?;
            }
            node.solve(configured)?
        }
    };
    if let Some((cost, routes)) = initial_solution {
        witness::install_initial(&root.snapshot.state, cost, routes, &mut result)?;
    }
    let base_depth = root.snapshot.state.node_depth;
    let mut subtree_history = options
        .branching_registry()
        .strong_branching
        .as_ref()
        .filter(|s| s.use_history_subtree_size)
        .map(|_| crate::master::tree::strong::SubtreeHistory::new());
    let mut pending = TreeFrontier::new(
        options.tree_search,
        options.open_node_limit,
        options.strategy2_bound_rounding,
    );
    let mut unresolved = None;
    let mut closed_bound = f64::INFINITY;
    let mut mapped_history = model_strong::History::default();
    mapped_history.incidence_history = root.snapshot.incidence_separator_history();
    let mut selected_nodes = 0;
    let workers = parallel::workers(options.threads)?;
    let stop = crate::master::tree::run(
        &mut adapter::NetworkSearch {
            options: &options,
            result: &mut result,
            deadline,
            windows,
            base_depth,
            subtree_history: &mut subtree_history,
            mapped_history: &mut mapped_history,
            selected_nodes: &mut selected_nodes,
            unresolved: &mut unresolved,
            closed_bound: &mut closed_bound,
            workers: workers.as_ref(),
            local_search_rng: crate::rng::GnuRand::new(
                options
                    .local_search
                    .as_ref()
                    .map_or(1, |config| config.seed),
            ),
        },
        &mut pending,
        Some(root),
    )?;
    match stop {
        crate::master::tree::Stop::Exhausted => result.status = TreeStatus::Optimal,
        crate::master::tree::Stop::OverflowOnly => result.status = TreeStatus::Incomplete,
        crate::master::tree::Stop::NodeLimit => result.status = TreeStatus::NodeLimit,
        crate::master::tree::Stop::TimeLimit => result.status = TreeStatus::TimeLimit,
        crate::master::tree::Stop::Requested => {}
    }
    result.pricing_calls += mapped_history.pricing_calls;
    result.iterations += mapped_history.iterations;
    for (id, calls) in mapped_history.oracle_calls {
        if let Some((_, total)) = result
            .oracle_calls
            .iter_mut()
            .find(|(network, _)| *network == id)
        {
            *total += calls;
        }
    }
    result.strong_branching_trials = mapped_history.trials;
    result.mapped_history_ranked = mapped_history.ranked;
    result.mapped_branch_evaluations = mapped_history.evaluations;
    // A frontier node already covered by the incumbent's bound is closed even
    // if its LP was not re-solved. Unknown bounds remain negative infinity.
    let mut pending = pending.into_nodes();
    pending.retain(|node| {
        let keep =
            !node.proven_infeasible() && !options.closes(node.node.tree_bound(), result.incumbent);
        if !keep {
            if !node.proven_infeasible() {
                closed_bound = closed_bound.min(node.node.tree_bound());
            }
            if let Some(history) = &mut subtree_history {
                history.close(node.node.state.mapped_lineage);
            }
        }
        keep
    });
    result.open_nodes = pending.len() + usize::from(unresolved.is_some());
    result.bound = pending
        .iter()
        .map(|node| node.node.tree_bound())
        .chain(unresolved)
        .chain(std::iter::once(closed_bound))
        .fold(result.incumbent, f64::min);
    if result.open_nodes == 0 {
        result.status = if result.incumbent.is_finite() {
            TreeStatus::Optimal
        } else {
            TreeStatus::Infeasible
        };
    }
    Ok(result)
}

#[cfg(test)]
#[path = "../../../../tests/unit/master/tree/model_tests.rs"]
mod tree_search_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/master/model/stalled_bound_tests.rs"]
mod stalled_bound_tests;

impl<const D: usize> crate::master::tree::TreeInput for Problem<D> {
    type Options = ModelTreeOptions;
    type Output = ModelTreeOutput;
    fn run_tree(self, options: Self::Options) -> Result<Self::Output> {
        evaluate_model(self, options)
    }
}
impl<const D: usize> crate::master::tree::TreeInput for (Problem<D>, Vec<MasterVariable>) {
    type Options = ModelTreeOptions;
    type Output = ModelTreeOutput;
    fn run_tree(self, options: Self::Options) -> Result<Self::Output> {
        evaluate_with_variables(self.0, self.1, options)
    }
}
impl<const D: usize> crate::master::tree::TreeInput for &NodeSnapshot<D> {
    type Options = ModelTreeOptions;
    type Output = ModelTreeOutput;
    fn run_tree(self, options: Self::Options) -> Result<Self::Output> {
        solve(Start::Snapshot(Box::new(self.fork()?)), options)
    }
}
