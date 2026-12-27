use super::*;
use crate::master::LpMaster;

mod assignments;
mod routes;
mod rows;

pub(super) use routes::{
    install_fixed_routes, install_seed_routes, integer_route_feasible, original_route_feasible,
};
#[cfg(test)]
use rows::appended_row_value;

/// Coefficients of one additive shared row for one pricing network.
/// Arc coefficients follow the original graph's physical arc order.
#[derive(Clone, Debug)]
pub struct RowCoefficients {
    pub network: i32,
    pub arcs: Vec<f64>,
    pub per_route: f64,
}

#[derive(Clone, Debug)]
pub struct FixedRoute {
    pub route: NetworkRoute,
    pub quantity: f64,
}

pub(super) fn valid_route_quantity(quantity: f64, integer: bool) -> bool {
    quantity > 0. && quantity <= 9_007_199_254_740_992. && (!integer || quantity.fract() == 0.)
}

/// Fractional use of a unit-cover shared row by one network.
#[derive(Clone, Copy, Debug)]
pub struct Assignment {
    pub shared_row: usize,
    pub network: i32,
    pub value: f64,
}

/// Owned master, route registry and independent pricing states for every network.
/// Solving, branching and fixing fork this state; the parent remains reusable.
pub struct NodeSnapshot<const D: usize = { crate::DEFAULT_RESOURCE_DIMENSIONS }> {
    pub(super) master: ClpMaster,
    pub(super) warm: RetainedWarmStart,
    pub(super) state: State<D>,
}

impl<const D: usize> std::fmt::Debug for NodeSnapshot<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetworkNodeSnapshot")
            .field("networks", &self.state.oracles.len())
            .field("rows", &self.master.rhs.len())
            .field("columns", &self.master.costs.len())
            .field("fixed_routes", &self.state.fixed_routes.len())
            .finish()
    }
}

impl<const D: usize> State<D> {
    pub(super) fn fork_state(&self) -> Self {
        State {
            component_branches: self.component_branches.clone(),
            component_count_bounds: self.component_count_bounds.clone(),
            component_local_rows: self.component_local_rows.clone(),
            component_branch_exclusions: self.component_branch_exclusions.clone(),
            pricing_witness: self.pricing_witness.clone(),
            tree_incumbent: self.tree_incumbent,
            integer_primal_termination: self.integer_primal_termination,
            witness_tolerance: self.witness_tolerance,
            box_pricing_admission: self.box_pricing_admission,
            ordinary_artificial_cost: self.ordinary_artificial_cost,
            cut_artificial_bases: self.cut_artificial_bases.clone(),
            variable_boxes: self.variable_boxes.clone(),
            grouped_variable_boxes: self.grouped_variable_boxes.clone(),
            original_variable_costs: self.original_variable_costs.clone(),
            pricing_master: None,
            pricing_duals: vec![],
            pricing_rhs: vec![],
            pricing_order_scratch: vec![],
            pricing_gap: self.pricing_gap,
            previous_fixing_gap: self.previous_fixing_gap,
            gap_enumeration: self.gap_enumeration,
            tree_bound_floor: self.tree_bound_floor,
            fixing_bound: None,
            fixing_cutoffs: None,
            gap_checkpoint: None,
            enumerated_routes: self.enumerated_routes,
            gap_pool_cutoff: self.gap_pool_cutoff,
            gap_mip: self.gap_mip.clone(),
            fixing_calls: self.fixing_calls,
            objective_fixed: self.objective_fixed,
            phase_one_infeasible: self.phase_one_infeasible,
            mapped_subtree_size: self.mapped_subtree_size,
            mapped_subtree_priority: self.mapped_subtree_priority,
            mapped_lineage: self.mapped_lineage,
            branch_history_origin: self.branch_history_origin.clone(),
            node_depth: self.node_depth,
            scheduler: self.scheduler.fresh(),
            synchronized_services: self.synchronized_services.clone(),
            oracles: self
                .oracles
                .iter()
                .map(|o| Oracle {
                    network: o.network.clone(),
                    total_multiplicity: o.total_multiplicity,
                    solver: o.solver.fork_for_node(),
                    index: o.index.clone(),
                    costs: vec![],
                    route_entries: o.route_entries.clone(),
                    calls: 0,
                    enumerated: o.enumerated.clone(),
                    nonlinear_rows: o.nonlinear_rows.clone(),
                    knapsack_rows: o.knapsack_rows.clone(),
                    presence_rows: o.presence_rows.clone(),
                    activity_rows: o.activity_rows.clone(),
                    resource_groups: o.resource_groups.clone(),
                    ryan_foster_rows: o.ryan_foster_rows.clone(),
                    arc_set_branch_rows: o.arc_set_branch_rows.clone(),
                    synchronized_windows: o.synchronized_windows.clone(),
                    proved_zero_arcs: o.proved_zero_arcs.clone(),
                    proved_multiplicity_upper: o.proved_multiplicity_upper,
                })
                .collect(),
            shared_offset: self.shared_offset,
            routes: self.routes.clone(),
            tags: self.tags.clone(),
            correction: None,
            gradient: None,
            rhs: self.rhs.clone(),
            deadline: self.deadline,
            shared_rows: self.shared_rows.clone(),
            retired_rows: self.retired_rows.clone(),
            curvature_rows: self.curvature_rows.clone(),
            fixed_routes: self.fixed_routes.clone(),
            universe: self.universe.clone(),
            enumeration_report: self.enumeration_report.clone(),
            preprocessing: self.preprocessing.clone(),
            master_variables: self.master_variables.clone(),
            master_variable_signs: self.master_variable_signs.clone(),
            master_variable_bound_rows: self.master_variable_bound_rows.clone(),
            route_upper_bounds: self.route_upper_bounds.clone(),
            cuts: self.cuts.clone(),
        }
    }

    pub(super) fn snapshot_for_checkpoint(&self) -> Self {
        let mut forked = self.fork_state();
        for (dst, src) in forked.oracles.iter_mut().zip(&self.oracles) {
            dst.calls = src.calls;
            dst.solver.rollback_point_saved = false;
            dst.solver.requires_rollback = false;
        }
        forked
    }
}

impl<const D: usize> NodeSnapshot<D> {
    pub(crate) fn incidence_separator_history(&self) -> Option<crate::cuts::IncidenceCutSeparator> {
        self.state.cuts.as_ref()?.incidence_history()
    }

    pub(crate) fn set_incidence_separator_history(
        &mut self,
        history: &crate::cuts::IncidenceCutSeparator,
    ) {
        if let Some(cuts) = &mut self.state.cuts {
            cuts.set_incidence_history(history);
        }
    }

    /// Prepare a new tree-node evaluation or strong-branching trial. Same-node
    /// resumes deliberately bypass this reset and retain their current state.
    pub(crate) fn prepare_evaluation(&mut self) -> Result<()> {
        self.reset_evaluation_artificials()?;
        self.reset_evaluation_incidence_phase();
        Ok(())
    }

    fn reset_evaluation_incidence_phase(&mut self) {
        if self
            .state
            .cuts
            .as_ref()
            .and_then(|cuts| cuts.incidence_config())
            .is_some()
        {
            self.state.oracles[0].solver.cuts.reset_separation_phase();
        }
    }

    /// Simplex pivots recorded on this retained master since its last fork.
    /// Forks reset the counter; discarded trial/checkpoint masters are excluded.
    pub fn master_simplex_iterations(&self) -> usize {
        self.master.simplex_iterations
    }

    /// Completed IPM Newton iterations on this retained master since its last fork.
    /// Forks reset the counter; discarded trial/checkpoint masters are excluded.
    pub fn master_ipm_iterations(&self) -> usize {
        self.master.ipm_iterations
    }

    pub(crate) fn fork(&self) -> Result<Self> {
        let mut node = Self {
            master: self.master.try_clone()?,
            warm: self.warm.clone(),
            state: self.state.fork_state(),
        };
        Self::reset_fork_state(&mut node.warm, &mut node.state);
        Ok(node)
    }

    /// Reset fork authority independently of how its LP is copied or transported.
    pub(super) fn reset_fork_state(warm: &mut RetainedWarmStart, state: &mut State<D>) {
        // Incumbents are supplied by each solve's owner, never inherited as
        // authority from a reusable snapshot.
        state.tree_incumbent = f64::INFINITY;
        if state.objective_fixed {
            // The old incumbent may not be feasible for a new branch, or the
            // caller may resume this snapshot as an LP without an incumbent.
            // Drop only cost-dependent bucket fixings; graph restrictions and
            // dynamically strengthened relaxations remain in the solver.
            for oracle in &mut state.oracles {
                oracle.solver.restore_arcs();
            }
            state.objective_fixed = false;
            state.gap_pool_cutoff = None;
            warm.bound = f64::NEG_INFINITY;
            warm.numerical_bound = f64::NEG_INFINITY;
            warm.certified_bound = f64::NEG_INFINITY;
            warm.stabilization = None;
            warm.clear_proximal();
        }
    }

    /// Actual branch depth; resumes and row additions preserve this value.
    pub fn node_depth(&self) -> usize {
        self.state.node_depth
    }

    /// Start a new tree-node or trial evaluation with its original ordinary
    /// artificial costs. Same-node resumes and generic CG continuation do not
    /// call this method. Known separated-row artificials use 1.2 times their
    /// retained creation cost; columns without creation metadata stay unchanged.
    fn reset_evaluation_artificials(&mut self) -> Result<()> {
        let cost = self.state.ordinary_artificial_cost;
        let separated: HashSet<_> = self
            .warm
            .cut_artificials
            .iter()
            .map(|&(_, column)| column)
            .collect();
        let mut changed = false;
        for &column in &self.warm.artificials {
            let cost = if separated.contains(&column) {
                let Some(base) = self.state.cut_artificial_bases.get(&column) else {
                    continue;
                };
                let setup_cost = 1.2 * base;
                if !setup_cost.is_finite() || setup_cost < 0. {
                    return Err(invalid("retained cut artificial setup cost"));
                }
                setup_cost
            } else {
                cost
            };
            let previous = *self
                .master
                .costs
                .get(column)
                .ok_or_else(|| invalid("retained ordinary artificial column"))?;
            if previous != cost {
                self.master.set_cost(column, cost)?;
                changed = true;
            }
        }
        if changed {
            // The old bound still applies to the zero-artificial original
            // domain, but it cannot certify convergence of this cheaper LP.
            // Preserve only its selected proof channel as a tree floor.
            self.state.tree_bound_floor = self.state.tree_bound_floor.max(self.warm.bound);
            self.warm.bound = f64::NEG_INFINITY;
            self.warm.numerical_bound = f64::NEG_INFINITY;
            self.warm.certified_bound = f64::NEG_INFINITY;
            self.warm.stabilization = None;
            self.warm.clear_proximal();
        }
        Ok(())
    }

    /// Resume this node with a new time/iteration budget and no external registry.
    pub fn solve(&self, mut options: Options) -> Result<Output<D>> {
        let deadline = self.resume_deadline(&mut options)?;
        self.fork()?.solve_forked_at(options, deadline)
    }

    /// Consume an independent node fork already prepared by a tree worker or
    /// strong-branching trial. Its owner has performed the normal fork reset;
    /// copying the LP, graph and warm column pool again would be redundant.
    pub(super) fn solve_forked_until(
        self,
        mut options: Options,
        deadline: Instant,
    ) -> Result<Output<D>> {
        let deadline = self.resume_deadline(&mut options)?.min(deadline);
        options.cg.time_limit = deadline.saturating_duration_since(Instant::now());
        self.solve_forked_at(options, deadline)
    }

    fn resume_deadline(&self, options: &mut Options) -> Result<Instant> {
        validate_options(options)?;
        if !options.synchronized_services.is_empty() {
            if options.synchronized_services
                != self
                    .state
                    .synchronized_services
                    .iter()
                    .map(|s| s.definition.clone())
                    .collect::<Vec<_>>()
            {
                return Err(invalid(
                    "snapshot synchronization definitions cannot be changed",
                ));
            }
            options.synchronized_services.clear();
        }
        Instant::now()
            .checked_add(options.cg.time_limit)
            .ok_or_else(|| invalid("network time limit"))
    }

    fn solve_forked_at(mut self, mut options: Options, deadline: Instant) -> Result<Output<D>> {
        // A retained tree floor belongs to the snapshot's selected proof
        // channel. In particular, a numerical floor is not a certificate.
        if self.warm.bound_mode != options.cg.bound_mode {
            self.state.tree_bound_floor = f64::NEG_INFINITY;
        }
        for oracle in &mut self.state.oracles {
            oracle.solver.restore_node_state()?;
        }
        self.state.deadline = deadline;
        options.cg.warm_start = Some(self.warm.into_owned());
        run(self.master, self.state, options)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/master/model/curvature_lifecycle_tests.rs"]
mod curvature_tests;

#[cfg(test)]
#[path = "../../../tests/unit/master/model/artificial_lifecycle_tests.rs"]
mod artificial_tests;

#[cfg(test)]
#[path = "../../../tests/unit/master/model/appended_row_tests.rs"]
mod appended_row_tests;
