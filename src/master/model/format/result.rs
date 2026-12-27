//! Serialize root, tree and enumerated MIP solutions with their proof channels.
use super::*;

#[derive(Debug, Serialize)]
pub struct RouteResult {
    pub coupled_values: Vec<(usize, f64)>,
    pub network: i32,
    /// Stable registry index for fix_route; absent on fixed/tree witnesses.
    pub route_index: Option<usize>,
    pub value: f64,
    pub cost: f64,
    pub nodes: Vec<i32>,
    pub arcs: Vec<i32>,
    pub resources: Vec<f64>,
    pub resource_profile: Vec<Vec<f64>>,
}
impl RouteResult {
    fn fixed(routes: &[FixedRoute]) -> Vec<Self> {
        routes
            .iter()
            .map(|fixed| Self::new(&fixed.route, fixed.quantity, None))
            .collect()
    }

    fn new(route: &NetworkRoute, value: f64, index: Option<usize>) -> Self {
        Self {
            coupled_values: route.route.coupled_values.clone(),
            network: route.network,
            route_index: index,
            value,
            cost: route.route.original_cost,
            nodes: route.route.nodes.clone(),
            arcs: route.route.arcs.clone(),
            resources: route.route.resources.clone(),
            resource_profile: route.route.resource_profile.clone(),
        }
    }
}
#[derive(Debug, Serialize)]
pub struct OriginalVariableResult {
    pub network: i32,
    pub id: i32,
    pub lower: f64,
    pub upper: f64,
}
/// One phase-I feasibility recovery round of a root or node solve.
#[derive(Debug, Serialize)]
pub struct FeasibilityResult {
    pub status: &'static str,
    pub iterations: usize,
    pub pricing_calls: usize,
    pub simplex_iterations: usize,
    pub ipm_iterations: usize,
    pub seconds: f64,
    pub artificial_activity: Option<f64>,
    /// A bound on artificial activity, never an original-objective bound.
    pub lower_bound: Option<f64>,
    pub certified_infeasible: bool,
}
impl FeasibilityResult {
    fn new(report: &cg::FeasibilityReport) -> Self {
        Self {
            status: report.status.as_str(),
            iterations: report.iterations,
            pricing_calls: report.pricing_calls,
            simplex_iterations: report.simplex_iterations,
            ipm_iterations: report.ipm_iterations,
            seconds: report.seconds,
            artificial_activity: report.artificial_activity.and_then(finite),
            lower_bound: report.lower_bound.and_then(finite),
            certified_infeasible: report.certified_infeasible,
        }
    }
}
#[derive(Debug, Serialize)]
pub struct SolveResult {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub original_variables: Vec<OriginalVariableResult>,
    pub mode: &'static str,
    pub status: String,
    pub bound_mode: String,
    pub lp: Option<f64>,
    pub bound: Option<f64>,
    pub numerical_bound: Option<f64>,
    pub certified_bound: Option<f64>,
    pub incumbent: Option<f64>,
    pub routes: Vec<RouteResult>,
    pub fixed_routes: Vec<RouteResult>,
    pub duals: Vec<f64>,
    pub iterations: usize,
    pub pricing_calls: usize,
    pub oracle_calls: Vec<(i32, usize)>,
    pub nodes: usize,
    pub tree_processed_nodes: usize,
    pub parallel_batches: usize,
    pub open_nodes: usize,
    pub seconds: f64,
    pub enumeration_reports: Vec<EnumerationReport>,
    pub enumerated_mip_calls: usize,
    pub enumerated_mip_nodes: usize,
    pub enumerated_mip_failures: usize,
    pub diving_nodes: usize,
    pub greedy_nodes: usize,
    pub strong_branching_trials: usize,
    pub mapped_history_ranked: usize,
    pub mapped_branch_evaluations: Vec<MappedBranchEvaluation>,
    /// Automatically separated cut rows and rounds (root solves only).
    pub cuts: usize,
    pub cut_rounds: usize,
    pub lp_before_cuts: Option<f64>,
    /// Phase-I recovery rounds (root solves that needed one).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub feasibility: Vec<FeasibilityResult>,
}
fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}
impl SolveResult {
    /// Original activities at a root LP point or an available integer witness.
    pub fn with_original_variables(mut self, registry: &PricingVariableRegistry) -> Result<Self> {
        if self.mode != "root" && self.incumbent.is_none() {
            return Ok(self);
        }
        let columns = self
            .routes
            .iter()
            .chain(&self.fixed_routes)
            .map(|route| OriginalColumn {
                network: route.network,
                arcs: &route.arcs,
                coupled_values: Some(&route.coupled_values),
                quantity: route.value,
            });
        self.original_variables.clear();
        self.original_variables.reserve(registry.variables().len());
        registry.for_each_activity(columns, |variable, bounds| {
            self.original_variables.push(OriginalVariableResult {
                network: variable.network,
                id: variable.id,
                lower: bounds.lower,
                upper: bounds.upper,
            });
        })?;
        Ok(self)
    }

    pub fn root<const D: usize>(output: &Output<D>, seconds: f64) -> Self {
        Self {
            original_variables: vec![],
            mode: "root",
            status: format!("{:?}", output.master.status),
            bound_mode: output.master.bound_mode.as_str().into(),
            lp: finite(output.master.lp),
            bound: finite(output.master.bound),
            numerical_bound: finite(output.master.numerical_bound),
            certified_bound: finite(output.master.certified_bound),
            incumbent: None,
            routes: output
                .routes
                .iter()
                .zip(&output.values)
                .enumerate()
                .map(|(i, (route, &value))| RouteResult::new(route, value, Some(i)))
                .collect(),
            fixed_routes: RouteResult::fixed(&output.fixed_routes),
            duals: output.duals.clone(),
            iterations: output.master.iterations,
            pricing_calls: output.master.pricing_calls,
            oracle_calls: output.oracle_calls.clone(),
            nodes: 0,
            tree_processed_nodes: 0,
            parallel_batches: 0,
            open_nodes: 0,
            enumeration_reports: vec![output.snapshot.enumeration_report().clone()],
            enumerated_mip_calls: 0,
            enumerated_mip_nodes: 0,
            enumerated_mip_failures: 0,
            diving_nodes: 0,
            greedy_nodes: 0,
            strong_branching_trials: 0,
            mapped_history_ranked: 0,
            mapped_branch_evaluations: vec![],
            cuts: output.cuts,
            cut_rounds: output.master.cut_rounds,
            lp_before_cuts: finite(output.lp_before_cuts),
            feasibility: output
                .master
                .feasibility
                .iter()
                .map(FeasibilityResult::new)
                .collect(),
            seconds,
        }
    }
    pub fn tree(output: &ModelTreeOutput, seconds: f64) -> Self {
        Self {
            original_variables: vec![],
            mode: "tree",
            status: format!("{:?}", output.status),
            bound_mode: output.bound_mode.as_str().into(),
            lp: None,
            bound: finite(output.bound),
            // The tree tracks only its selected proof channel.
            numerical_bound: (output.bound_mode == cg::BoundMode::Numerical)
                .then(|| finite(output.bound))
                .flatten(),
            certified_bound: (output.bound_mode == cg::BoundMode::Certified)
                .then(|| finite(output.bound))
                .flatten(),
            incumbent: finite(output.incumbent),
            routes: RouteResult::fixed(&output.routes),
            fixed_routes: vec![],
            duals: vec![],
            iterations: output.iterations,
            pricing_calls: output.pricing_calls,
            oracle_calls: output.oracle_calls.clone(),
            nodes: output.nodes,
            tree_processed_nodes: output.processed_nodes,
            parallel_batches: output.parallel_batches,
            open_nodes: output.open_nodes,
            enumeration_reports: output.enumeration_reports.clone(),
            enumerated_mip_calls: output.enumerated_mip_calls,
            enumerated_mip_nodes: output.enumerated_mip_nodes,
            enumerated_mip_failures: output.enumerated_mip_failures,
            diving_nodes: output.diving_nodes,
            greedy_nodes: output.greedy_nodes,
            strong_branching_trials: output.strong_branching_trials,
            mapped_history_ranked: output.mapped_history_ranked,
            mapped_branch_evaluations: output.mapped_branch_evaluations.clone(),
            cuts: 0,
            cut_rounds: 0,
            lp_before_cuts: None,
            feasibility: vec![],
            seconds,
        }
    }
    pub fn mip(output: &EnumeratedMipOutput, report: &EnumerationReport, seconds: f64) -> Self {
        let proof = matches!(
            output.mip.status,
            crate::master::solvers::mip::MipStatus::Optimal
                | crate::master::solvers::mip::MipStatus::Infeasible
                | crate::master::solvers::mip::MipStatus::ObjectiveCutoff
        );
        Self {
            original_variables: vec![],
            mode: "mip",
            status: format!("{:?}", output.mip.status),
            bound_mode: "numerical".into(),
            lp: None,
            bound: finite(output.mip.bound),
            numerical_bound: finite(output.mip.bound),
            certified_bound: None,
            incumbent: output
                .mip
                .solution
                .as_ref()
                .and_then(|s| finite(s.objective)),
            routes: RouteResult::fixed(&output.route_values),
            fixed_routes: vec![],
            duals: vec![],
            iterations: 0,
            pricing_calls: 0,
            oracle_calls: vec![],
            nodes: output.mip.nodes,
            tree_processed_nodes: 0,
            parallel_batches: 0,
            open_nodes: usize::from(!proof),
            cuts: 0,
            cut_rounds: 0,
            lp_before_cuts: None,
            feasibility: vec![],
            seconds,
            enumeration_reports: vec![report.clone()],
            enumerated_mip_calls: 1,
            enumerated_mip_nodes: output.mip.nodes,
            enumerated_mip_failures: 0,
            diving_nodes: 0,
            greedy_nodes: 0,
            strong_branching_trials: 0,
            mapped_history_ranked: 0,
            mapped_branch_evaluations: vec![],
        }
    }
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| invalid(format!("network result JSON: {e}")))
    }
}
