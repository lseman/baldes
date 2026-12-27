//! Convert shared CLI and Python settings into solver options.
use super::*;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SolveOptions {
    pub tree: bool,
    /// Ordered registrations for every branching family and policy.
    pub branching_registrations: Vec<BranchingRegistration>,
    pub network_pricing_schedule: NetworkPricingSchedule,
    pub network_unpromising_limit: usize,
    /// Native promising-status visit budget (default one million).
    pub network_promising_limit: usize,
    pub network_tree_search: TreeSearchPolicy,
    pub network_strategy2_bound_rounding: IntegerBoundRounding,
    /// Primary frontier capacity before nodes use the overflow heap.
    pub network_open_node_limit: usize,
    pub network_scoring_gap_tolerance: f64,
    pub network_share_inactive_columns: bool,
    pub network_search_inactive_columns: bool,
    pub variable_boxes: Vec<VariableBox>,
    pub original_variable_boxes: Vec<OriginalVariableBound>,
    /// Diving primal heuristic (tree only); disabled when absent.
    pub diving: Option<crate::master::tree::DivingOptions>,
    /// Initial shifted-cost residual construction (tree only).
    pub greedy: bool,
    /// Random incumbent partial fixing and child diving (tree only).
    pub local_search: Option<crate::master::tree::LocalSearchOptions>,
    /// Restricted-master integer heuristic (tree only, highs feature).
    pub restricted_master_mip: Option<crate::master::model::tree_adapter::RestrictedMasterMip>,
    /// Absolute and relative node-closing gaps (native defaults 1e-6, 1e-9).
    pub absolute_gap: f64,
    pub relative_gap: f64,
    /// Round node bounds up for integer-valued objectives (validated).
    pub integer_objective: bool,
    /// Worker threads for concurrent node evaluation.
    pub tree_threads: usize,
    pub synchronized_services: Vec<SynchronizedService>,
    pub enumerate: bool,
    pub enumeration_route_limit: usize,
    pub enumeration_work_limit: usize,
    pub enumeration_stored_arc_limit: usize,
    pub enumeration_time_limit: f64,
    pub enumerated_mip: bool,
    pub mip_time_limit: f64,
    pub mip_node_limit: usize,
    pub mip_objective_cutoff: Option<f64>,
    pub time_limit: f64,
    pub max_iterations: usize,
    pub node_limit: usize,
    pub stabilize: bool,
    pub stabilization_max_tree_depth: i64,
    pub proximal: Option<crate::master::stabilization::ProximalParameters>,
    pub bound_mode: String,
    /// Direct effective ordinary/branch setup cost; defaults to 1,200,000.
    /// Explicit values are used as supplied, without another setup uplift.
    pub artificial_cost: f64,
    pub log_interval: Option<usize>,
    /// Initial bucket widths; an implicit paired base accepts one width.
    pub bucket_steps: Vec<f64>,
    pub pricing_options: BTreeMap<String, f64>,
}
impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            tree: false,
            branching_registrations: vec![],
            network_pricing_schedule: NetworkPricingSchedule::default(),
            network_unpromising_limit: 1,
            network_promising_limit: 1_000_000,
            network_tree_search: TreeSearchPolicy::default(),
            network_strategy2_bound_rounding: IntegerBoundRounding::default(),
            network_open_node_limit: 1000,
            network_scoring_gap_tolerance: 1e-6,
            network_share_inactive_columns: false,
            network_search_inactive_columns: false,
            variable_boxes: vec![],
            original_variable_boxes: vec![],
            restricted_master_mip: None,
            absolute_gap: 1e-6,
            relative_gap: 1e-9,
            integer_objective: false,
            tree_threads: 1,
            diving: None,
            greedy: false,
            local_search: None,
            synchronized_services: vec![],
            enumerate: false,
            enumeration_route_limit: 10000,
            enumeration_work_limit: 10000000,
            enumeration_stored_arc_limit: 1000000,
            enumeration_time_limit: 1.,
            enumerated_mip: false,
            mip_time_limit: 1.,
            mip_node_limit: 100000,
            mip_objective_cutoff: None,
            time_limit: 120.,
            max_iterations: 100000,
            node_limit: 10000,
            stabilize: true,
            stabilization_max_tree_depth: 10_000,
            proximal: None,
            bound_mode: "numerical".into(),
            artificial_cost: 1_200_000.,
            log_interval: None,
            bucket_steps: vec![],
            pricing_options: BTreeMap::new(),
        }
    }
}
impl SolveOptions {
    pub fn node_options_with_registry(
        &self,
        registry: &PricingVariableRegistry,
    ) -> Result<Options> {
        let mut unbound = self.clone();
        unbound.original_variable_boxes.clear();
        let mut node = unbound.node_options()?;
        registry.configure_pricing(&mut node);
        registry.configure_boxes(&mut node, &self.original_variable_boxes)?;
        Ok(node)
    }
    pub fn tree_options_with_registry(
        &self,
        registry: &PricingVariableRegistry,
    ) -> Result<ModelTreeOptions> {
        if !self.tree && !self.branching_registrations.is_empty() {
            return Err(invalid("branching registrations require tree=true"));
        }
        let mut unbound = self.clone();
        unbound.original_variable_boxes.clear();
        unbound.branching_registrations.clear();
        let mut tree = unbound.tree_options()?;
        tree.branching_registry
            .register_batch_with_pricing(registry, self.branching_registrations.iter().cloned())?;
        registry.configure_tree(&mut tree)?;
        registry.configure_boxes(&mut tree.node, &self.original_variable_boxes)?;
        Ok(tree)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|e| invalid(format!("network options JSON: {e}")))
    }
    pub fn node_options(&self) -> Result<Options> {
        if !self.tree && !self.branching_registrations.is_empty() {
            return Err(invalid("branching registrations require tree=true"));
        }
        if !self.original_variable_boxes.is_empty() {
            return Err(invalid(
                "original-variable boxes require a pricing-variable registry",
            ));
        }
        if self.diving.is_some() && !self.tree {
            return Err(invalid("diving requires tree=true"));
        }
        if self.greedy && !self.tree {
            return Err(invalid("greedy requires tree=true"));
        }
        if self.local_search.is_some() && !self.tree {
            return Err(invalid("local_search requires tree=true"));
        }
        if self.network_share_inactive_columns && !self.tree {
            return Err(invalid("network_share_inactive_columns requires tree=true"));
        }
        let mut options = Options {
            search_inactive_columns: self.network_search_inactive_columns,
            variable_boxes: self.variable_boxes.clone(),
            network_pricing_schedule: self.network_pricing_schedule,
            network_unpromising_limit: self.network_unpromising_limit,
            network_promising_limit: self.network_promising_limit,
            ..Default::default()
        };
        options.cg.proximal = self.proximal.clone();
        options.synchronized_services = self.synchronized_services.clone();
        if self.enumerated_mip && (!self.tree || !cfg!(feature = "highs")) {
            return Err(invalid(
                "enumerated MIP requires tree=True and the highs feature",
            ));
        }
        if let Some(cutoff) = self.mip_objective_cutoff {
            if !cutoff.is_finite() || !self.enumerated_mip {
                return Err(invalid(
                    "mip_objective_cutoff must be finite and requires enumerated MIP",
                ));
            }
        }
        let enumeration_time = Duration::try_from_secs_f64(self.enumeration_time_limit)
            .map_err(|_| invalid("enumeration_time_limit must be finite and nonnegative"))?;
        Duration::try_from_secs_f64(self.mip_time_limit)
            .map_err(|_| invalid("mip_time_limit must be finite and nonnegative"))?;
        if self.enumerate || self.enumerated_mip {
            options.enumeration = Some(EnumerationOptions {
                max_routes: self.enumeration_route_limit,
                max_work: self.enumeration_work_limit,
                max_stored_arcs: self.enumeration_stored_arc_limit,
                time_limit: enumeration_time,
            });
        }
        options.cg.time_limit = Duration::try_from_secs_f64(self.time_limit)
            .map_err(|_| invalid("time_limit must be finite and nonnegative"))?;
        options.cg.max_iterations = self.max_iterations;
        options.cg.stabilize = self.stabilize;
        options.cg.stabilization_max_tree_depth = self.stabilization_max_tree_depth;
        options.cg.bound_mode = cg::BoundMode::parse(&self.bound_mode)?;
        options.cg.artificial_cost = self.artificial_cost;
        options.cg.log_interval = self.log_interval;
        options.bucket_steps = self.bucket_steps.clone();
        if self.max_iterations == 0 || self.log_interval == Some(0) {
            return Err(invalid("iteration and log limits must be positive"));
        }
        if self.pricing_options.values().any(|v| !v.is_finite()) {
            return Err(invalid("pricing option values must be finite"));
        }
        options.pricing_options = self
            .pricing_options
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        validate_options(&options)?;
        Ok(options)
    }
    pub fn tree_options(&self) -> Result<ModelTreeOptions> {
        if self.branching_registrations.iter().any(|registration| {
            matches!(
                registration,
                BranchingRegistration::Expression(_) | BranchingRegistration::AggregateVariable(_)
            )
        }) {
            return Err(invalid(
                "original-variable branching requires a pricing-variable registry",
            ));
        }
        let node = self.node_options()?;
        let mut options = ModelTreeOptions {
            tree_search: self.network_tree_search,
            strategy2_bound_rounding: self.network_strategy2_bound_rounding,
            open_node_limit: self.network_open_node_limit,
            scoring_gap_tolerance: self.network_scoring_gap_tolerance,
            share_inactive_columns: self.network_share_inactive_columns,
            diving: self.diving.clone(),
            greedy: self.greedy,
            local_search: self.local_search.clone(),
            restricted_master_mip: self.restricted_master_mip.clone(),
            absolute_gap: self.absolute_gap,
            relative_gap: self.relative_gap,
            integer_objective: self.integer_objective,
            threads: self.tree_threads,
            time_limit: node.cg.time_limit,
            node,
            node_limit: self.node_limit,
            enumerated_mip: if self.enumerated_mip {
                Some(crate::master::solvers::mip::MipOptions {
                    time_limit: Duration::try_from_secs_f64(self.mip_time_limit)
                        .map_err(|_| invalid("MIP time limit"))?,
                    node_limit: self.mip_node_limit,
                    objective_cutoff: self.mip_objective_cutoff.unwrap_or(f64::INFINITY),
                    deluxing: None,
                })
            } else {
                None
            },
            ..ModelTreeOptions::default()
        };
        options
            .branching_registry
            .register_batch(self.branching_registrations.iter().cloned())?;
        Ok(options)
    }
}
