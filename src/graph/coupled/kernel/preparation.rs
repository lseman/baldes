//! Resource preparation, preprocessing diagnostics, and objective configuration.
use super::*;

impl CoupledKernel {
    pub(crate) fn backward_pricing(&self) -> bool {
        self.bellman_pricing() && self.plugins[0].0.backward_pricing()
    }
    pub(crate) fn bellman_pricing(&self) -> bool {
        self.cost_scale == 1.
            && self.pricing_activities.is_empty()
            && self.plugins.len() == 1
            && self.definitions.len() == 1
            && self.objective_coefficients[0] == 1.
            && self.plugins[0].0.staged_pricing()
    }
    pub(crate) fn scalar_pricing_charges(&self) -> Option<Vec<f64>> {
        if !self.bellman_pricing() {
            return None;
        }
        self.plugins[0].0.scalar_pricing_charges()
    }
    pub(crate) fn plugin_pricing_minimum(
        &self,
        costs: &[f64],
        work: &mut usize,
        deadline: std::time::Instant,
    ) -> Option<f64> {
        if !self.bellman_pricing() || self.objective_coefficients[0] != 1. {
            return None;
        }
        let before = *work;
        let result = self.plugins[0]
            .0
            .certify_pricing_minimum(costs, work, deadline);
        if *work > before {
            *work = before;
            return None;
        }
        result.filter(|v| v.is_finite() && std::time::Instant::now() < deadline)
    }
    pub(super) fn refresh_bounds<const D: usize>(&mut self, graph: &Graph<D>) {
        self.optimization =
            PreparedBounds::new(graph, &self.definitions, &self.slots, &self.initial);
        self.route_domains = bounds::RouteDomains::prepare(
            graph,
            &self.transitions,
            &self.optimization.numeric,
            &self.initial,
        )
        .into();
        self.numeric_cost_order =
            dominance::NumericCostOrder::new(&self.definitions, &self.slots, self.initial.len())
                .with_horizon(self.optimization.continuation_hops, &self.definitions)
                .with_graph_context(graph, &self.definitions);
        for activity in std::sync::Arc::make_mut(&mut self.pricing_activities) {
            activity.refresh_bounds(graph);
        }
        self.identity = std::sync::Arc::new(());
    }

    pub(crate) fn prepare<const D: usize>(
        g: &Graph<D>,
        definitions: &[CoupledResource],
    ) -> Result<Self> {
        Self::prepare_scaled(g, definitions.into(), 1.)
    }

    pub(super) fn prepare_scaled<const D: usize>(
        g: &Graph<D>,
        resources: std::borrow::Cow<'_, [CoupledResource]>,
        cost_scale: f64,
    ) -> Result<Self> {
        let definitions = resources.as_ref();
        let paired = definitions
            .iter()
            .filter(|resource| matches!(resource, CoupledResource::PairedFront { .. }))
            .count();
        if paired > 1 {
            return Err(invalid("only one paired resource program is supported; two or more base/dependent resources are defined"));
        }
        if paired == 1 && definitions.len() != 1 {
            return Err(invalid("unsupported paired resource combination: a paired program can only combine with standard graph resources; additional coupled resources are not supported"));
        }
        let mut initial = Vec::new();
        let mut slots = Vec::new();
        for (i, r) in definitions.iter().enumerate() {
            r.validate(g, i, definitions)?;
            match r {
                CoupledResource::CustomResource { .. } => {
                    slots.push(Some(initial.len()));
                    initial.push(0.);
                }
                CoupledResource::CumulativeCost { initial: x, .. }
                | CoupledResource::Dependent { initial: x, .. }
                | CoupledResource::PiecewiseLinearDependent { initial: x, .. }
                | CoupledResource::PiecewiseLinearResource { initial: x, .. }
                | CoupledResource::EncodedPiecewiseLinearResource { initial: x, .. }
                | CoupledResource::EncodedPiecewiseLinearDependent { initial: x, .. } => {
                    slots.push(Some(initial.len()));
                    initial.push(*x);
                }
                _ => slots.push(None),
            }
        }
        let optimization = PreparedBounds::new(g, definitions, &slots, &initial);
        let numeric_cost_order =
            dominance::NumericCostOrder::new(definitions, &slots, initial.len())
                .with_horizon(optimization.continuation_hops, definitions)
                .with_graph_context(g, definitions);
        let objective_coefficients: std::sync::Arc<[f64]> = vec![1.; definitions.len()].into();
        let transitions = PreparedTransitions::new(
            definitions,
            &slots,
            initial.len(),
            g.arcs.len(),
            cost_scale,
            &objective_coefficients,
        );
        let route_domains =
            bounds::RouteDomains::prepare(g, &transitions, &optimization.numeric, &initial);
        let front_indices: Vec<_> = definitions
            .iter()
            .enumerate()
            .filter_map(|(i, r)| matches!(r, CoupledResource::IntervalCost { .. }).then_some(i))
            .collect();
        let slope_indices: Vec<_> = definitions
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                matches!(r, CoupledResource::SlopeIntervalCost { .. }).then_some(i)
            })
            .collect();
        let slope_roots = slope_indices
            .iter()
            .map(|&i| {
                let CoupledResource::SlopeIntervalCost { initial, .. } = &definitions[i] else {
                    unreachable!()
                };
                descriptor::SlopeFront::zero(initial.lower, initial.upper)
                    .map(|front| slope_interval::SlopeLabel::root(&front, true))
                    .map_err(|error| invalid(error.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        let slope_charges = slope_indices
            .iter()
            .map(|&i| {
                let CoupledResource::SlopeIntervalCost { functions, .. } = &definitions[i] else {
                    unreachable!()
                };
                functions
                    .iter()
                    .map(slope_interval::PreparedSlopeCharge::new)
                    .collect::<Result<Vec<_>>>()
                    .map(std::sync::Arc::<[slope_interval::PreparedSlopeCharge]>::from)
            })
            .collect::<Result<Vec<_>>>()?;
        let slope_dominance = slope_indices
            .iter()
            .map(|&i| slope_interval::PreparedSlopeDominance::new(&definitions[i]))
            .collect();
        let frozen = front::PreparedFrozen::new(g, definitions, &front_indices);
        let slope_paired = definitions
            .iter()
            .filter_map(|resource| match resource {
                CoupledResource::PairedFront { mode } => {
                    Some(slope_paired::PreparedSlopePaired::new(g.arcs.len(), *mode))
                }
                _ => None,
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            reversal_union: definitions.iter().any(|resource| match resource {
                CoupledResource::SimultaneousPickupDelivery {
                    deliveries,
                    pickups,
                    ..
                } => {
                    deliveries.iter().zip(pickups).any(|(d, p)| p > d)
                        && deliveries.iter().zip(pickups).any(|(d, p)| p < d)
                }
                _ => false,
            }),
            identity: std::sync::Arc::new(()),
            machine_identity: std::sync::Arc::new(()),
            custom_indices: definitions
                .iter()
                .enumerate()
                .filter_map(|(index, resource)| {
                    matches!(resource, CoupledResource::CustomResource { .. }).then_some(index)
                })
                .collect(),
            slots,
            initial,
            cost_scale,
            objective_coefficients,
            paired_associated_cost: None,
            paired_owner_registration_bounds: Default::default(),
            weighted_objective: false,
            pricing_adjustments: Default::default(),
            pricing_activities: Default::default(),
            front_program_domain: definitions
                .iter()
                .any(|definition| matches!(definition, CoupledResource::PairedFront { .. })),
            frozen,
            plugins: definitions
                .iter()
                .filter_map(|r| match r {
                    CoupledResource::Plugin(plugin) => Some(plugin.clone()),
                    _ => None,
                })
                .collect(),
            front_bucket_policy: Default::default(),
            selection_initial: definitions
                .iter()
                .filter_map(|r| match r {
                    CoupledResource::Selection {
                        initial, vertices, ..
                    } => Some(initial & vertices.get(g.source).copied().unwrap_or(u64::MAX)),
                    _ => None,
                })
                .collect(),
            selection_memory: definitions
                .iter()
                .filter_map(|r| match r {
                    CoupledResource::Selection {
                        initial,
                        vertices,
                        relaxed,
                        ..
                    } => Some((*relaxed || !vertices.is_empty()).then(|| {
                        selection::PreparedSelection::new(
                            g.vertices.len(),
                            vertices,
                            *initial,
                            *relaxed,
                        )
                    })),
                    _ => None,
                })
                .collect(),
            load_capacities: definitions
                .iter()
                .filter_map(|r| match r {
                    CoupledResource::SimultaneousPickupDelivery {
                        capacity,
                        tolerance,
                        ..
                    } => Some(capacity + tolerance),
                    _ => None,
                })
                .collect(),
            load_tolerances: definitions
                .iter()
                .filter_map(|r| match r {
                    CoupledResource::SimultaneousPickupDelivery { tolerance, .. } => {
                        Some(*tolerance)
                    }
                    _ => None,
                })
                .collect(),
            budgeted: budgeted::PreparedBudgeted::prepare(g, definitions),
            front_indices,
            slope_indices,
            slope_roots,
            slope_charges,
            slope_dominance,
            slope_paired,
            cost_resource: definitions.iter().any(|r| {
                matches!(
                    r,
                    CoupledResource::CumulativeCost { .. }
                        | CoupledResource::CustomResource { .. }
                        | CoupledResource::IntervalCost { .. }
                        | CoupledResource::SlopeIntervalCost { .. }
                        | CoupledResource::PiecewiseLinearCost { .. }
                        | CoupledResource::EncodedPiecewiseLinearCost { .. }
                        | CoupledResource::PairedFront {
                            mode: PairedResourceMode::CostUnbounded
                                | PairedResourceMode::CostBounded,
                            ..
                        }
                ) || matches!(r, CoupledResource::Plugin(p) if p.0.has_costs())
            }),
            arc_count: g.arcs.len(),
            optimization,
            numeric_cost_order,
            transitions,
            route_domains: route_domains.into(),
            definitions: resources.into_owned().into(),
        })
    }
    /// Configure optional borrowed paired-front indexing views. Zero disables
    /// subdivision; no label, path, or objective is split or renormalized.
    pub fn configure_paired_front_views(
        &mut self,
        pieces_per_view: usize,
        max_views: usize,
    ) -> Result<()> {
        self.front_bucket_policy = match (
            std::num::NonZeroUsize::new(pieces_per_view),
            std::num::NonZeroUsize::new(max_views),
        ) {
            (Some(pieces_per_view), Some(max_views)) => {
                slope_paired::FrontBucketPolicy::PieceGroups {
                    pieces_per_view,
                    max_views,
                }
            }
            (None, None) => slope_paired::FrontBucketPolicy::Disabled,
            _ => {
                return Err(invalid(
                    "paired view width and budget must both be positive, or both zero",
                ))
            }
        };
        Ok(())
    }
    /// Conservative complete-route preprocessing diagnostics. A work-limit
    /// stop leaves safe, potentially loose domains and does not prove failure.
    pub fn preprocessing(&self) -> CoupledPreprocessing {
        CoupledPreprocessing {
            passes: self.route_domains.passes,
            converged: self.route_domains.converged,
            arcs: self.arc_count,
            usable_arcs: self
                .route_domains
                .possible
                .iter()
                .filter(|&&possible| possible)
                .count(),
        }
    }
    /// Whether preprocessing retained this physical arc for a complete route.
    /// True is a necessary condition, not a feasibility certificate.
    pub fn route_arc_possible(&self, arc: usize) -> Result<bool> {
        self.route_domains
            .possible
            .get(arc)
            .copied()
            .ok_or_else(|| invalid("unknown coupled resource arc"))
    }
    pub(crate) fn cache_identity(&self) -> &std::sync::Arc<()> {
        &self.identity
    }
    pub(crate) fn machine_identity(&self) -> &std::sync::Arc<()> {
        &self.machine_identity
    }
    pub fn definitions(&self) -> &[CoupledResource] {
        &self.definitions
    }
    pub(crate) fn validate_for<const D: usize>(&self, g: &Graph<D>) -> Result<()> {
        for (index, definition) in self.definitions.iter().enumerate() {
            definition.validate(g, index, &self.definitions)?;
        }
        if self.front_program_domain
            && self
                .slope_paired
                .iter()
                .any(|paired| !paired.machine_program_inputs_complete())
        {
            return Err(invalid(
                "paired machine pricing requires both prepared root and arc inputs",
            ));
        }
        if self
            .slope_paired
            .iter()
            .any(|paired| !paired.waiting_windows_match_inputs())
        {
            return Err(invalid(
                "paired waiting windows differ from the installed front program",
            ));
        }
        let optimization = PreparedBounds::new(g, &self.definitions, &self.slots, &self.initial);
        if self.arc_count != g.arcs.len()
            || self.optimization != optimization
            || !self.route_domains.matches(g)
            || self
                .slope_paired
                .iter()
                .any(|paired| !paired.machine_topology_matches(g))
        {
            return Err(invalid("reinstall coupled resources or machine inputs after changing elementarity or physical graph topology"));
        }
        Ok(())
    }
    pub fn has_costs(&self) -> bool {
        (self.cost_scale != 0. && self.cost_resource)
            || self.pricing_activities.iter().any(CoupledKernel::has_costs)
    }
    /// Whether a raw resource selects the native machine-front contract.
    ///
    /// Native raw costs use their ordered binary64 front contract, including
    /// alignment and slope merges. Default feasibility still requires an
    /// independent original source-domain proof. Only the explicit graph
    /// machine-domain model choice also defines feasibility by that program.
    /// Neither scope asserts an exact-real control optimum. Values combine with
    /// other resource charges using outward aggregate bounds; this flag does
    /// not make a rounded global objective an exact MIP coefficient.
    pub fn has_machine_front_contracts(&self) -> bool {
        self.definitions.iter().any(|definition| {
            matches!(
                definition,
                CoupledResource::SlopeIntervalCost {
                    policy: FrontOperationPolicy::FrontAlgebra,
                    ..
                } | CoupledResource::PairedFront { .. }
            )
        })
    }
    /// The explicit model choice used for native raw resource feasibility.
    pub fn front_program_domain(&self) -> bool {
        self.front_program_domain
    }
    /// Whether any objective is defined by a computed raw machine front.
    /// Source-control abstract objective bounds cannot be substituted for these
    /// costs, even when default raw feasibility has a separate source witness.
    pub fn has_machine_cost_contracts(&self) -> bool {
        self.definitions.iter().any(|definition| match definition {
            CoupledResource::SlopeIntervalCost { .. } => true,
            CoupledResource::PairedFront { mode, .. } => {
                self.front_program_domain && *mode != PairedResourceMode::Feasibility
            }
            _ => false,
        })
    }
    #[cfg(any(feature = "clp", test))]
    pub(crate) fn suppress_costs(&mut self) {
        self.identity = std::sync::Arc::new(());
        self.cost_scale = 0.;
        self.pricing_adjustments = Default::default();
        self.pricing_activities = Default::default();
        self.transitions.suppress_costs(self.initial.len());
    }
}

impl<const D: usize> Graph<D> {
    pub(crate) fn with_pricing_plugins(
        &self,
        threshold: f64,
        deadline: std::time::Instant,
    ) -> Option<Self> {
        let original = self.coupled_kernel()?;
        if !original.bellman_pricing() {
            return None;
        }
        let costs: Vec<_> = self.arcs.iter().map(|a| a.reduced_cost).collect();
        let plugin = original.plugins[0]
            .0
            .prepare_pricing(&costs, threshold, deadline)?;
        let mut graph = self.clone();
        let kernel = graph.edit().coupled.as_mut()?;
        kernel.plugins[0] = plugin;
        kernel.identity = std::sync::Arc::new(());
        Some(graph)
    }
    pub(crate) fn refresh_coupled_bounds(&mut self) -> Result<()> {
        if self
            .coupled_kernel()
            .is_some_and(|kernel| !kernel.route_domains.matches(self))
        {
            return Err(invalid(
                "reinstall coupled resources after changing physical graph topology",
            ));
        }
        if let Some(mut kernel) = self.edit().coupled.take() {
            kernel.refresh_bounds(self);
            self.edit().coupled = Some(kernel);
        }
        Ok(())
    }
}
