//! Replay fixed routes, update residual capacities and install seed columns.
use super::*;

impl<const D: usize> NodeSnapshot<D> {
    /// Fix additional integer copies of a registered route. Every row (including
    /// cuts and branches), network multiplicity and objective offset is adjusted.
    pub fn fix_route(&self, route: usize, quantity: f64) -> Result<Self> {
        let route = self
            .state
            .routes
            .get(route)
            .ok_or_else(|| invalid("unknown fixed route"))?;
        if !valid_route_quantity(quantity, true) {
            return Err(invalid("fixed route quantity must be a positive integer"));
        }
        let capped = if let Some(universe) = &self.state.universe {
            let canonical = universe
                .iter()
                .copied()
                .find(|&tag| self.state.routes[tag].same_path_and_selection(route))
                .ok_or_else(|| invalid("fixed route absent from the active complete domain"))?;
            let upper = enumeration::route_upper(&self.state, canonical)
                .ok_or_else(|| invalid("fixed route cap"))?;
            if quantity > upper {
                return Err(invalid("fixed quantity exceeds remaining route cap"));
            }
            if upper.is_finite() {
                let remaining = -crate::core::rounding::add_down(quantity, -upper)
                    .ok_or_else(|| invalid("fixed route cap arithmetic"))?;
                Some((canonical, remaining.max(0.)))
            } else {
                None
            }
        } else {
            None
        };
        let mut node = self.fork()?;
        let oracle = node
            .state
            .oracles
            .iter_mut()
            .find(|o| o.network.id == route.network)
            .unwrap();
        if quantity > oracle.multiplicity_upper() {
            return Err(invalid("fixed route exceeds remaining multiplicity"));
        }
        if !integer_route_feasible(oracle, &route.route)? {
            return Err(invalid(
                "fixed route must be an original-feasible elementary path",
            ));
        }
        apply_fixed_contribution(
            oracle,
            &route.route,
            quantity,
            node.state.shared_offset,
            &mut node.state.rhs,
            &mut node.master.objective_offset,
        )?;
        if let Some(upper) = oracle.proved_multiplicity_upper {
            oracle.proved_multiplicity_upper = Some(
                crate::core::rounding::add_up(upper, -quantity)
                    .ok_or_else(|| invalid("fixed multiplicity proof arithmetic"))?
                    .max(0.),
            );
        }
        if let Some((tag, upper)) = capped {
            node.state.route_upper_bounds.insert(tag, upper);
            for (column, metadata) in node.warm.columns.iter().enumerate() {
                if metadata.as_ref().is_some_and(|m| m.tag == tag as i32)
                    && upper < node.master.upper[column]
                {
                    node.master.set_upper(column, upper)?;
                }
            }
        }
        node.master
            .set_rhs(&retirement::physical_rhs(&node.state))?;
        node.state.fixed_routes.push(FixedRoute {
            route: route.as_ref().clone(),
            quantity,
        });
        node.warm.stabilization = None;
        node.warm.clear_proximal();
        Ok(node)
    }
}

// Use the graph's exact-real resource replay rather than trusting the rounded
// resource profile returned by labeling.
pub(in crate::master::model) fn integer_route_feasible<const D: usize>(
    oracle: &Oracle<D>,
    route: &Route,
) -> Result<bool> {
    let problem = resource_groups::domain_graph(oracle)?;
    Ok(problem.exact_route_feasible(route).is_some()
        && ryan_foster::entries(oracle, route)?.is_empty()
        && resource_groups::entries(oracle, route)?
            .iter()
            .all(|&(_, a)| a == 0.)
        && oracle
            .solver
            .route_satisfies_relaxation(&route.nodes, &route.arcs)?)
}

/// Fixed reductions replay original contributions even when a later branch
/// contradicts the fixed schedule. That contradiction can prove infeasibility;
/// it must not be mistaken for an inexact arithmetic reduction.
pub(in crate::master::model) fn original_route_feasible<const D: usize>(
    oracle: &Oracle<D>,
    route: &Route,
) -> Result<bool> {
    let problem = oracle.network.graph.as_ref();
    Ok(problem.exact_route_feasible(route).is_some()
        && oracle
            .solver
            .route_relaxation()
            .accepts_without_branches(&route.nodes, &route.arcs)?)
}

/// Replay explicit fixed copies into a fresh model before preprocessing or pricing.
/// Only snapshot-owned, originally validated physical routes enter this path.
pub(in crate::master::model) fn install_fixed_routes<const D: usize>(
    master: &mut ClpMaster,
    state: &mut State<D>,
    fixed: &[FixedRoute],
) -> Result<()> {
    for fixed in fixed {
        let oracle = state
            .oracles
            .iter_mut()
            .find(|o| o.network.id == fixed.route.network)
            .ok_or_else(|| invalid("unknown fixed route network"))?;
        let q = fixed.quantity;
        if !valid_route_quantity(q, true)
            || q > oracle.network.multiplicity.upper
            || !integer_route_feasible(oracle, &fixed.route.route)?
        {
            return Err(invalid("invalid replayed fixed route"));
        }
        apply_fixed_contribution(
            oracle,
            &fixed.route.route,
            q,
            state.shared_offset,
            &mut state.rhs,
            &mut master.objective_offset,
        )?;
        state.fixed_routes.push(fixed.clone());
    }
    master.set_rhs(&retirement::physical_rhs(state))?;
    Ok(())
}

/// Transfer internally generated phase-I paths into a fresh objective master.
/// Identities are rebuilt and costs replayed from the original physical graph.
pub(in crate::master::model) fn install_seed_routes<const D: usize>(
    master: &mut ClpMaster,
    state: &mut State<D>,
    known: &mut Vec<cg::Column>,
    seeds: &[NetworkRoute],
) -> Result<()> {
    for seed in seeds {
        let oracle = state
            .oracles
            .iter()
            .find(|o| o.network.id == seed.network)
            .ok_or_else(|| invalid("unknown seed route network"))?;
        let identity = seed.route.identity();
        let key = (seed.network, identity.clone());
        if state.tags.contains_key(&key) {
            continue;
        }
        let coefficients = retirement::active_entries(state, oracle, &seed.route)?;
        let cost = original_costs::route_cost(oracle, &seed.route)?;
        if !cost.is_finite() {
            return Err(invalid("seed route cost overflow"));
        }
        let tag =
            i32::try_from(state.routes.len()).map_err(|_| invalid("network route tag overflow"))?;
        let mut route = seed.clone();
        route.route.original_cost = cost;
        route.route.cost = cost;
        let column = master.add_column(cost, &coefficients)?;
        debug_assert_eq!(column, known.len());
        known.push(cg::Column {
            cost,
            reduced_cost: 0.,
            entries: coefficients,
            acceptable: true,
            tag,
            identity: format!("{}:{identity}", seed.network),
        });
        Arc::make_mut(&mut state.tags).insert(key, tag);
        Arc::make_mut(&mut state.routes).push(Arc::new(route));
    }
    Ok(())
}

/// Apply one validated copy count. Snapshot-specific caps and proof bounds
/// stay with the caller because a fresh master has no inherited restrictions.
fn apply_fixed_contribution<const D: usize>(
    oracle: &mut Oracle<D>,
    route: &Route,
    quantity: f64,
    shared_offset: usize,
    rhs: &mut [f64],
    objective_offset: &mut f64,
) -> Result<()> {
    for (row, value) in entries(oracle, route, shared_offset)? {
        rhs[row] -= quantity * value;
    }
    *objective_offset += quantity * route.original_cost;
    if !objective_offset.is_finite() || rhs.iter().any(|v| !v.is_finite()) {
        return Err(invalid("fixed network contribution overflow"));
    }
    oracle.network.multiplicity.upper -= quantity;
    oracle.network.multiplicity.lower = (oracle.network.multiplicity.lower - quantity).max(0.);
    Ok(())
}
