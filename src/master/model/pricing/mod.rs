//! Maps master duals to network costs, collects generated columns and checks bound admission.
type PricedRoute = (f64, Vec<(usize, f64)>, Route);

use super::*;

mod admission;
mod duals;

#[cfg(test)]
use admission::*;

impl<const D: usize> State<D> {
    pub(super) fn price(&mut self, phase: usize, duals: &[f64]) -> Result<cg::Answer> {
        for &(network, resource, bounds) in &self.preprocessing.paired_owner_bounds {
            if self
                .oracles
                .iter()
                .find(|oracle| oracle.network.id == network)
                .is_some_and(|oracle| oracle.multiplicity_upper() == 0.)
            {
                continue;
            }
            if crate::graph::coupled::CoupledKernel::owner_registration_bound_is_unsupported([
                bounds.lower,
                bounds.upper,
            ]) {
                return Err(invalid(format!("non-zero lower bounds on variables associated to arcs are not supported (network {network}, paired resource {resource}, propagated owner bounds [{}, {}])", bounds.lower, bounds.upper)));
            }
        }
        // Explicit registration bounds remain relevant when propagation was
        // disabled or stopped before it could publish an owner coordinate.
        for oracle in &self.oracles {
            if oracle.multiplicity_upper() == 0. {
                continue;
            }
            if let Some(kernel) = oracle.network.graph.coupled_kernel() {
                for &(resource, bounds) in kernel.paired_owner_registration_bounds() {
                    if self
                        .preprocessing
                        .paired_owner_bounds
                        .iter()
                        .any(|&(network, index, _)| {
                            network == oracle.network.id && index == resource
                        })
                    {
                        continue;
                    }
                    if crate::graph::coupled::CoupledKernel::owner_registration_bound_is_unsupported(
                        bounds,
                    ) {
                        return Err(invalid(format!("non-zero lower bounds on variables associated to arcs are not supported (network {}, paired resource {resource}, input owner bounds {:?})", oracle.network.id, bounds)));
                    }
                }
            }
        }
        self.correction = None;
        self.gradient = None;
        self.scheduler.complete = false;
        let mut projected = std::mem::take(&mut self.pricing_duals);
        let duals = if self.retired_rows.is_empty() {
            duals
        } else {
            projected.clear();
            projected.extend_from_slice(duals);
            for &row in &self.retired_rows {
                if let Some(value) = projected.get_mut(row) {
                    *value = 0.;
                }
            }
            &projected
        };
        let mut rhs = std::mem::take(&mut self.pricing_rhs);
        rhs.clone_from(&self.rhs);
        for &row in &self.retired_rows {
            rhs[row] = 0.;
        }
        let context = crate::master::pricing::Context {
            phase,
            duals,
            rhs: &rhs,
            deadline: Some(self.deadline),
            admission: self.box_pricing_admission,
            master: self.pricing_master,
            gap: self.pricing_gap,
        };
        let tolerance = self.scheduler.tolerance;
        let fresh = self.scheduler.fresh();
        let mut scheduler = std::mem::replace(&mut self.scheduler, fresh);
        let result = crate::master::pricing::price(
            &mut NetworkPricingAdapter {
                state: self,
                tolerance,
            },
            &mut scheduler,
            context,
        );
        self.scheduler = scheduler;
        let unpriced = result.is_ok() && self.has_unpriced_paired_terms(duals);
        self.pricing_duals = projected;
        self.pricing_rhs = rhs;
        let mut batch = result?;
        if unpriced {
            // The raw operator completed, but its unit-charge minimum is not
            // a lower bound for the associated owner expression. Keep the raw
            // completion signal (also used to request explicit enumeration)
            // without publishing a numerical or certified owner bound.
            batch.correction = None;
            batch.gradient = None;
        }
        self.correction = batch.correction;
        self.gradient = batch.gradient;
        Ok(batch.answer)
    }
}

/// Adapter calls receive the round's already-projected physical duals.
pub(super) struct NetworkPricingAdapter<'a, const D: usize> {
    pub(super) state: &'a mut State<D>,
    pub(super) tolerance: f64,
}

impl<const D: usize> crate::master::pricing::Networks<D> for NetworkPricingAdapter<'_, D> {
    fn accepts_partial_columns(&self, index: usize) -> bool {
        self.state.oracles[index]
            .network
            .graph
            .coupled_kernel()
            .is_some_and(|k| k.bellman_pricing())
    }
    fn partial_minimum(&self, index: usize) -> Option<f64> {
        self.state.oracles[index].solver.staged_minimum
    }
    fn active(&self) -> Vec<usize> {
        self.state
            .oracles
            .iter()
            .enumerate()
            .filter_map(|(p, o)| (o.multiplicity_upper() != 0.).then_some(p))
            .collect()
    }
    fn prepare(
        &mut self,
        index: usize,
        phase: usize,
        duals: &[f64],
        admission: bool,
    ) -> Result<crate::master::pricing::Request> {
        use crate::master::pricing::{Envelopes, Request};
        let oracle = &mut self.state.oracles[index];
        if oracle
            .network
            .graph
            .coupled_kernel()
            .is_some_and(|k| k.bellman_pricing())
        {
            oracle.solver.heuristic_seeds.clear();
            // Search only when graph/registry replay covers every priced row.
            if oracle.activity_rows.is_empty()
                && oracle.knapsack_rows.is_empty()
                && oracle.presence_rows.is_empty()
                && oracle.resource_groups.is_empty()
                && oracle.ryan_foster_rows.is_empty()
                && oracle.arc_set_branch_rows.is_empty()
            {
                oracle.solver.heuristic_seeds.extend(
                    self.state
                        .routes
                        .iter()
                        .rev()
                        .filter(|r| r.network == oracle.network.id && r.route.nodes.len() > 2)
                        .take(512)
                        .map(|r| {
                            r.route.nodes[1..r.route.nodes.len() - 1]
                                .iter()
                                .map(|&v| v as usize)
                                .collect()
                        }),
                );
            }
        }
        if self.state.universe.is_some()
            || self.state.gap_pool_cutoff.is_some()
            || oracle.solver.enumeration.is_some()
        {
            return Ok(Request {
                phase,
                exact: true,
                offset: 0.,
                lower: oracle.network.multiplicity.lower,
                upper: oracle.multiplicity_upper(),
                envelopes: Envelopes::default(),
            });
        }
        let offset = self.state.apply_pricing_duals(index, duals)?;
        let envelopes = if admission {
            admission::envelopes(self.state, index, offset, duals, self.tolerance)
        } else {
            Envelopes::default()
        };
        let oracle = &mut self.state.oracles[index];
        // Pricing omits the route-constant dual contribution from arc costs.
        // Its zero threshold therefore has the opposite sign to that offset.
        oracle.solver.controls.zero_threshold = -offset;
        Ok(Request {
            phase,
            exact: oracle.solver.phases[phase].exact(),
            offset,
            lower: oracle.network.multiplicity.lower,
            upper: oracle.multiplicity_upper(),
            envelopes,
        })
    }
    fn enter(&mut self, index: usize) -> &mut Solver<D> {
        let oracle = &mut self.state.oracles[index];
        oracle.calls += 1;
        &mut oracle.solver
    }
    fn retained(
        &mut self,
        index: usize,
        duals: &[f64],
    ) -> Option<Result<crate::master::pricing::Retained>> {
        let gap_universe;
        let universe = if let Some(universe) = self.state.universe.as_ref() {
            universe
        } else if self.state.gap_pool_cutoff.is_some()
            || self.state.oracles[index].solver.enumeration.is_some()
        {
            let oracle = &self.state.oracles[index];
            gap_universe = self
                .state
                .routes
                .iter()
                .enumerate()
                .filter(|(_, route)| {
                    route.network == oracle.network.id && oracle.is_enumerated(&route.route)
                })
                .map(|(tag, _)| tag)
                .collect::<Vec<_>>();
            &gap_universe
        } else {
            return None;
        };
        self.state.oracles[index].calls += 1;
        Some((|| {
            let oracle = &self.state.oracles[index];
            let mut columns = vec![];
            for &tag in universe {
                let route = &self.state.routes[tag];
                if route.network != oracle.network.id
                    || route.route.arcs.iter().any(|id| {
                        oracle
                            .proved_zero_arcs
                            .get(oracle.index[id])
                            .copied()
                            .unwrap_or(false)
                    })
                {
                    continue;
                }
                let cap = self
                    .state
                    .route_upper_bounds
                    .get(&tag)
                    .copied()
                    .unwrap_or(oracle.multiplicity_upper())
                    .min(oracle.multiplicity_upper());
                let coefficients = retirement::active_entries(self.state, oracle, &route.route)?;
                let reduced = reduced_cost(route.route.original_cost, &coefficients, duals);
                columns.push((
                    cg::Column {
                        cost: route.route.original_cost,
                        reduced_cost: reduced,
                        entries: coefficients,
                        acceptable: true,
                        tag: tag as i32,
                        identity: format!("{}:{}", route.network, route.route.identity()),
                    },
                    cap,
                ));
            }
            Ok(crate::master::pricing::Retained {
                minimum_bound: None,
                columns,
                independent_caps: true,
                maximum: usize::MAX,
            })
        })())
    }
    fn collect(
        &mut self,
        index: usize,
        routes: Vec<Route>,
        offset: f64,
        duals: &[f64],
    ) -> Result<crate::master::pricing::Collected> {
        let oracle = &self.state.oracles[index];
        let mut columns = Vec::with_capacity(routes.len());
        let mut new_improving_columns = 0;
        let mut best: Option<PricedRoute> = None;
        for mut route in routes {
            let coefficients = retirement::active_entries(self.state, oracle, &route)?;
            let cost = original_costs::route_cost(oracle, &route)?;
            let reduced_cost = reduced_cost(cost, &coefficients, duals);
            if !cost.is_finite() || !reduced_cost.is_finite() {
                return Err(invalid("network route cost overflow"));
            }
            if best
                .as_ref()
                .is_none_or(|(value, _, _)| reduced_cost < *value)
            {
                best = Some((reduced_cost, coefficients.clone(), route.clone()));
            }
            route.original_cost = cost;
            route.cost += offset;
            let identity = route.identity();
            let key = (oracle.network.id, identity.clone());
            let tag = if let Some(&tag) = self.state.tags.get(&key) {
                tag
            } else {
                new_improving_columns += usize::from(reduced_cost < -self.tolerance);
                let tag = i32::try_from(self.state.routes.len())
                    .map_err(|_| invalid("network route tag overflow"))?;
                Arc::make_mut(&mut self.state.tags).insert(key, tag);
                Arc::make_mut(&mut self.state.routes).push(Arc::new(NetworkRoute {
                    network: oracle.network.id,
                    route,
                }));
                tag
            };
            columns.push(cg::Column {
                cost,
                reduced_cost,
                entries: coefficients,
                acceptable: true,
                tag,
                identity: format!("{}:{identity}", oracle.network.id),
            });
        }

        let (best_route, best_entries) = best
            .map(|(_, entries, route)| (Some(route), Some(entries)))
            .unwrap_or_default();
        Ok(crate::master::pricing::Collected {
            columns,
            fresh: new_improving_columns,
            best_route,
            best_entries,
        })
    }
    fn static_contribution(&self, duals: &[f64]) -> Option<(f64, Vec<(usize, f64)>)> {
        master_variables::correction(self.state, duals)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/master/model/native_contribution_tests.rs"]
mod native_contribution_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/master/model/box_pricing_tests.rs"]
mod box_pricing_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/master/model/early_witness_tests.rs"]
mod early_witness_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/master/model/grouped_box_tests.rs"]
mod grouped_box_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/master/model/coupled_admission_tests.rs"]
mod coupled_admission_tests;

/// Prepare the shared oracle at the exact dual point used by fixing.
pub(super) fn cache_duals<const D: usize>(
    state: &mut State<D>,
    index: usize,
    duals: &[f64],
) -> Result<f64> {
    use crate::master::pricing::Networks;
    let tolerance = state.scheduler.tolerance;
    // Retained-pool pricing normally skips labeling preparation. Fixing and
    // inspection must instead refresh costs at these raw duals, even when a
    // preceding gap pass left a complete retained pool.
    let retained = state.oracles[index].solver.enumeration.take();
    let coverage = state.gap_pool_cutoff.take();
    let universe = state.universe.take();
    let projected = retirement::duals(state, duals);
    let prepared = NetworkPricingAdapter { state, tolerance }.prepare(index, 0, &projected, false);
    state.oracles[index].solver.enumeration = retained;
    state.gap_pool_cutoff = coverage;
    state.universe = universe;
    let request = prepared?;
    let oracle = &mut state.oracles[index];
    oracle
        .solver
        .cache_physical_costs(&oracle.costs, &oracle.costs)?;
    Ok(request.offset)
}

fn reduced_cost(cost: f64, coefficients: &[(usize, f64)], duals: &[f64]) -> f64 {
    coefficients
        .iter()
        .fold(cost, |value, &(row, coefficient)| {
            value - duals[row] * coefficient
        })
}
