//! Evaluate route recourse, separate Theta rows and repair their duals.
type RecourseCandidate = (Vec<i32>, usize, f64, usize);

use super::*;

/// Exact recourse excess of an integer route set, summed per Theta anchor
/// (each route's lowest interior vertex), as master-variable IDs and values;
/// None without route recourse. Visits are recovered from the arc heads, so
/// routes supplied without node lists are evaluated correctly.
pub(in crate::master::model) fn recourse_theta<const D: usize>(
    state: &State<D>,
    routes: &[FixedRoute],
) -> Result<Option<Vec<(i32, f64)>>> {
    let Some(recourse) = state.cuts.as_ref().and_then(|c| c.recourse.as_ref()) else {
        return Ok(None);
    };
    let mut theta = BTreeMap::<i32, f64>::new();
    for fixed in routes {
        let oracle = state
            .oracles
            .iter()
            .find(|o| o.network.id == fixed.route.network)
            .ok_or_else(|| invalid("recourse route network"))?;
        let graph = &oracle.network.graph;
        let customers: Vec<usize> = fixed
            .route
            .route
            .arcs
            .iter()
            .map(|id| {
                oracle
                    .index
                    .get(id)
                    .map(|&a| graph.arcs[a].head)
                    .ok_or_else(|| invalid("recourse route arc"))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .filter(|&v| v != graph.sink)
            .collect();
        let Some(&anchor) = customers.iter().min() else {
            continue;
        };
        let excess = recourse.0.excess(&customers)?;
        if !excess.is_finite() || excess < 0. {
            return Err(invalid(
                "route recourse excess must be finite and nonnegative",
            ));
        }
        let id = THETA_VARIABLE_BASE
            .checked_add(i32::try_from(anchor).map_err(|_| invalid("Theta vertex"))?)
            .ok_or_else(|| invalid("Theta vertex"))?;
        // The stored cut uses a rounded reciprocal. Paying `excess` exactly
        // can leave its exact binary64 row activity just below one. Increase
        // the charge until directed multiplication proves the encoded row.
        let mut charge = excess;
        if excess > 0. {
            let reciprocal = 1. / excess;
            if !reciprocal.is_finite() {
                return Err(invalid("route recourse reciprocal overflow"));
            }
            while crate::core::rounding::multiply_down(charge, reciprocal)
                .is_none_or(|value| value < 1.)
            {
                charge = f64::from_bits(charge.to_bits() + 1);
                if !charge.is_finite() {
                    return Err(invalid("route recourse charge overflow"));
                }
            }
        }
        let contribution = -crate::core::rounding::multiply_down(-charge, fixed.quantity)
            .ok_or_else(|| invalid("route recourse quantity overflow"))?;
        let value = theta.entry(id).or_default();
        *value = crate::core::rounding::add_up(*value, contribution)
            .ok_or_else(|| invalid("route recourse sum overflow"))?;
    }
    Ok(Some(theta.into_iter().collect()))
}

/// Theta has no finite upper bound, so even a one-ulp adverse dual residual
/// prevents a finite Lagrangian certificate. Reduce its exclusive positive
/// row prices until their directed sum is at most the unit objective cost.
/// This changes the pricing point, never the LP matrix or a reported primal.
pub(in crate::master::model) fn repair_theta_duals<const D: usize>(
    state: &State<D>,
    duals: &mut [f64],
) {
    let Some(cuts) = state.cuts.as_ref().filter(|c| c.recourse.is_some()) else {
        return;
    };
    for &index in cuts.theta.iter().flatten() {
        let variable = &state.master_variables[index];
        if master_variables::reduced_cost_nonnegative(variable, 1., duals, state.shared_offset)
            == Some(true)
        {
            continue;
        }
        if variable.cost <= 0. || variable.entries.iter().any(|&(_, a)| a < 0.) {
            continue;
        }
        // A row shared with another static variable needs a joint projection.
        // The automatically generated Theta cuts have exclusive static support.
        if variable.entries.iter().any(|&(row, a)| {
            a != 0.
                && state.master_variables.iter().enumerate().any(|(other, v)| {
                    other != index && v.entries.iter().any(|&(r, b)| r == row && b != 0.)
                })
        }) {
            continue;
        }
        let upper = variable.entries.iter().try_fold(0., |sum, &(row, a)| {
            let price = duals[state.shared_offset + row].max(0.);
            let term = -crate::core::rounding::multiply_down(-a, price)?;
            crate::core::rounding::add_up(sum, term)
        });
        let Some(upper) = upper.filter(|&upper| upper > variable.cost) else {
            continue;
        };
        let mut factor = variable.cost / upper;
        while -crate::core::rounding::multiply_down(-factor, upper).unwrap_or(f64::NEG_INFINITY)
            > variable.cost
        {
            factor = f64::from_bits(factor.to_bits() - 1);
        }
        for &(row, a) in &variable.entries {
            let price = &mut duals[state.shared_offset + row];
            if a > 0. && *price > 0. {
                if let Some(repaired) = crate::core::rounding::multiply_down(*price, factor) {
                    *price = repaired.max(0.);
                }
            }
        }
    }
}

impl<const D: usize> Round<'_, D> {
    fn excess(&self, route: &Route) -> Result<f64> {
        let Some(recourse) = &self.cuts.recourse else {
            return Ok(0.);
        };
        let excess = recourse.0.excess(&interior(route))?;
        if !excess.is_finite() || excess < 0. {
            return Err(invalid(
                "route recourse excess must be finite and nonnegative",
            ));
        }
        Ok(excess)
    }

    /// Master column of the positive component of master variable `index`.
    pub(super) fn variable_column(&self, tags: &[i32], index: usize) -> Option<usize> {
        tags.iter()
            .position(|&tag| master_variables::decode(tag) == Some((index, 1.)))
    }

    /// Supported routes whose arc-flow Theta inequality is violated. Fractional
    /// candidates strengthen ordinary cut rounds; only integral candidates are
    /// mandatory when checking whether a node may finish separation.
    pub(super) fn theta_violations(
        &self,
        tags: &[i32],
        include_fractional: bool,
    ) -> Result<Vec<RecourseCandidate>> {
        if self.cuts.recourse.is_none() {
            return Ok(vec![]);
        }
        let mut flow = BTreeMap::<i32, f64>::new();
        for &(column, tag) in &self.tagged {
            if self.values[column] == 0. {
                continue;
            }
            for &arc in &self.route(tag).arcs {
                *flow.entry(arc).or_default() += self.values[column];
            }
        }
        for fixed in &self.state.fixed_routes {
            for &arc in &fixed.route.route.arcs {
                *flow.entry(arc).or_default() += fixed.quantity;
            }
        }
        let mut candidates: Vec<&Route> = self
            .tagged
            .iter()
            .filter(|&&(column, _)| {
                self.values[column] >= 1. - 1e-6
                    || (include_fractional && self.values[column] > 1e-9)
            })
            .map(|&(_, tag)| self.route(tag))
            .collect();
        candidates.extend(self.state.fixed_routes.iter().map(|f| &f.route.route));
        let mut violated: Vec<RecourseCandidate> = vec![];
        for route in candidates {
            let customers = interior(route);
            // Relaxed NG paths are not elementary recourse-cut templates.
            if customers.iter().copied().collect::<BTreeSet<_>>().len() != customers.len() {
                continue;
            }
            let mut arcs = route.arcs.clone();
            arcs.sort_unstable();
            arcs.dedup();
            if self.cuts.theta_cuts.contains(&arcs) || violated.iter().any(|(a, ..)| *a == arcs) {
                continue;
            }
            let support = arcs
                .iter()
                .map(|arc| flow.get(arc).copied().unwrap_or(0.))
                .sum::<f64>()
                + 1.
                - route.arcs.len() as f64;
            if support <= 1e-9 {
                continue;
            }
            let Some(&anchor) = customers.iter().min() else {
                continue;
            };
            let variable = self
                .cuts
                .theta
                .get(anchor)
                .copied()
                .flatten()
                .ok_or_else(|| invalid("route recourse anchor has no Theta variable"))?;
            let column = self
                .variable_column(tags, variable)
                .ok_or_else(|| invalid("Theta variable is not in the master"))?;
            let excess = self.excess(route)?;
            if self.values[column] >= excess * support - 1e-6 * (1. + excess) {
                continue;
            }
            violated.push((arcs, variable, excess, route.arcs.len()));
        }
        Ok(violated)
    }

    /// Separate valid Theta inequalities using the aggregate physical arc flow.
    pub(super) fn separate_theta(&mut self, rows: &mut NewRows, tags: &[i32]) -> Result<usize> {
        let violated = self.theta_violations(tags, true)?;
        for (arcs, variable, excess, length) in &violated {
            let count = |route: &Route| {
                -(route
                    .arcs
                    .iter()
                    .filter(|id| arcs.binary_search(id).is_ok())
                    .count() as f64)
            };
            let column = self.variable_column(tags, *variable).unwrap();
            let mut entries = vec![(column, 1. / excess)];
            for &(column, tag) in &self.tagged {
                let c = count(self.route(tag));
                if c != 0. {
                    entries.push((column, c));
                }
            }
            let fixed = self.fixed_sum(|route| Ok(count(route)))?;
            let shared = rows.push(RowSense::GreaterEqual, 1. - *length as f64, fixed, entries);
            // Pricing charges every arc of the cut route with its dual.
            let network = &mut self.state.oracles[0].network;
            let ids: Vec<i32> = network.graph.arcs.iter().map(|a| a.id).collect();
            for (entries, id) in Arc::make_mut(&mut network.arc_entries).iter_mut().zip(ids) {
                if arcs.binary_search(&id).is_ok() {
                    entries.push((shared, -1.));
                }
            }
            self.state.master_variables[*variable]
                .entries
                .push((shared, 1. / excess));
            self.cuts.theta_cuts.push(arcs.clone());
        }
        Ok(violated.len())
    }
}
