//! Project master duals onto one network and refresh its pricing cache.
use super::*;

impl<const D: usize> State<D> {
    /// Refresh arc and cut prices and return the route-constant dual offset.
    pub(super) fn apply_pricing_duals(&mut self, index: usize, duals: &[f64]) -> Result<f64> {
        let oracle = &mut self.oracles[index];
        oracle.costs.clear();
        oracle.costs.extend(
            oracle
                .network
                .graph
                .arcs
                .iter()
                .zip(oracle.network.arc_entries.iter())
                .map(|(arc, coefficients)| {
                    coefficients.iter().fold(arc.cost, |cost, &(row, value)| {
                        cost - duals[self.shared_offset + row] * value
                    })
                }),
        );
        if !oracle.activity_rows.is_empty() {
            activity_rows::price(oracle, duals, self.shared_offset)?;
        }
        for &(cut, row) in &oracle.nonlinear_rows {
            oracle.solver.cuts.cuts[cut].dual = duals[self.shared_offset + row];
        }
        if !oracle.nonlinear_rows.is_empty() {
            // Modern rank-one retrieval filters and orders raw prices before
            // rounding. Keep k-path rows in registry order, as the routing
            // adapter does. Exact pricing uses separate raw cut inputs.
            let registry = &mut oracle.solver.cuts;
            let mut order = std::mem::take(&mut registry.pricing_order);
            order.clear();
            order.extend((0..registry.cuts.len()).filter(|&index| {
                !registry.retired.contains(&index)
                    && !registry.cuts[index].visit_once
                    && registry.cuts[index].dual.abs() > 1e-6
            }));
            crate::cuts::shared::stdsort::stable_sort_with_buffer(
                &mut order,
                &mut self.pricing_order_scratch,
                |&a, &b| {
                    let (va, vb) = (-registry.cuts[a].dual, -registry.cuts[b].dual);
                    va > vb + 1e-6
                        || ((vb - 1e-6).partial_cmp(&va) != Some(std::cmp::Ordering::Greater)
                            && a < b)
                },
            );
            registry.pricing_order = order;
            registry.round_duals = true;
        }
        for &(cut, row) in &oracle.knapsack_rows {
            oracle.solver.cuts.knapsack_cuts[cut].dual = duals[self.shared_offset + row];
        }
        if oracle.presence_rows.iter().any(|&(input, row)| {
            oracle.solver.presence_rows()[input].dual != duals[self.shared_offset + row]
        }) {
            let mut prices: Vec<_> = oracle
                .solver
                .presence_rows()
                .iter()
                .map(|r| r.dual)
                .collect();
            for &(input, row) in &oracle.presence_rows {
                prices[input] = duals[self.shared_offset + row];
            }
            oracle.solver.set_presence_duals(&prices)?;
        }
        let cached = self
            .original_variable_costs
            .iter()
            .find(|model| model.network == oracle.network.id)
            .and_then(|model| {
                model.cached(&oracle.network, &oracle.index, duals, self.shared_offset)
            });
        if let Some(cached) = cached {
            oracle.solver.cache_physical_costs(&oracle.costs, &cached)?;
        } else {
            oracle.solver.cache_variable_costs(&oracle.costs)?;
        }
        let offset = oracle
            .route_entries
            .iter()
            .map(|&(row, value)| -duals[row] * value)
            .sum::<f64>()
            - oracle
                .network
                .route_entries
                .iter()
                .map(|&(row, value)| duals[self.shared_offset + row] * value)
                .sum::<f64>();
        Ok(offset)
    }
}
