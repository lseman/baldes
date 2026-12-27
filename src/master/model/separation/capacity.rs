//! Build capacity and resource-knapsack rows from the current solution.
use super::*;

impl<const D: usize> Round<'_, D> {
    pub(super) fn separate_capacity(
        &mut self,
        rows: &mut NewRows,
        fractional: &[FractionalColumn],
    ) -> Result<usize> {
        let lead = self.lead_fractional(fractional)?;
        let columns: Vec<_> = lead.iter().map(|c| (c.vertices.clone(), c.value)).collect();
        let Some(separator) = self.cuts.capacity_separator.as_mut() else {
            return Ok(0);
        };
        let found = separator.separate(&columns)?;
        let added = found.len();
        for cut in found {
            let mut entries = vec![];
            for &(column, tag) in &self.tagged {
                let coefficient = cut.coefficient(&self.lead_interior(&self.state.routes[tag])?);
                if coefficient != 0 {
                    entries.push((column, coefficient as f64));
                }
            }
            let sense = if cut.greater_equal() {
                RowSense::GreaterEqual
            } else {
                RowSense::LessEqual
            };
            let mut fixed = 0.;
            for route in &self.state.fixed_routes {
                fixed +=
                    cut.coefficient(&self.lead_interior(&route.route)?) as f64 * route.quantity;
            }
            if !fixed.is_finite() {
                return Err(invalid("fixed-route contribution overflow"));
            }
            let shared = rows.push(sense, cut.rhs as f64, fixed, entries);
            let lead_sink = self.state.oracles[0].network.graph.sink;
            for k in 0..self.state.oracles.len() {
                let map = self.cuts.lead_maps[k].clone();
                let network = &mut self.state.oracles[k].network;
                // Source and sink map to the depot (vertex 0 of the layout).
                let lead = |v: usize| match map[v] {
                    Some(l) if l == lead_sink => 0,
                    Some(l) => l,
                    None => usize::MAX,
                };
                let weights: Vec<f64> = network
                    .graph
                    .arcs
                    .iter()
                    .map(|arc| {
                        let (u, v) = (lead(arc.tail), lead(arc.head));
                        if u == usize::MAX || v == usize::MAX {
                            0.
                        } else {
                            cut.edge_coefficient(u, v)
                        }
                    })
                    .collect();
                for (entries, weight) in Arc::make_mut(&mut network.arc_entries)
                    .iter_mut()
                    .zip(weights)
                {
                    if weight != 0. {
                        entries.push((shared, weight));
                    }
                }
            }
            self.cuts.capacity_rows.push((cut.kind, shared));
        }
        Ok(added)
    }

    pub(super) fn separate_knapsack(&mut self, rows: &mut NewRows) -> Result<usize> {
        let graph_of = |network: i32| {
            self.state
                .oracles
                .iter()
                .find(|o| o.network.id == network)
                .map_or(0, |o| o.solver.graph.graph_id.max(0))
        };
        let mut columns: Vec<_> = self
            .tagged
            .iter()
            .filter(|&&(column, _)| self.values[column] > 1e-9)
            .map(|&(column, tag)| KnapsackColumn {
                graph_id: graph_of(self.state.routes[tag].network),
                resources: self.route(tag).resources.clone(),
                value: self.values[column],
            })
            .collect();
        columns.extend(self.state.fixed_routes.iter().map(|fixed| KnapsackColumn {
            graph_id: graph_of(fixed.route.network),
            resources: fixed.route.route.resources.clone(),
            value: fixed.quantity,
        }));
        // Each network maps the knapsack resources of its own graph.
        let indices: BTreeMap<_, _> = self
            .state
            .oracles
            .iter()
            .map(|o| (o.solver.graph.graph_id.max(0), o.solver.knapsack_indices()))
            .collect();
        let Some(separator) = self.cuts.knapsack_separator.as_mut() else {
            return Ok(0);
        };
        let found = separator.separate_mapped(&columns, &indices)?;
        let count = found.len();
        for cut in found {
            let mut entries = vec![];
            for &(column, tag) in &self.tagged {
                let route = &self.state.routes[tag];
                let solver = &self.oracle_of(route.network)?.solver;
                let coefficient = solver.knapsack_coefficient(&cut, &route.route.resources);
                if coefficient != 0 {
                    entries.push((column, coefficient as f64));
                }
            }
            let mut fixed = 0.;
            for route in &self.state.fixed_routes {
                let solver = &self.oracle_of(route.route.network)?.solver;
                fixed += solver.knapsack_coefficient(&cut, &route.route.route.resources) as f64
                    * route.quantity;
            }
            if !fixed.is_finite() {
                return Err(invalid("fixed-route contribution overflow"));
            }
            let shared = rows.push(RowSense::LessEqual, cut.cut.rhs as f64, fixed, entries);
            for oracle in &mut self.state.oracles {
                oracle
                    .knapsack_rows
                    .push((oracle.solver.cuts.knapsack_cuts.len(), shared));
                oracle.solver.cuts.knapsack_cuts.push(cut.clone());
            }
        }
        if count > 0 {
            for k in 0..self.state.oracles.len() {
                if crate::master::model::resource_rows::requires_forward(&self.state.oracles[k]) {
                    self.state.oracles[k]
                        .solver
                        .set_option("BALDESuseBidirectionalSearch", 0.)?;
                }
            }
        }
        Ok(count)
    }
}
