//! Validate and branch on network assignments to shared rows.
use super::*;

impl<const D: usize> NodeSnapshot<D> {
    fn validate_assignment(&self, shared_row: usize, network: i32) -> Result<()> {
        let row = self
            .state
            .shared_rows
            .get(shared_row)
            .ok_or_else(|| invalid("unknown assignment shared row"))?;
        if self.state.oracles.iter().any(|o| {
            o.nonlinear_rows
                .iter()
                .chain(&o.knapsack_rows)
                .chain(&o.presence_rows)
                .any(|&(_, r)| r == shared_row)
                || o.activity_rows.iter().any(|entry| entry.row == shared_row)
        }) || row.sense != RowSense::Equal
            || row.rhs != 1.
            || !self.state.oracles.iter().any(|o| o.network.id == network)
        {
            return Err(invalid(
                "assignment requires a unit-cover row and known network",
            ));
        }
        // Integer route quantities must imply integer, nonnegative assignment
        // quantities. Arbitrary signed/shared linear rows are not packing sets.
        for oracle in &self.state.oracles {
            if oracle
                .network
                .arc_entries
                .iter()
                .flatten()
                .chain(oracle.network.route_entries.iter())
                .any(|&(r, v)| r == shared_row && (v < 0. || v.fract() != 0.))
            {
                return Err(invalid(
                    "assignment requires nonnegative integer coefficients",
                ));
            }
        }
        Ok(())
    }

    /// Enforce use >= 1 (assigned) or use <= 0 (excluded) by one network.
    /// Membership uses shared-row coefficients, never local vertex/arc IDs.
    pub fn branch_assignment(
        &self,
        shared_row: usize,
        network: i32,
        assigned: bool,
    ) -> Result<Self> {
        self.validate_assignment(shared_row, network)?;
        let oracle = self
            .state
            .oracles
            .iter()
            .find(|o| o.network.id == network)
            .unwrap();
        let sum = |values: &[(usize, f64)]| {
            values
                .iter()
                .filter(|&&(r, _)| r == shared_row)
                .map(|&(_, v)| v)
                .sum()
        };
        let coefficients = RowCoefficients {
            network,
            arcs: oracle.network.arc_entries.iter().map(|v| sum(v)).collect(),
            per_route: sum(&oracle.network.route_entries),
        };
        let (sense, rhs) = if assigned {
            (RowSense::GreaterEqual, 1.)
        } else {
            (RowSense::LessEqual, 0.)
        };
        let mut child = self.with_row(Row { sense, rhs }, &[coefficients])?;
        child.state.node_depth = self.state.node_depth.saturating_add(1);
        Ok(child)
    }

    /// Candidates from the current solved, original-feasible node only.
    pub fn fractional_assignments(&self, tolerance: f64) -> Result<Vec<Assignment>> {
        if !tolerance.is_finite() || tolerance <= 0. || tolerance >= 0.5 {
            return Err(invalid(
                "assignment tolerance must be between zero and one half",
            ));
        }
        if !self.master.solved()
            || self
                .warm
                .artificials
                .iter()
                .any(|&c| self.master.values()[c].abs() > tolerance)
        {
            return Err(invalid(
                "assignment candidates require an original-feasible solved node",
            ));
        }
        let mut candidates = vec![];
        // The node is immutable during scoring. Replay a referenced route's
        // coefficients once, then reuse them for all eligible assignment rows.
        // Distinguish registry tags from fixed-route positions in the cache.
        let mut coefficient_cache = HashMap::new();
        for shared_row in 0..self.state.shared_rows.len() {
            for oracle in &self.state.oracles {
                if self
                    .validate_assignment(shared_row, oracle.network.id)
                    .is_err()
                {
                    continue;
                }
                let physical = self.state.shared_offset + shared_row;
                let mut coefficient = |key: (bool, usize), route: &NetworkRoute| -> Result<f64> {
                    if route.network != oracle.network.id {
                        return Ok(0.);
                    }
                    let coefficients = match coefficient_cache.entry(key) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert(entries(oracle, &route.route, self.state.shared_offset)?)
                        }
                    };
                    Ok(coefficients
                        .binary_search_by_key(&physical, |&(row, _)| row)
                        .map_or(0., |i| coefficients[i].1))
                };
                let mut value = 0.;
                for (column, metadata) in self.warm.columns.iter().enumerate() {
                    if let Some(metadata) = metadata {
                        if metadata.tag < 0 {
                            continue;
                        }
                        value += self.master.values()[column]
                            * coefficient(
                                (false, metadata.tag as usize),
                                &self.state.routes[metadata.tag as usize],
                            )?;
                    }
                }
                for (index, fixed) in self.state.fixed_routes.iter().enumerate() {
                    value += fixed.quantity * coefficient((true, index), &fixed.route)?;
                }
                if value > tolerance && value < 1. - tolerance {
                    candidates.push(Assignment {
                        shared_row,
                        network: oracle.network.id,
                        value,
                    });
                }
            }
        }
        Ok(candidates)
    }
}
