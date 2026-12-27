//! Append shared rows to retained columns and future pricing.
use super::*;

pub(super) fn appended_row_value<const D: usize>(
    oracle: &Oracle<D>,
    route: &Route,
    offset: usize,
    shared: usize,
    physical: usize,
    coefficient: Option<&RowCoefficients>,
) -> Result<f64> {
    // Rich replay retains its validation and coefficient staging. Plain retained
    // columns already validated every older row; only this association is new.
    if offset.checked_add(shared) != Some(physical)
        || !oracle.nonlinear_rows.is_empty()
        || !oracle.knapsack_rows.is_empty()
        || !oracle.presence_rows.is_empty()
        || !oracle.activity_rows.is_empty()
        || !oracle.resource_groups.is_empty()
        || !oracle.ryan_foster_rows.is_empty()
        || !oracle.arc_set_branch_rows.is_empty()
    {
        return Ok(entries(oracle, route, offset)?
            .into_iter()
            .find(|&(row, _)| row == physical)
            .map_or(0., |(_, value)| value));
    }
    let mut value = 0.;
    if let Some(c) = coefficient {
        if c.per_route != 0. {
            value += c.per_route;
        }
    }
    for id in &route.arcs {
        let index = *oracle
            .index
            .get(id)
            .ok_or_else(|| invalid("unknown network route arc"))?;
        if let Some(c) = coefficient {
            let contribution = c.arcs[index];
            if contribution != 0. {
                value += contribution;
            }
        }
    }
    if !value.is_finite() {
        return Err(invalid("network route coefficient overflow"));
    }
    // Full replay drops zero coefficients; its caller supplies positive zero.
    Ok(if value == 0. { 0. } else { value })
}

impl<const D: usize> NodeSnapshot<D> {
    /// Append a shared additive row to both retained columns and future pricing.
    /// Omitted networks have zero coefficients. The caller supplies a valid cut
    /// or branch restriction; this method does not infer cut validity.
    pub fn with_row(&self, row: Row, coefficients: &[RowCoefficients]) -> Result<Self> {
        self.with_row_class(
            row,
            coefficients,
            cg::CurvatureRowClass::Ordinary,
            None,
            &[],
        )
    }

    /// Append a valid dynamic cut row, excluding it from automatic curvature
    /// distance measurements while retaining its ordinary pricing coefficients.
    pub fn with_dynamic_row(&self, row: Row, coefficients: &[RowCoefficients]) -> Result<Self> {
        self.with_row_class(row, coefficients, cg::CurvatureRowClass::Dynamic, None, &[])
    }

    fn with_row_class(
        &self,
        row: Row,
        coefficients: &[RowCoefficients],
        class: cg::CurvatureRowClass,
        residual_rhs: Option<f64>,
        activities: &[AccumulatedActivityCoefficients],
    ) -> Result<Self> {
        self.fork()?
            .with_row_class_owned(row, coefficients, class, residual_rhs, activities)
    }

    pub(in crate::master::model) fn validate_row_coefficients(
        &self,
        coefficients: &[RowCoefficients],
    ) -> Result<()> {
        let mut seen = HashSet::new();
        for c in coefficients {
            let oracle = self
                .state
                .oracles
                .iter()
                .find(|o| o.network.id == c.network)
                .ok_or_else(|| invalid("unknown row network"))?;
            if !seen.insert(c.network)
                || c.arcs.len() != oracle.network.graph.arcs.len()
                || !c.per_route.is_finite()
                || c.arcs.iter().any(|v| !v.is_finite())
            {
                return Err(invalid("network row coefficients"));
            }
        }
        Ok(())
    }

    /// Append to an already independent child. Errors discard this owned
    /// snapshot, leaving the reusable parent and siblings untouched.
    pub(in crate::master::model) fn with_row_class_owned(
        self,
        row: Row,
        coefficients: &[RowCoefficients],
        class: cg::CurvatureRowClass,
        residual_rhs: Option<f64>,
        activities: &[AccumulatedActivityCoefficients],
    ) -> Result<Self> {
        if !row.rhs.is_finite() || residual_rhs.is_some_and(|rhs| !rhs.is_finite()) {
            return Err(invalid("network row RHS"));
        }
        self.validate_row_coefficients(coefficients)?;
        let mut node = self;
        let shared = node.state.shared_rows.len();
        let physical = node.master.rhs.len();
        activity_rows::install(&mut node.state, shared, activities)?;
        for oracle in &mut node.state.oracles {
            if let Some(c) = coefficients.iter().find(|c| c.network == oracle.network.id) {
                if c.arcs.iter().any(|&value| value != 0.) {
                    for (entries, &value) in Arc::make_mut(&mut oracle.network.arc_entries)
                        .iter_mut()
                        .zip(&c.arcs)
                    {
                        if value != 0. {
                            entries.push((shared, value));
                        }
                    }
                }
                if c.per_route != 0. {
                    Arc::make_mut(&mut oracle.network.route_entries).push((shared, c.per_route));
                }
            }
        }
        let route_value = |route: &NetworkRoute| -> Result<f64> {
            let oracle = node
                .state
                .oracles
                .iter()
                .find(|o| o.network.id == route.network)
                .unwrap();
            appended_row_value(
                oracle,
                &route.route,
                node.state.shared_offset,
                shared,
                physical,
                coefficients.iter().find(|c| c.network == route.network),
            )
        };
        let rhs = if let Some(rhs) = residual_rhs {
            rhs
        } else {
            let mut rhs = row.rhs;
            for fixed in &node.state.fixed_routes {
                rhs -= fixed.quantity * route_value(&fixed.route)?;
            }
            rhs
        };
        if !rhs.is_finite() {
            return Err(invalid("fixed network row overflow"));
        }
        let mut column_entries = vec![];
        for (column, metadata) in node.warm.columns.iter_mut().enumerate() {
            if let Some(metadata) = metadata {
                if metadata.tag < 0 {
                    continue;
                }
                let value = route_value(&node.state.routes[metadata.tag as usize])?;
                if value != 0. {
                    column_entries.push((column, value));
                    metadata.entries.push((physical, value));
                }
            }
        }
        for metadata in &mut node.warm.generated_pool {
            if metadata.tag < 0 {
                continue;
            }
            let value = route_value(&node.state.routes[metadata.tag as usize])?;
            if value != 0. {
                metadata.entries.push((physical, value));
            }
        }
        let mut pending = crate::master::formulation::PendingRows::new(physical);
        pending.push(row.sense, rhs, column_entries);
        pending.install(&mut node.master)?;
        node.state.shared_rows.push(row);
        node.state.curvature_rows.push(cg::CurvatureRow {
            class,
            active: true,
        });
        retirement::sync_rhs(&mut node.state, &node.master);
        // Row dimensions and objectives differ; the old smoothing center is
        // not a dual point for this child. Keep valid inherited lower bounds.
        node.warm.stabilization = None;
        node.warm.clear_proximal();
        let penalty = node.state.ordinary_artificial_cost;
        for (_, column) in
            cg::append_artificials(&mut node.master, physical..physical + 1, penalty)?
        {
            node.warm.columns.push(None);
            node.warm.artificials.push(column);
        }
        Ok(node)
    }
}
