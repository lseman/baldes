//! Owned accumulated-resource disjunctions over one shared unit packing row.
use super::*;
use crate::{
    master::branching::AccumulatedResourceGroupBranch,
    pricing::restrictions::AccumulatedResourceBranch,
};
use std::borrow::Cow;
mod candidates;
pub(super) mod profiles;
pub use candidates::ResourceGroupCandidate;

/// Physical occurrences of one shared packing group in one pricing network.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceGroupMember {
    pub network: i32,
    pub arcs: Vec<i32>,
}

fn nonnegative_packing<const D: usize>(state: &State<D>, packing_row: usize) -> bool {
    !state.oracles.iter().any(|o| {
        o.activity_rows.iter().any(|entry| entry.row == packing_row)
            || o.network
                .arc_entries
                .iter()
                .flatten()
                .chain(o.network.route_entries.iter())
                .any(|&(r, a)| r == packing_row && a < 0.)
    }) && !state.master_variables.iter().any(|v| {
        v.entries.iter().any(|&(r, a)| {
            r == packing_row && ((a > 0. && v.bounds.lower < 0.) || (a < 0. && v.bounds.upper > 0.))
        })
    })
}

pub(super) fn entries<const D: usize>(
    oracle: &Oracle<D>,
    route: &Route,
) -> Result<Vec<(usize, f64)>> {
    oracle
        .resource_groups
        .iter()
        .map(|(row, group)| {
            let coefficient = if !crate::master::branching::ACCUMULATED_RESOURCE_IN_PRICING
                && oracle.network.graph.resources[group.resource()]
                    == crate::graph::ResourceKind::Equality
            {
                equality_violation(oracle, route, group)?
            } else {
                group.coefficient(route, false)
            };
            Ok((*row, coefficient))
        })
        .collect()
}

// In master-only mode this row decides membership. An equality resource
// cannot wait, and rounding its profile can reverse the branch decision.
fn equality_violation<const D: usize>(
    oracle: &Oracle<D>,
    route: &Route,
    group: &AccumulatedResourceGroupBranch,
) -> Result<f64> {
    let member = |id: &i32| group.arcs().binary_search(id).is_ok();
    let Some(last) = route.arcs.iter().rposition(member) else {
        return Ok(0.);
    };
    let graph = &oracle.network.graph;
    let r = group.resource();
    let boundary = group.boundary();
    let arithmetic = || incomplete("exact equality-resource branch activity is unavailable");
    let mut arrival = crate::master::numerics::ExactSum::default();
    arrival
        .add(graph.root_resource(r, true).ok_or_else(arithmetic)?)
        .ok_or_else(arithmetic)?;
    for id in &route.arcs[..=last] {
        let position = *oracle
            .index
            .get(id)
            .ok_or_else(|| invalid("unknown resource group route arc"))?;
        arrival
            .add(graph.arcs[position].consumption[r])
            .ok_or_else(arithmetic)?;
        if member(id) {
            let order = arrival.compare(boundary).ok_or_else(arithmetic)?;
            if (group.upper() && order.is_lt()) || (!group.upper() && order.is_gt()) {
                return Ok(1.);
            }
        }
    }
    Ok(0.)
}

fn windows_graph<const D: usize>(oracle: &Oracle<D>) -> Result<Cow<'_, Graph<D>>> {
    let mut graph = Cow::Borrowed(oracle.network.graph.as_ref());
    if crate::master::branching::ACCUMULATED_RESOURCE_IN_PRICING {
        for (_, group) in &oracle.resource_groups {
            group.install(graph.to_mut(), &oracle.index)?;
        }
    }
    if !oracle.synchronized_windows.is_empty() {
        synchronization::install_windows(oracle, graph.to_mut());
    }
    Ok(graph)
}

pub(super) fn domain_graph<const D: usize>(oracle: &Oracle<D>) -> Result<Cow<'_, Graph<D>>> {
    let mut graph = windows_graph(oracle)?;
    if crate::master::branching::ACCUMULATED_RESOURCE_IN_PRICING {
        let blocked: HashSet<i32> = oracle
            .resource_groups
            .iter()
            .flat_map(|(_, group)| group.blocked_arcs().iter().copied())
            .collect();
        if !blocked.is_empty() {
            graph.to_mut().exclude_arcs(|arc| blocked.contains(&arc.id));
        }
    }
    Ok(graph)
}

/// Residual activity-zero proofs constrain future copies, not routes already
/// moved into the fixed part. Keep them separate from schedule feasibility.
pub(super) fn residual_domain_graph<const D: usize>(
    oracle: &Oracle<D>,
) -> Result<Cow<'_, Graph<D>>> {
    let mut graph = domain_graph(oracle)?;
    if !oracle.resource_groups.is_empty() && oracle.proved_zero_arcs.iter().any(|&v| v) {
        graph.to_mut().exclude_arcs(|a| {
            oracle
                .proved_zero_arcs
                .get(oracle.index[&a.id])
                .copied()
                .unwrap_or(false)
        });
    }
    Ok(graph)
}

pub(super) fn check_load_rows<const D: usize>(
    state: &State<D>,
    network: i32,
    resource: usize,
) -> Result<()> {
    let oracle = state
        .oracles
        .iter()
        .find(|o| o.network.id == network)
        .ok_or_else(|| invalid("unknown resource group network"))?;
    if crate::master::branching::ACCUMULATED_RESOURCE_IN_PRICING
        && state.universe.is_none()
        && oracle.network.graph.resources.get(resource)
            == Some(&crate::graph::ResourceKind::Disposable)
        && oracle
            .resource_groups
            .iter()
            .any(|(_, g)| g.upper() && g.resource() == resource)
    {
        return Err(invalid(
            "resource-load rows on a re-timed branch axis require complete enumeration",
        ));
    }
    Ok(())
}

impl<const D: usize> NodeSnapshot<D> {
    /// Branch on one resource coordinate at every supplied occurrence of a
    /// shared packing group. The original row must prove at most one occurrence
    /// across all networks and static variables. Both children include t-1e-6.
    /// The parent is unchanged, including on validation or backend failure.
    /// Master-only mode preserves original schedules and pricing windows.
    /// Its equality-resource rows compare exact cumulative consumption.
    /// Pricing mode also tightens windows and refreshes inherited schedules.
    /// Re-timing a disposable axis with resource-load rows requires a complete
    /// universe, so their original path coefficients remain unchanged.
    pub fn with_resource_group_branch(
        &self,
        packing_row: usize,
        resource: usize,
        threshold: f64,
        upper: bool,
        members: &[ResourceGroupMember],
    ) -> Result<Self> {
        let state = &self.state;
        let row = state
            .shared_rows
            .get(packing_row)
            .ok_or_else(|| invalid("shared resource group packing row"))?;
        if !matches!(row.sense, RowSense::Equal | RowSense::LessEqual)
            || row.rhs > 1.
            || !threshold.is_finite()
            || members.is_empty()
        {
            return Err(invalid(
                "resource group requires a finite threshold and a unit packing row",
            ));
        }
        // Contributions outside the selected supports must not cancel a group
        // occurrence. Fixed copies retain these original nonnegative terms.
        if !nonnegative_packing(state, packing_row) {
            return Err(invalid(
                "shared resource group needs nonnegative original packing contributions",
            ));
        }
        let mut seen = HashSet::new();
        let mut prepared = vec![];
        for member in members {
            let oracle = state
                .oracles
                .iter()
                .find(|o| o.network.id == member.network)
                .ok_or_else(|| invalid("unknown resource group network"))?;
            if !seen.insert(member.network) {
                return Err(invalid("duplicate resource group network"));
            }
            if crate::master::branching::ACCUMULATED_RESOURCE_IN_PRICING
                && upper
                && oracle.network.graph.resources.get(resource)
                    == Some(&crate::graph::ResourceKind::Disposable)
                && state.universe.is_none()
                && oracle.knapsack_rows.iter().any(|&(index, _)| {
                    let id =
                        oracle.solver.cuts.knapsack_cuts[index].graph_resources[&member.network].0;
                    super::resource_rows::coordinate(oracle, id).is_none_or(|axis| axis == resource)
                })
            {
                return Err(invalid(
                    "re-timing a resource-load row axis requires complete enumeration",
                ));
            }
            let group = AccumulatedResourceGroupBranch::new(
                packing_row,
                member.arcs.clone(),
                resource,
                threshold,
                upper,
            )?;
            group.validate_support(
                &oracle.network.graph,
                &oracle.index,
                &state.shared_rows,
                &oracle.network.arc_entries,
                &oracle.network.route_entries,
            )?;
            let graph = windows_graph(oracle)?;
            prepared.push((member.network, group.prepare(&graph, &oracle.index)?));
        }
        let shared = state.shared_rows.len();
        let mut node = self.with_row(
            Row {
                sense: RowSense::LessEqual,
                rhs: 0.,
            },
            &[],
        )?;
        for (network, group) in prepared {
            let oracle = node
                .state
                .oracles
                .iter_mut()
                .find(|o| o.network.id == network)
                .unwrap();
            if crate::master::branching::ACCUMULATED_RESOURCE_IN_PRICING {
                for &arc in group.arcs() {
                    oracle.solver.add_accumulated_resource_branch_at(
                        AccumulatedResourceBranch {
                            arc,
                            resource,
                            threshold,
                            upper,
                        },
                        oracle.index[&arc],
                    )?;
                }
            }
            oracle.resource_groups.push((shared, group));
        }
        node = super::nonlinear::refresh_row(node, shared)?;
        if crate::master::branching::ACCUMULATED_RESOURCE_IN_PRICING
            && profiles::refresh(&mut node, &self.state, &seen)?
        {
            // An original-feasible fixed path can become exactly impossible
            // under a new window even if its rounded profile passes the rule.
            node = node.with_row(
                Row {
                    sense: RowSense::LessEqual,
                    rhs: -1.,
                },
                &[],
            )?;
        }
        node.state.correction = None;
        node.state.gradient = None;
        node.warm.stabilization = None;
        Ok(node)
    }

    /// Network, appended shared row and the owned original-group restriction.
    pub fn resource_group_branches(
        &self,
    ) -> impl Iterator<Item = (i32, usize, &AccumulatedResourceGroupBranch)> {
        self.state.oracles.iter().flat_map(|o| {
            o.resource_groups
                .iter()
                .map(move |(row, g)| (o.network.id, *row, g))
        })
    }
}
