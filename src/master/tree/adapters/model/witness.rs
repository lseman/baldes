//! Replay integer solutions against the original network model.
use super::*;

pub(in crate::master::model) fn replay_integer_witness<const D: usize>(
    state: &State<D>,
    master: &ClpMaster,
    metadata: impl Fn(usize) -> Option<i32>,
    tolerance: f64,
) -> Result<Option<IntegerWitness>> {
    if !master.solved() {
        return Ok(None);
    }
    let mut routes = state.fixed_routes.clone();
    let mut master_values: Vec<_> = state.master_variables.iter().map(|v| (v.id, 0.)).collect();
    for (column, &value) in master.values().iter().enumerate() {
        let tag = metadata(column);
        let static_variable = tag.and_then(master_variables::decode);
        let continuous = match static_variable {
            Some((index, _)) => match state.master_variables.get(index) {
                Some(variable) => !variable.integer,
                None => return Ok(None),
            },
            None => false,
        };
        let quantity = if continuous { value } else { value.round() };
        if !value.is_finite()
            || (value - quantity).abs() > tolerance
            || !(0. ..=9_007_199_254_740_992.).contains(&quantity)
        {
            return Ok(None);
        }
        if quantity == 0. {
            continue;
        }
        if quantity > master.upper[column] {
            return Ok(None);
        }
        let Some(tag) = tag.filter(|tag| *tag != -1) else {
            return Ok(None);
        };
        if let Some((index, sign)) = static_variable {
            master_values[index].1 += sign * quantity;
            continue;
        }
        let Some(route) = usize::try_from(tag)
            .ok()
            .and_then(|tag| state.routes.get(tag))
        else {
            return Ok(None);
        };
        routes.push(FixedRoute {
            route: route.as_ref().clone(),
            quantity,
        });
    }
    scheduled_witness(state, routes, master_values)
}

pub(super) fn retained_witness<const D: usize>(
    node: &NodeSnapshot<D>,
) -> Result<Option<IntegerWitness>> {
    let Some(witness) = &node.state.pricing_witness else {
        return Ok(None);
    };
    let (_, mut routes, mut values) = witness.clone();
    Ok(validate_routes(&node.state, &mut routes, &mut values)?
        .map(|objective| (objective, routes, values)))
}

fn scheduled_witness<const D: usize>(
    state: &State<D>,
    mut routes: Vec<FixedRoute>,
    mut master_values: Vec<(i32, f64)>,
) -> Result<Option<IntegerWitness>> {
    Ok(validate_routes(state, &mut routes, &mut master_values)?
        .map(|objective| (objective, routes, master_values)))
}

/// Route-only candidates imply the served decisions of synchronized services.
/// The coverage rows and the joint schedule still certify every selected copy.
pub(super) fn route_master_values<const D: usize>(
    state: &State<D>,
    routes: &[FixedRoute],
) -> Vec<(i32, f64)> {
    let mut values: Vec<_> = state.master_variables.iter().map(|v| (v.id, 0.)).collect();
    if !state.synchronized_services.is_empty() {
        let visits: HashSet<_> = routes
            .iter()
            .flat_map(|fixed| {
                fixed
                    .route
                    .route
                    .nodes
                    .iter()
                    .filter_map(|&v| usize::try_from(v).ok().map(|v| (fixed.route.network, v)))
            })
            .collect();
        for service in &state.synchronized_services {
            if service
                .definition
                .members
                .iter()
                .any(|m| visits.contains(&(m.network, m.vertex)))
            {
                if let Some((_, value)) =
                    values.iter_mut().find(|(id, _)| *id == service.variable())
                {
                    *value = 1.;
                }
            }
        }
    }
    values
}

pub(super) fn external_witness<const D: usize>(
    state: &State<D>,
    routes: Vec<FixedRoute>,
    values: Vec<(i32, f64)>,
) -> Result<Option<IntegerWitness>> {
    let Some((cost, mut routes, values)) = scheduled_witness(state, routes, values)? else {
        return Ok(None);
    };
    // The objective and the per-route costs reported to callers must both
    // come from the model. External heuristics can carry stale pricing costs.
    for fixed in &mut routes {
        let oracle = state
            .oracles
            .iter()
            .find(|o| o.network.id == fixed.route.network)
            .ok_or_else(|| invalid("unknown witness network"))?;
        let cost = original_costs::route_cost(oracle, &fixed.route.route)?;
        fixed.route.route.cost = cost;
        fixed.route.route.original_cost = cost;
    }
    Ok(Some((cost, routes, values)))
}

pub(in crate::master::model) fn validate_routes<const D: usize>(
    state: &State<D>,
    routes: &mut [FixedRoute],
    master_values: &mut [(i32, f64)],
) -> Result<Option<f64>> {
    if !synchronization::schedule(state, routes)? {
        return Ok(None);
    }
    if !includes_fixed_routes(&state.fixed_routes, routes) {
        return Ok(None);
    }
    let Some((mut rows, mut objective, counts)) = bounds::witness_contributions(state, routes)?
    else {
        return Ok(None);
    };
    // Theta variables only reflect the optimality cuts separated so far. An
    // integer route set must pay its exact recourse: raise each anchor's
    // Theta to at least its routes' exact excess, so the cut rows hold and the
    // claimed objective bounds the true cost.
    if let Some(theta) = separation::recourse_theta(state, routes)? {
        for (id, excess) in theta {
            match master_values.iter_mut().find(|(v, _)| *v == id) {
                Some((_, value)) => *value = value.max(excess),
                None => return Ok(None),
            }
        }
    }
    if !master_variables::witness(state, master_values, &mut rows, &mut objective) {
        return Ok(None);
    }
    for (activity, row) in rows.iter().zip(&state.shared_rows) {
        let Some(order) = activity.compare(row.rhs) else {
            return Ok(None);
        };
        if match row.sense {
            RowSense::Equal => !order.is_eq(),
            RowSense::LessEqual => order.is_gt(),
            RowSense::GreaterEqual => order.is_lt(),
        } {
            return Ok(None);
        }
    }
    for (count, oracle) in counts.iter().zip(&state.oracles) {
        let bounds = oracle.total_multiplicity;
        if count
            .compare(bounds.lower)
            .is_none_or(|order| order.is_lt())
            || bounds.upper.is_finite()
                && count
                    .compare(bounds.upper)
                    .is_none_or(|order| order.is_gt())
        {
            return Ok(None);
        }
    }
    let Some(objective) = objective.upper() else {
        return Ok(None);
    };
    Ok(Some(objective))
}

fn includes_fixed_routes(required: &[FixedRoute], routes: &[FixedRoute]) -> bool {
    // Internally reconstructed solutions begin with the fixed routes. This
    // common case also covers synchronized witnesses with updated profiles.
    if required.len() <= routes.len()
        && required.iter().zip(routes).all(|(fixed, supplied)| {
            fixed.quantity <= supplied.quantity
                && fixed.route.same_path_and_selection(&supplied.route)
        })
    {
        return true;
    }
    // External witnesses may reorder, combine or split copies. As in
    // fix_route, selected coupled values distinguish copies of the same path.
    fn key(route: &NetworkRoute) -> (i32, &[i32], Vec<(usize, u64)>) {
        let values = route
            .route
            .coupled_values
            .iter()
            .map(|&(resource, value)| (resource, if value == 0. { 0 } else { value.to_bits() }))
            .collect();
        (route.network, &route.route.arcs, values)
    }
    let mut balances = HashMap::new();
    for fixed in required {
        if balances
            .entry(key(&fixed.route))
            .or_insert_with(crate::master::numerics::ExactSum::default)
            .add(-fixed.quantity)
            .is_none()
        {
            return false;
        }
    }
    for supplied in routes {
        if let Some(balance) = balances.get_mut(&key(&supplied.route)) {
            if balance.add(supplied.quantity).is_none() {
                return false;
            }
        }
    }
    balances.values().all(|balance| balance.sign() >= 0.)
}

pub(super) fn physical_nodes<const D: usize>(
    graph: &Graph<D>,
    arcs: &[i32],
    position: impl Fn(i32) -> Option<usize>,
) -> Option<Vec<i32>> {
    let mut at = graph.source;
    let mut nodes = Vec::with_capacity(arcs.len() + 1);
    nodes.push(i32::try_from(at).ok()?);
    for &id in arcs {
        let arc = graph.arcs.get(position(id)?)?;
        if arc.tail != at || at == graph.sink || arc.head == graph.source {
            return None;
        }
        at = arc.head;
        nodes.push(i32::try_from(at).ok()?);
    }
    (at == graph.sink).then_some(nodes)
}

pub(super) fn prepare_initial_routes<const D: usize>(
    start: &Start<D>,
    cost: f64,
    routes: &mut [FixedRoute],
) -> Result<()> {
    if !cost.is_finite() {
        return Err(invalid("initial solution cost"));
    }
    for fixed in routes.iter_mut() {
        if !lifecycle::valid_route_quantity(fixed.quantity, true) {
            return Err(invalid(
                "initial tree solution requires positive integer route quantities",
            ));
        }
        let arcs = &fixed.route.route.arcs;
        let nodes = match start {
            Start::Fresh(problem, _) => {
                let network = problem
                    .networks
                    .iter()
                    .find(|n| n.id == fixed.route.network)
                    .ok_or_else(|| invalid("initial solution network"))?;
                physical_nodes(&network.graph, arcs, |id| network.graph.arc_position(id))
            }
            Start::Snapshot(node) => {
                let oracle = node
                    .state
                    .oracles
                    .iter()
                    .find(|o| o.network.id == fixed.route.network)
                    .ok_or_else(|| invalid("initial solution network"))?;
                physical_nodes(&oracle.network.graph, arcs, |id| {
                    oracle.index.get(&id).copied()
                })
            }
        }
        .ok_or_else(|| invalid("invalid initial solution arc path"))?;
        fixed.route.route.nodes = nodes;
    }
    if let Start::Snapshot(node) = start {
        if !includes_fixed_routes(&node.state.fixed_routes, routes) {
            return Err(invalid("initial solution omits fixed route copies"));
        }
    }
    Ok(())
}

pub(super) fn install_initial<const D: usize>(
    state: &State<D>,
    supplied_cost: f64,
    routes: Vec<FixedRoute>,
    result: &mut ModelTreeOutput,
) -> Result<()> {
    let master_values = route_master_values(state, &routes);
    let (cost, routes, values) = external_witness(state, routes, master_values)?
        .ok_or_else(|| invalid("initial tree solution is not feasible in the original model"))?;
    if cost > supplied_cost + 1e-6 + 1e-10 * cost.abs().max(supplied_cost.abs()) {
        return Err(invalid(
            "initial tree solution objective understates its replayed cost",
        ));
    }
    if cost <= result.incumbent {
        result.incumbent = cost;
        result.routes = routes;
        result.master_values = values;
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../../../../tests/unit/master/tree/witness_tests.rs"]
mod tests;
