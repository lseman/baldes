//! Joint earliest schedules and exact pinned-start certificates.
use super::*;
use crate::master::numerics::ExactSum;
use std::borrow::Cow;

/// Find a joint schedule by monotone earliest-start propagation, then certify
/// every physical path with all common starts pinned simultaneously. On success
/// the routes carry those schedules. A failed witness leaves branching open.
pub(in crate::master::model) fn schedule<const D: usize>(
    state: &State<D>,
    routes: &mut [FixedRoute],
) -> Result<bool> {
    if routes.is_empty() || state.synchronized_services.is_empty() {
        return Ok(true);
    }
    let services = &state.synchronized_services;
    let mut starts: Vec<_> = services.iter().map(|s| s.domain[0] as f64).collect();
    let mut used = vec![0.; services.len()];
    let mut members = HashMap::new();
    let mut axes: HashMap<i32, Vec<usize>> = HashMap::new();
    for (i, service) in services.iter().enumerate() {
        for member in &service.definition.members {
            members.insert((member.network, member.vertex), i);
            let resources = axes.entry(member.network).or_default();
            if !resources.contains(&service.definition.resource) {
                resources.push(service.definition.resource);
            }
        }
    }
    // Only visited service vertices constrain this witness. In particular,
    // bypassing a member must preserve the positions used by coupled resources.
    let mut pins = HashSet::new();
    for fixed in routes.iter() {
        for &node in &fixed.route.route.nodes {
            let Ok(vertex) = usize::try_from(node) else {
                return Ok(false);
            };
            if let Some(&i) = members.get(&(fixed.route.network, vertex)) {
                used[i] += fixed.quantity;
                pins.insert((fixed.route.network, vertex, i));
            }
        }
    }
    if used
        .iter()
        .zip(services)
        .any(|(&n, s)| n != 0. && n != f64::from(s.definition.vehicles_required))
    {
        return Ok(false);
    }
    let active: HashSet<_> = routes.iter().map(|fixed| fixed.route.network).collect();
    let mut domains = HashMap::new();
    for oracle in &state.oracles {
        if active.contains(&oracle.network.id) {
            domains.insert(oracle.network.id, resource_groups::domain_graph(oracle)?);
        }
    }
    if services
        .iter()
        .zip(&used)
        .all(|(s, &n)| n == 0. || s.domain[0] == s.domain[1])
    {
        return schedule_at(services, routes, domains, &pins, &starts);
    }
    // A route can be visited many times as other vehicles delay its starts.
    // Resolve physical IDs and service membership once on the branch domain.
    let mut paths = Vec::with_capacity(routes.len());
    for fixed in routes.iter() {
        let Some(resources) = axes.get(&fixed.route.network) else {
            continue;
        };
        let graph = &domains[&fixed.route.network];
        let mut steps = Vec::with_capacity(fixed.route.route.arcs.len());
        for &id in &fixed.route.route.arcs {
            let Some(arc) = graph.arc_position(id).map(|p| &graph.arcs[p]) else {
                return Ok(false);
            };
            steps.push((arc, members.get(&(fixed.route.network, arc.head)).copied()));
        }
        paths.push((graph, resources, steps));
    }
    // A bounded heuristic avoids spending the node's whole budget on a
    // positive temporal cycle. The finite time-domain tree remains complete.
    for _ in 0..1024 {
        if Instant::now() >= state.deadline {
            return Ok(false);
        }
        let mut changed = false;
        for &(graph, resources, ref steps) in &paths {
            for &r in resources {
                let Some(initial) = graph.root_resource(r, true) else {
                    return Ok(false);
                };
                let mut value = ExactSum::default();
                if value.add(initial).is_none() {
                    return Ok(false);
                }
                for &(arc, member) in steps {
                    let i = member.filter(|&i| services[i].definition.resource == r);
                    let bounds = graph.vertices[arc.head].bounds[r];
                    let mut lower = bounds.lower;
                    let mut upper = bounds.upper;
                    if let Some(w) = arc.bounds[r] {
                        lower = lower.max(w.lower);
                        upper = upper.min(w.upper);
                    }
                    if let Some(i) = i {
                        lower = lower.max(starts[i]);
                        upper = upper.min(services[i].domain[1] as f64);
                    }
                    if value.add(arc.consumption[r]).is_none() {
                        return Ok(false);
                    }
                    let bounds = Window { lower, upper };
                    let windows = std::slice::from_ref(&bounds);
                    #[cfg(feature = "multi-time-windows")]
                    let windows = match graph.time_windows(arc.head, r) {
                        [] => windows,
                        intervals => intervals,
                    };
                    let mut feasible = false;
                    for interval in windows {
                        let window = Window {
                            lower: lower.max(interval.lower),
                            upper: upper.min(interval.upper),
                        };
                        match project_arrival(&mut value, window, i.is_some()) {
                            Some(true) => {
                                feasible = true;
                                break;
                            }
                            Some(false) => {}
                            None => return Ok(false),
                        }
                    }
                    if !feasible {
                        return Ok(false);
                    }
                    if let Some(i) = i {
                        // A service projection leaves an exactly represented integer.
                        let start = value.sign();
                        if start > starts[i] {
                            starts[i] = start;
                            changed = true;
                        }
                    }
                }
            }
        }
        if changed {
            continue;
        }
        return schedule_at(services, routes, domains, &pins, &starts);
    }
    Ok(false)
}

/// Project an exact arrival onto a disposable time window. A missed window
/// leaves the arrival intact for the next disjoint interval.
fn project_arrival(value: &mut ExactSum, window: Window, integer: bool) -> Option<bool> {
    if window.lower > window.upper || value.compare(window.upper)?.is_gt() {
        return Some(false);
    }
    let before = value.compare(window.lower)?.is_lt();
    let projected = if integer {
        let start = if before {
            window.lower.ceil()
        } else {
            let candidate = value.upper()?.ceil();
            // Directed rounding can cross an integer boundary.
            if value.compare(candidate - 1.)?.is_le() {
                candidate - 1.
            } else {
                candidate
            }
        };
        if start > window.upper {
            return Some(false);
        }
        start
    } else if before {
        window.lower
    } else {
        return Some(true);
    };
    *value = ExactSum::default();
    value.add(projected)?;
    Some(true)
}

fn schedule_at<const D: usize>(
    services: &[Service],
    routes: &mut [FixedRoute],
    mut domains: HashMap<i32, Cow<'_, Graph<D>>>,
    pins: &HashSet<(i32, usize, usize)>,
    starts: &[f64],
) -> Result<bool> {
    for &(network, vertex, i) in pins {
        let graph = domains
            .get_mut(&network)
            .ok_or_else(|| invalid("unknown synchronized route network"))?;
        let resource = services[i].definition.resource;
        let window = graph.vertices[vertex].bounds[resource];
        if starts[i] < window.lower || starts[i] > window.upper {
            return Ok(false);
        }
        if window.lower != starts[i] || window.upper != starts[i] {
            graph
                .to_mut()
                .set_bounds(vertex, resource, starts[i], starts[i])?;
        }
    }
    let lookups: HashMap<_, _> = domains
        .iter()
        .map(|(&id, domain)| (id, domain.arc_lookup()))
        .collect();
    for fixed in routes {
        let lookup = &lookups[&fixed.route.network];
        if lookup.exact_route_feasible(&fixed.route.route).is_none() {
            return Ok(false);
        }
        let Some(route) = lookup.elementary_route(&fixed.route.route.arcs)? else {
            return Ok(false);
        };
        fixed.route.route.resources = route.resources;
        fixed.route.route.resource_profile = route.resource_profile;
    }
    Ok(true)
}

#[cfg(test)]
#[path = "../../../../tests/unit/master/model/synchronization_windows.rs"]
mod tests;
