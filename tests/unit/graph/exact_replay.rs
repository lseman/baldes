use super::*;
use std::time::{Duration, Instant};

fn grouped_path() -> Graph<2> {
    let mut graph = Graph::new(3, 0).unwrap();
    graph.add_elementarity_set(&[1]).unwrap();
    graph.add_arc_with_id(21, 0, 1, 0.).unwrap();
    graph.add_arc_with_id(47, 1, 2, 0.).unwrap();
    graph.arc_mut(21).unwrap().elements = vec![0, 0];
    graph
}

#[test]
fn sparse_certificate_counts_same_transition_duplicates_once_and_rejects_later_visits() {
    let mut graph = grouped_path();
    let route = graph.elementary_route(&[21, 47]).unwrap().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    assert_eq!(
        graph
            .arc_lookup()
            .exact_route_feasibility_with_budget(&route, &mut 100, deadline),
        Some(true)
    );
    graph.arc_mut(47).unwrap().elements.push(0);
    assert!(graph.elementary_route(&route.arcs).unwrap().is_none());
    assert_eq!(graph.exact_route_feasibility(&route), Some(false));
}

#[test]
fn missing_vertex_data_is_unknown_during_certification() {
    let mut graph = grouped_path();
    let mut route = graph.elementary_route(&[21, 47]).unwrap().unwrap();
    graph.arc_mut(21).unwrap().head = 8;
    route.nodes[1] = 8;
    assert!(graph.elementary_route(&route.arcs).unwrap().is_none());
    assert_eq!(graph.exact_route_feasibility(&route), None);
}

fn resource_chain(increments: &[f64], upper: f64) -> (Graph<2>, Route) {
    let mut graph = Graph::new(increments.len() + 1, 1).unwrap();
    graph.edit().initial[0] = Some(0.);
    for v in 0..graph.vertices.len() {
        graph.set_bounds(v, 0, 0., upper).unwrap();
    }
    let arcs: Vec<_> = (0..increments.len())
        .map(|v| graph.add_arc(v, v + 1, 1.).unwrap())
        .collect();
    // Capture a witness with stale profiles before setting the real consumptions.
    let route = graph.elementary_route(&arcs).unwrap().unwrap();
    for (arc, &increment) in graph.edit().arcs.iter_mut().zip(increments) {
        arc.consumption[0] = increment;
    }
    (graph, route)
}

#[test]
fn exact_replay_resolves_both_directions_of_resource_roundoff() {
    let (graph, route) = resource_chain(&[1., f64::EPSILON / 2.], 1.);
    assert!(graph.elementary_route(&route.arcs).unwrap().is_some());
    assert_eq!(graph.exact_route_feasibility(&route), Some(false));
    let delta = 3. * 2f64.powi(-53);
    let (graph, route) = resource_chain(&[1., delta, delta], f64::from_bits(1f64.to_bits() + 3));
    assert!(graph.elementary_route(&route.arcs).unwrap().is_none());
    assert_eq!(graph.exact_route_feasible(&route), Some(()));
}

#[test]
fn exact_replay_distinguishes_waiting_from_equality_and_intersects_arc_windows() {
    let (mut graph, route) = resource_chain(&[0., 0.], f64::MAX);
    graph.edit().initial[0] = Some(-f64::MAX);
    graph.set_bounds(0, 0, -f64::MAX, -f64::MAX).unwrap();
    for v in [1, 2] {
        graph.set_bounds(v, 0, f64::MAX, f64::MAX).unwrap();
    }
    assert_eq!(graph.exact_route_feasibility(&route), Some(true));
    graph.edit().resources[0] = crate::graph::ResourceKind::Equality;
    assert_eq!(graph.exact_route_feasibility(&route), Some(false));

    let (mut graph, route) = resource_chain(&[0.7, 0.3], 2.);
    graph.arc_mut(0).unwrap().bounds[0] = Some(crate::Window::new(1., 1.).unwrap());
    assert_eq!(graph.exact_route_feasibility(&route), Some(true));
    graph.set_bounds(2, 0, 0., 1.).unwrap();
    assert_eq!(graph.exact_route_feasibility(&route), Some(false));
}

#[cfg(feature = "multi-time-windows")]
#[test]
fn exact_replay_waits_across_window_gaps_and_checks_arc_intersections() {
    let (mut graph, route) = resource_chain(&[4., 2.], 20.);
    graph
        .set_time_windows(
            1,
            0,
            &[
                crate::Window::new(0., 2.).unwrap(),
                crate::Window::new(8., 12.).unwrap(),
            ],
        )
        .unwrap();
    assert_eq!(graph.exact_route_feasibility(&route), Some(true));
    graph.set_bounds(2, 0, 0., 9.).unwrap();
    assert_eq!(graph.exact_route_feasibility(&route), Some(false));
    graph.set_bounds(2, 0, 0., 20.).unwrap();
    graph.arc_mut(0).unwrap().bounds[0] = Some(crate::Window::new(3., 7.).unwrap());
    assert_eq!(graph.exact_route_feasibility(&route), Some(false));
}

#[test]
fn signed_increments_preserve_waiting_and_exact_cancellation() {
    let (mut graph, route) = resource_chain(&[0.5, -0.75, 0.25], 2.);
    assert_eq!(graph.exact_route_feasibility(&route), Some(true));
    graph.set_bounds(2, 0, 1., 2.).unwrap();
    graph.set_bounds(3, 0, 0., 1.).unwrap();
    assert_eq!(graph.exact_route_feasibility(&route), Some(false));
    graph.edit().resources[0] = crate::graph::ResourceKind::Equality;
    assert_eq!(graph.exact_route_feasibility(&route), Some(false));

    let (mut graph, route) = resource_chain(&[1., f64::EPSILON / 2., -1.], 2.);
    graph.set_bounds(3, 0, 0., 0.).unwrap();
    assert!(graph.elementary_route(&route.arcs).unwrap().is_some());
    assert_eq!(graph.exact_route_feasibility(&route), Some(false));
}
