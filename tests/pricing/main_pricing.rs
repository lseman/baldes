use baldes::graph::ng::{NgMask, PreparedNg, NG_MEMORY_CAPACITY};
use baldes::labeling::{extend_resources, NO_ROUTE_COST};
use baldes::{price, Controls, Graph, ResourceKind};
use std::time::Duration;

fn graph(nodes: usize, resources: usize, arcs: &[(usize, usize, f64, f64)]) -> Graph<2> {
    let mut g = Graph::<2>::new(nodes, resources).unwrap();
    for &(tail, head, cost, use_) in arcs {
        let a = g.add_arc(tail, head, cost).unwrap();
        if resources != 0 {
            g.arc_mut(a).unwrap().consumption[0] = use_;
        }
    }
    if resources != 0 {
        for v in 0..nodes {
            g.set_bounds(v, 0, 0., 4.).unwrap();
        }
    }
    g
}
fn cycle_graph() -> Graph<2> {
    graph(
        5,
        1,
        &[
            (0, 1, 3., 1.),
            (1, 4, -8., 1.),
            (0, 2, -10., 5.),
            (2, 4, 0., 5.),
            (1, 2, -1., 1.),
            (2, 1, -1., 1.),
        ],
    )
}

#[test]
fn designated_main_disposable_resource_requires_monotone_consumption() {
    let mut g = Graph::<2>::new(2, 1).unwrap();
    g.edit().main_resource = Some(0);
    let arc = g.add_arc(0, 1, -1.).unwrap();
    g.arc_mut(arc).unwrap().consumption[0] = -1.;
    assert!(price(&g, &Controls::default())
        .unwrap_err()
        .to_string()
        .contains("main disposable resource"));
}

#[test]
fn cpp_cycle_fixture_and_reconstruction() {
    let result = price(&cycle_graph(), &Controls::default()).unwrap();
    let best = &result.columns[0];
    assert_eq!(best.nodes, [0, 1, 2, 1, 4]);
    assert_eq!(best.arcs, [0, 4, 5, 1]);
    assert_eq!(best.cost, -7.);
    assert_eq!(best.resources, [4.]);
    assert!(result.exact);
}
#[test]
fn ng_memory_and_full_elementarity_prevent_repeated_visits() {
    let mut g = cycle_graph();
    g.set_ng(1, &[1, 2]).unwrap();
    g.set_ng(2, &[1, 2]).unwrap();
    let result = price(&g, &Controls::default()).unwrap();
    assert_eq!(result.minimum_reduced_cost, -5.);
    g.edit().elementary = true;
    assert_eq!(
        price(&g, &Controls::default()).unwrap().columns[0].nodes,
        [0, 1, 4]
    );
}
#[test]
fn waiting_and_equality_are_different_transitions() {
    let mut g = graph(3, 1, &[(0, 1, -2., 1.), (1, 2, -3., 1.)]);
    g.set_bounds(1, 0, 3., 4.).unwrap();
    assert_eq!(
        price(&g, &Controls::default()).unwrap().columns[0].resources,
        [4.]
    );
    g.edit().resources[0] = ResourceKind::Equality;
    assert!(price(&g, &Controls::default()).unwrap().columns.is_empty());
}
#[test]
fn backward_resource_clipping_happens_before_subtraction() {
    let mut g = graph(3, 1, &[(0, 1, -2., 1.), (1, 2, -3., 1.)]);
    g.set_bounds(0, 0, 0., 2.).unwrap();
    g.set_bounds(1, 0, 0., 3.).unwrap();
    assert_eq!(
        extend_resources(&g, &g.arcs[0], [4., 0.], false),
        Some([2., 0.].into())
    );
    g.edit().resources[0] = ResourceKind::Equality;
    assert!(extend_resources(&g, &g.arcs[0], [4., 0.], false).is_none());
}
#[test]
fn sparse_physical_ids_never_index_label_or_arc_vectors() {
    let mut g = Graph::<2>::new(3, 0).unwrap();
    g.add_arc_with_id(100, 0, 1, -3.).unwrap();
    g.add_arc_with_id(7000, 1, 2, 1.).unwrap();
    assert_eq!(
        price(&g, &Controls::default()).unwrap().columns[0].arcs,
        [100, 7000]
    );
}
#[test]
fn dominance_is_local_to_a_vertex_and_preserves_cost_resource_tradeoffs() {
    let g = graph(
        5,
        1,
        &[
            (0, 1, -10., 3.),
            (0, 2, -1., 1.),
            (2, 1, 0., 1.),
            (1, 4, -3., 2.),
        ],
    );
    let r = price(&g, &Controls::default()).unwrap();
    assert_eq!(r.columns[0].nodes, [0, 2, 1, 4]);
    assert_eq!(r.columns[0].cost, -4.);
}
#[test]
fn label_limit_and_time_fail_without_partial_exact_results() {
    let g = cycle_graph();
    let c = Controls {
        max_labels: 2,
        ..Controls::default()
    };
    assert!(price(&g, &c).unwrap_err().message.contains("label limit"));
    let c = Controls {
        time_limit: Duration::ZERO,
        ..Controls::default()
    };
    assert!(price(&g, &c).unwrap_err().message.contains("time limit"));
    assert_eq!(
        price(&g, &Controls::default())
            .unwrap()
            .minimum_reduced_cost,
        -7.
    );
}
#[test]
fn zero_resource_negative_cycle_is_budgeted_not_certified() {
    let g = graph(
        4,
        0,
        &[
            (0, 1, 0., 0.),
            (1, 2, -1., 0.),
            (2, 1, -1., 0.),
            (2, 3, 0., 0.),
        ],
    );
    assert!(price(
        &g,
        &Controls {
            max_labels: 100,
            ..Controls::default()
        }
    )
    .is_err());
}
#[test]
fn hop_bound_is_part_of_dominance() {
    let g = graph(
        5,
        0,
        &[
            (0, 1, 0., 0.),
            (1, 2, -10., 0.),
            (0, 2, 1., 0.),
            (2, 3, 0., 0.),
            (3, 4, 0., 0.),
        ],
    );
    let r = price(
        &g,
        &Controls {
            max_route_arcs: Some(3),
            ..Controls::default()
        },
    )
    .unwrap();
    assert_eq!(r.columns[0].nodes, [0, 2, 3, 4]);
    assert_eq!(r.columns[0].cost, 1.);
}
#[test]
fn repricing_is_transactional_and_previous_routes_are_owned() {
    let mut g = graph(3, 0, &[(0, 1, 1., 0.), (1, 2, 1., 0.), (0, 2, 3., 0.)]);
    let saved = price(&g, &Controls::default()).unwrap().columns[0].clone();
    g.update_reduced_costs(&[1., 1., 3.], &[0., 5., 0.], true)
        .unwrap();
    assert_eq!(
        price(&g, &Controls::default())
            .unwrap()
            .minimum_reduced_cost,
        -3.
    );
    assert!(g
        .update_reduced_costs(&[1., 1., 3.], &[0., f64::NAN, 0.], true)
        .is_err());
    assert_eq!(
        price(&g, &Controls::default())
            .unwrap()
            .minimum_reduced_cost,
        -3.
    );
    assert_eq!(saved.cost, 2.);
}
#[test]
fn ng_memory_capacity_follows_the_compiled_width() {
    let cap = NG_MEMORY_CAPACITY;
    assert_eq!(cap, NgMask::BITS as usize - 1);
    let mut g = graph(cap + 3, 0, &[]);
    let customers: Vec<_> = (1..=cap + 1).collect();
    g.set_ng(1, &customers[..cap]).unwrap();
    assert!(PreparedNg::new(&g).is_ok());
    g.set_ng(1, &customers).unwrap();
    assert!(PreparedNg::new(&g).is_err());
}
#[test]
fn highest_live_ng_coordinate_forbids_repeated_visits() {
    // Customers 1..=cap; `cap` takes the highest live local coordinate of
    // vertices 1 and cap, and the cycle cap -> 1 -> cap must be rejected.
    let cap = NG_MEMORY_CAPACITY;
    let sink = cap + 1;
    let mut g = graph(
        cap + 2,
        1,
        &[
            (0, cap, -1., 1.),
            (cap, 1, -1., 1.),
            (1, cap, -1., 1.),
            (cap, sink, 0., 1.),
            (1, sink, 0., 1.),
        ],
    );
    assert_eq!(
        price(&g, &Controls::default())
            .unwrap()
            .minimum_reduced_cost,
        -3.
    );
    let customers: Vec<_> = (1..=cap).collect();
    g.set_ng(1, &customers).unwrap();
    g.set_ng(cap, &customers).unwrap();
    let result = price(&g, &Controls::default()).unwrap();
    assert_eq!(result.minimum_reduced_cost, -2.);
    assert_eq!(result.columns[0].nodes, [0, cap as i32, 1, sink as i32]);
}
#[test]
fn grouped_elements_forbid_different_vertices_with_the_same_element() {
    let mut g = graph(
        4,
        0,
        &[
            (0, 1, -3., 0.),
            (1, 2, -3., 0.),
            (2, 3, 0., 0.),
            (1, 3, 1., 0.),
        ],
    );
    g.add_elementarity_set(&[1, 2]).unwrap();
    g.edit().elementary = true;
    assert_eq!(
        price(&g, &Controls::default()).unwrap().columns[0].nodes,
        [0, 1, 3]
    );
}
#[test]
fn arc_elements_are_checked_and_remembered() {
    let mut g = graph(
        4,
        0,
        &[
            (0, 1, -3., 0.),
            (1, 2, -3., 0.),
            (2, 3, 0., 0.),
            (1, 3, 1., 0.),
        ],
    );
    g.add_arc_elementarity_set(&[0, 1]).unwrap();
    assert_eq!(
        price(&g, &Controls::default()).unwrap().columns[0].nodes,
        [0, 1, 3]
    );
}
#[test]
fn input_validation_precedes_search_and_ignores_no_resources() {
    assert!(Graph::<2>::new(0, 0).is_err());
    assert!(Graph::<2>::new(3, 3).is_err());
    let mut g = graph(2, 1, &[(0, 1, 0., 1.)]);
    g.edit().arcs[0].consumption[0] = f64::NAN;
    assert!(price(&g, &Controls::default()).is_err());
    g.edit().arcs[0].consumption[0] = -1.;
    assert!(price(&g, &Controls::default()).is_err());
    g.edit().arcs[0].consumption[0] = 1.;
    g.edit().source = g.sink;
    assert!(price(&g, &Controls::default()).is_err());
}

// Independent complete walk enumeration: no dominance, queues, NG tables or
// predecessor machinery shared with the implementation under test.
fn oracle(g: &Graph<2>) -> Option<f64> {
    fn walk(
        g: &Graph<2>,
        v: usize,
        q: [f64; 2],
        seen: u64,
        cost: f64,
        depth: usize,
        best: &mut Option<f64>,
    ) {
        if v == g.sink {
            if best.is_none_or(|b| cost < b) {
                *best = Some(cost);
            }
            return;
        }
        if depth >= 6 {
            return;
        }
        for a in &g.arcs {
            if a.tail != v || a.head == g.source || (g.elementary && seen & (1 << a.head) != 0) {
                continue;
            }
            let mut next = q;
            let mut feasible = true;
            for (r, value) in next.iter_mut().enumerate().take(g.resources.len()) {
                *value += a.consumption[r];
                let w = g.vertices[a.head].bounds[r];
                if *value < w.lower {
                    if g.resources[r] == ResourceKind::Equality {
                        feasible = false;
                        break;
                    }
                    *value = w.lower;
                }
                if *value > w.upper {
                    feasible = false;
                    break;
                }
            }
            if feasible {
                walk(
                    g,
                    a.head,
                    next,
                    seen | (1 << a.head),
                    cost + a.reduced_cost,
                    depth + 1,
                    best,
                );
            }
        }
    }
    let mut best = None;
    let mut q = [0.; 2];
    for (r, value) in q.iter_mut().enumerate().take(g.resources.len()) {
        *value = g.vertices[g.source].bounds[r].lower;
    }
    walk(g, g.source, q, 1 << g.source, 0., 0, &mut best);
    best
}
#[test]
fn randomized_small_graphs_match_independent_complete_enumeration() {
    let mut rng = baldes::rng::Xoroshiro128Plus::from_seed(0x9e3779b97f4a7c15u64);
    for case in 0..160 {
        let mut next = || rng.next() >> 32;
        let mut g = Graph::<2>::new(6, 2).unwrap();
        g.edit().elementary = case >= 80;
        if case % 3 == 0 {
            g.edit().resources[1] = ResourceKind::Equality;
        }
        for v in 0..6 {
            g.set_bounds(v, 0, if v == 0 { 0. } else { (next() % 3) as f64 }, 5.)
                .unwrap();
            g.set_bounds(v, 1, 0., 4.).unwrap();
        }
        for tail in 0..5 {
            for head in 1..6 {
                if tail == head || (!g.elementary && head <= tail) || next() % 3 == 0 {
                    continue;
                }
                let a = g
                    .add_arc(tail, head, (next() % 21) as f64 / 4. - 3.)
                    .unwrap();
                g.arc_mut(a).unwrap().consumption = [1., (next() % 2) as f64].into();
            }
        }
        let expected = oracle(&g);
        let actual = price(&g, &Controls::default()).unwrap();
        match expected {
            Some(cost) => assert!(
                (cost - actual.minimum_reduced_cost).abs() < 1e-12,
                "case {case}: {cost} vs {}",
                actual.minimum_reduced_cost
            ),
            None => assert!(actual.columns.is_empty(), "case {case}"),
        }
        for route in &actual.columns {
            assert_eq!(route.nodes.first(), Some(&(g.source as i32)));
            assert_eq!(route.nodes.last(), Some(&(g.sink as i32)));
            assert_eq!(route.nodes.len(), route.arcs.len() + 1);
            let replay: f64 = route
                .arcs
                .iter()
                .map(|id| g.arcs.iter().find(|a| a.id == *id).unwrap().reduced_cost)
                .sum();
            assert_eq!(replay, route.cost);
        }
    }
}

fn scalar_dimensions_fixture<const D: usize>() -> Graph<D> {
    let dimensions = D;
    let mut g = Graph::<D>::new(6, dimensions).unwrap();
    g.edit().elementary = true;
    for v in 0..6 {
        for r in 0..dimensions {
            g.set_bounds(v, r, 0., 10.).unwrap();
        }
    }
    // At vertex 3, the cheaper prefix consumes too much of the last resource
    // to reach the sink. Dominance must retain the more expensive prefix.
    for (u, v, cost, use_) in [
        (0, 1, -9., 8.),
        (1, 3, 0., 0.),
        (0, 2, -5., 2.),
        (2, 3, 0., 0.),
        (3, 4, 0., 0.),
        (4, 5, 0., 4.),
    ] {
        let id = g.add_arc(u, v, cost).unwrap();
        g.arc_mut(id).unwrap().consumption[dimensions - 1] = use_;
    }
    g
}

#[test]
fn all_scalar_dimensions_participate_in_dominance_and_reconstruction() {
    use baldes::labeling::engine::{EngineControls, LabelingEngine};
    use baldes::pricing::phases::Phase;
    fn check<const D: usize>() {
        let dimensions = D;
        let mut g = scalar_dimensions_fixture::<D>();
        for main in [0, dimensions - 1] {
            g.edit().main_resource = Some(main);
            for bidirectional in [false, true] {
                let mut engine = LabelingEngine::prepare(
                    &g,
                    EngineControls {
                        bidirectional,
                        ..Default::default()
                    },
                    Phase {
                        check_ng: true,
                        jump_arcs: true,
                        labels_per_bucket: i64::MAX,
                    },
                )
                .unwrap();
                let result = engine.solve(&g, &Controls::default()).unwrap();
                assert_eq!(
                    result.minimum_reduced_cost, -5.,
                    "dimensions={dimensions}, main={main}, bidirectional={bidirectional}"
                );
                let route = &result.columns[0];
                assert_eq!(route.nodes, [0, 2, 3, 4, 5]);
                assert_eq!(route.resources.len(), dimensions);
                assert_eq!(route.resources[dimensions - 1], 6.);
                assert!(route
                    .resource_profile
                    .iter()
                    .all(|state| state.len() == dimensions));
            }
        }
    }
    check::<3>();
    check::<4>();
    check::<9>();
}

#[test]
fn extra_equality_resources_and_arc_windows_are_enforced() {
    let mut g = scalar_dimensions_fixture::<4>();
    g.edit().resources[3] = ResourceKind::Equality;
    g.set_bounds(g.sink, 3, 6., 6.).unwrap();
    let result = price(&g, &Controls::default()).unwrap();
    assert_eq!(result.minimum_reduced_cost, -5.);
    g.edit().arcs.last_mut().unwrap().bounds[3] = Some(baldes::Window::new(7., 8.).unwrap());
    assert!(price(&g, &Controls::default()).unwrap().columns.is_empty());
}

#[test]
fn general_dimensions_match_independent_dag_path_search() {
    // Exhaustive search intentionally uses separate scalar transition code.
    fn visit<const D: usize>(g: &Graph<D>, vertex: usize, q: &[f64], cost: f64, best: &mut f64) {
        if vertex == g.sink {
            *best = best.min(cost);
            return;
        }
        for a in g.arcs.iter().filter(|a| a.tail == vertex) {
            let mut next = q.to_vec();
            let mut feasible = true;
            for r in 0..g.resources.len() {
                let w = g.vertices[a.head].bounds[r];
                next[r] = (next[r] + a.consumption[r]).max(w.lower);
                if next[r] > w.upper {
                    feasible = false;
                    break;
                }
            }
            if feasible {
                visit(g, a.head, &next, cost + a.cost, best);
            }
        }
    }
    fn check<const D: usize>() {
        let dimensions = D;
        let mut rng = baldes::rng::Xoroshiro128Plus::from_seed(739u64);
        for _ in 0..20 {
            let mut next = || rng.next() >> 32;
            let mut g = Graph::<D>::new(7, dimensions).unwrap();
            for v in 0..7 {
                for r in 0..dimensions {
                    g.set_bounds(v, r, 0., 8.).unwrap();
                }
            }
            for u in 0..6 {
                for v in u + 1..7 {
                    let id = g.add_arc(u, v, (next() % 17) as f64 - 9.).unwrap();
                    for r in 0..dimensions {
                        g.arc_mut(id).unwrap().consumption[r] = (next() % 5) as f64;
                    }
                }
            }
            let mut best = NO_ROUTE_COST;
            visit(&g, 0, &vec![0.; dimensions], 0., &mut best);
            let actual = price(&g, &Controls::default()).unwrap();
            assert_eq!(actual.minimum_reduced_cost, best, "dimensions={dimensions}");
        }
    }
    check::<3>();
    check::<5>();
    check::<8>();
}

#[test]
fn general_dimensions_work_with_cuts_enumeration_and_path_domains() {
    use baldes::cuts::state::LimitedInput;
    use baldes::enumeration::{
        CompleteCanonicalPaths, CompleteResourceRelaxation, Enumeration, PathDomainLimits,
    };
    use baldes::labeling::engine::{EngineControls, LabelingEngine};
    use baldes::pricing::phases::Phase;
    let g = scalar_dimensions_fixture::<5>();
    let canonical = CompleteCanonicalPaths::collect(&g, PathDomainLimits::default()).unwrap();
    assert_eq!(canonical.paths().len(), 1);
    assert!(canonical.paths()[0]
        .resource_profile()
        .iter()
        .all(|q| q.len() == 5));
    let relaxed = CompleteResourceRelaxation::collect(&g, PathDomainLimits::default()).unwrap();
    assert_eq!(relaxed.paths().len(), 1);
    let phase = Phase {
        check_ng: true,
        jump_arcs: true,
        labels_per_bucket: i64::MAX,
    };
    for bidirectional in [false, true] {
        let mut engine = LabelingEngine::prepare(
            &g,
            EngineControls {
                bidirectional,
                ..Default::default()
            },
            phase,
        )
        .unwrap();
        let cut = LimitedInput {
            covering: false,
            type2: false,
            arc_memory: false,
            denominator: 2,
            dual: 2.,
            vertex_coefficient: vec![0, 0, 1, 1, 0, 0],
            arc_coefficient: Default::default(),
            memory_vertices: (0..6).collect(),
            memory_arcs: Default::default(),
        };
        assert!(engine.load_cuts(&g, vec![cut], vec![]));
        let result = engine.solve(&g, &Controls::default()).unwrap();
        assert_eq!(result.minimum_reduced_cost, -3.);
    }
    let engine = LabelingEngine::prepare(&g, EngineControls::default(), phase).unwrap();
    let controls = baldes::enumeration::Controls {
        cutoff: 1.,
        preserve_arc_paths: true,
        ..Default::default()
    };
    let paths = Enumeration::run(&g, &engine.grid, &controls, None)
        .unwrap()
        .paths
        .routes(&g)
        .unwrap();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].resources[4], 6.);
    let paths = Enumeration::run_directional(&g, &engine.grid, &controls, |_, _| true)
        .unwrap()
        .paths
        .routes(&g)
        .unwrap();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].resources[4], 6.);
}

#[test]
fn models_cannot_exceed_their_compiled_capacity() {
    assert!(Graph::<4>::new(3, 5).is_err());
    let mut g = Graph::<4>::new(3, 4).unwrap();
    assert!(g.add_resource(ResourceKind::Disposable).is_err());
    // Public metadata is validated before any scalar coordinate is accessed.
    g.edit().resources.push(ResourceKind::Disposable);
    assert!(price(&g, &Controls::default()).is_err());
}

#[test]
fn extra_resource_branch_survives_enumeration_and_forks() {
    use baldes::pricing::{restrictions::AccumulatedResourceBranch, Solver};
    let mut solver = Solver::<5>::new(6, 5).unwrap();
    solver.graph = scalar_dimensions_fixture::<5>();
    assert_eq!(
        solver
            .price_phase(0, 20, false)
            .unwrap()
            .minimum_reduced_cost,
        -5.
    );
    let paths = solver.enumerate(1.).unwrap();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].resources[4], 6.);
    let mut child = solver.fork_for_node();
    child
        .add_accumulated_resource_branch(AccumulatedResourceBranch {
            arc: 2,
            resource: 4,
            threshold: 1.,
            upper: false,
        })
        .unwrap();
    assert!(child.price_phase(0, 20, false).unwrap().columns.is_empty());
    assert_eq!(
        solver
            .price_phase(0, 20, false)
            .unwrap()
            .minimum_reduced_cost,
        -5.
    );
}

#[test]
fn knapsack_charges_can_use_extra_resource_coordinates() {
    use baldes::cuts::knapsack::{KnapsackKind, ResourceKnapsackCut, RouteLoadKnapsackCut};
    use baldes::pricing::Solver;
    let mut solver = Solver::<5>::new(6, 5).unwrap();
    solver.graph = scalar_dimensions_fixture::<5>();
    solver.cuts.knapsack_cuts.push(ResourceKnapsackCut {
        id: 0,
        row: 0,
        cut_class: 0,
        graph_resources: std::collections::BTreeMap::from([(0, (4, 1.))]),
        dual: -1.,
        cut: RouteLoadKnapsackCut {
            kind: KnapsackKind::Steps,
            numerator: 1,
            denominator: 1,
            rhs: 3,
            lhs: 0.,
            violation: 0.,
            thresholds: vec![6],
            coefficients: std::collections::BTreeMap::from([(6, 3)]),
        },
    });
    let result = solver.price_phase(0, 20, false).unwrap();
    assert_eq!(result.minimum_reduced_cost, -2.);
    let paths = solver.enumerate(1.).unwrap();
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].cost, -2.);
}

#[test]
fn cheaper_prefix_with_nearby_equality_value_cannot_hide_the_only_feasible_route() {
    for gap in [f64::EPSILON, 0.0000005] {
        let mut g = Graph::<2>::new(3, 2).unwrap();
        g.edit().resources[1] = ResourceKind::Equality;
        for v in 0..3 {
            for r in 0..2 {
                g.set_bounds(v, r, 0., 2.).unwrap();
            }
        }
        g.set_bounds(2, 1, 0.99, 1.).unwrap();
        let feasible = g.add_arc(0, 1, -1.).unwrap();
        g.arc_mut(feasible).unwrap().consumption[1] = 1.;
        let cheaper = g.add_arc(0, 1, -2.).unwrap();
        g.arc_mut(cheaper).unwrap().consumption[1] = 1. + gap;
        let finish = g.add_arc(1, 2, 0.).unwrap();

        let expected = g.elementary_route(&[feasible, finish]).unwrap().unwrap();
        assert!(g.elementary_route(&[cheaper, finish]).unwrap().is_none());
        for priced in [
            price(&g, &Controls::default()),
            baldes::labeling::reference_price(&g, &Controls::default()),
        ] {
            let priced = priced.unwrap();
            assert!(priced.exact);
            assert_eq!(priced.minimum_reduced_cost, expected.cost);
            assert_eq!(priced.columns[0].arcs, expected.arcs);
        }
        let mut solver = baldes::pricing::Solver::<2>::new(3, 2).unwrap();
        solver.graph = g;
        let routes = solver.enumerate(0.).unwrap();
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].arcs, expected.arcs);
    }
}

#[test]
fn ranged_equality_sink_prices_and_enumerates_cut_costs_at_actual_arrivals() {
    use baldes::cuts::knapsack::{KnapsackKind, ResourceKnapsackCut, RouteLoadKnapsackCut};
    use baldes::pricing::Solver;

    for direction in [0., 1., 2.] {
        let mut solver = Solver::<2>::new(4, 1).unwrap();
        let g = &mut solver.graph;
        g.edit().resources[0] = ResourceKind::Equality;
        for v in 0..4 {
            g.set_bounds(v, 0, 0., 8.).unwrap();
        }
        g.set_bounds(3, 0, 1., 6.).unwrap();
        for (u, v, cost, consumption) in [
            (0, 1, -8., 2.),
            (1, 3, 0., 1.),
            (0, 2, -11., 3.),
            (2, 3, 0., 2.),
            (0, 3, -20., 7.),
        ] {
            let id = g.add_arc(u, v, cost).unwrap();
            g.arc_mut(id).unwrap().consumption[0] = consumption;
        }
        solver.cuts.knapsack_cuts.push(ResourceKnapsackCut {
            id: 0,
            row: 0,
            cut_class: 0,
            graph_resources: std::collections::BTreeMap::from([(0, (0, 1.))]),
            dual: -2.,
            cut: RouteLoadKnapsackCut {
                kind: KnapsackKind::Steps,
                numerator: 1,
                denominator: 1,
                rhs: 3,
                lhs: 0.,
                violation: 0.,
                thresholds: vec![4],
                coefficients: std::collections::BTreeMap::from([(4, 3)]),
            },
        });
        solver
            .set_option("BALDESuseBidirectionalSearch", direction)
            .unwrap();
        let priced = solver.price_phase(0, 10, false).unwrap();
        assert!(priced.exact);
        assert_eq!(priced.minimum_reduced_cost, -8.);
        let mut routes = solver.enumerate(0.).unwrap();
        routes.sort_by_key(|r| r.arcs[0]);
        assert_eq!(
            routes
                .iter()
                .map(|r| (r.cost, r.resources[0]))
                .collect::<Vec<_>>(),
            [(-8., 3.), (-5., 5.)]
        );

        solver.set_forbidden_arcs(vec![0]).unwrap();
        solver.restore_arcs();
        // Forward enumeration has its own label budget and needs no pricing sweep.
        solver.controls.max_labels = 1;
        let routes = solver.enumerate(-4.).unwrap();
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].arcs, [2, 3]);
        solver.restore_arcs();
        solver
            .set_option("BALDESapplyReducedCostFixing", 1.)
            .unwrap();
        let report = solver.run_fixing_enumeration(0, 0., -4.).unwrap();
        assert_eq!((report.state, report.eliminated, report.routes), (2, 0, 1));
        let routes = solver.inspect_enumeration(-4.).unwrap().unwrap();
        assert_eq!(routes[0].arcs, [2, 3]);
        assert_eq!(
            solver
                .price_phase(0, 10, false)
                .unwrap()
                .minimum_reduced_cost,
            -5.
        );
    }
}

#[test]
fn signed_main_equality_resource_can_finish_below_its_initial_value() {
    use baldes::pricing::Solver;

    for resources in [1, 2] {
        let mut g = Graph::<2>::new(4, resources).unwrap();
        g.edit().resources[0] = ResourceKind::Equality;
        g.edit().initial[0] = Some(5.);
        for v in 0..4 {
            for r in 0..resources {
                g.set_bounds(v, r, 0., 10.).unwrap();
            }
        }
        g.set_bounds(3, 0, 1., 1.).unwrap();
        for (u, v, cost, change) in [
            (0, 1, -4., 2.),
            (1, 3, 0., -6.),
            (0, 2, -8., -3.),
            (2, 3, 0., 0.),
        ] {
            let id = g.add_arc(u, v, cost).unwrap();
            let arc = g.arc_mut(id).unwrap();
            arc.consumption[0] = change;
            if resources > 1 {
                arc.consumption[1] = 1.;
            }
        }
        let expected = g.elementary_route(&[0, 1]).unwrap().unwrap();
        assert!(g.elementary_route(&[2, 3]).unwrap().is_none());
        for main in [None, Some(0)] {
            g.edit().main_resource = main;
            for mode in [0., 1., 2.] {
                let mut solver = Solver::<2>::new(4, resources).unwrap();
                solver.graph = g.clone();
                solver
                    .set_option("BALDESuseBidirectionalSearch", mode)
                    .unwrap();
                let priced = solver.price_phase(0, 10, false).unwrap();
                assert_eq!(
                    priced.minimum_reduced_cost, expected.cost,
                    "resources={resources}, main={main:?}, mode={mode}"
                );
                let routes = solver.enumerate(0.).unwrap();
                assert_eq!(routes.len(), 1);
                assert_eq!(routes[0].arcs, expected.arcs);
            }
        }
    }
}

#[test]
fn backward_search_checks_equality_at_the_actual_source_value() {
    use baldes::labeling::engine::{EngineControls, LabelingEngine};
    use baldes::pricing::phases::Phase;

    // Reverse subtraction for 0.1 + 0.2 yields a positive source value,
    // although forward replay from zero reaches the fixed sink exactly.
    for (initial, first, second) in [(Some(1.), 2., 3.), (None, 0.1, 0.2)] {
        let mut g = Graph::<2>::new(3, 2).unwrap();
        for v in 0..3 {
            for r in 0..2 {
                g.set_bounds(v, r, 0., 10.).unwrap();
            }
        }
        g.edit().resources[1] = ResourceKind::Equality;
        g.edit().initial[1] = initial;
        let end = initial.unwrap_or(0.) + first + second;
        g.set_bounds(2, 1, end, end).unwrap();
        for (u, v, cost, consumption) in
            [(0, 1, -4., first), (1, 2, 0., second), (0, 2, -7., first)]
        {
            let id = g.add_arc(u, v, cost).unwrap();
            g.arc_mut(id).unwrap().consumption[1] = consumption;
        }
        let expected = g.elementary_route(&[0, 1]).unwrap().unwrap();
        assert!(g.elementary_route(&[2]).unwrap().is_none());
        for backward_only in [false, true] {
            let mut engine = LabelingEngine::prepare(
                &g,
                EngineControls {
                    backward_only,
                    ..Default::default()
                },
                Phase {
                    check_ng: true,
                    jump_arcs: true,
                    labels_per_bucket: i64::MAX,
                },
            )
            .unwrap();
            let result = engine.solve(&g, &Controls::default()).unwrap();
            assert!(result.exact);
            assert_eq!(result.minimum_reduced_cost, expected.cost);
            assert_eq!(result.columns[0].arcs, expected.arcs);
        }
    }
}

#[test]
fn signed_extra_equality_resource_joins_at_nonzero_initial_state() {
    let mut g = Graph::<4>::new(4, 4).unwrap();
    for vertex in 0..4 {
        for r in 0..4 {
            g.set_bounds(vertex, r, 0., 10.).unwrap();
        }
    }
    g.edit().resources[3] = ResourceKind::Equality;
    g.edit().initial[3] = Some(5.);
    g.set_bounds(0, 3, 5., 5.).unwrap();
    g.set_bounds(1, 3, 3., 3.).unwrap();
    g.set_bounds(3, 3, 4., 4.).unwrap();
    for (u, v, cost, consumption) in [
        (0, 1, -2., -2.),
        (1, 3, 0., 1.),
        (0, 2, -9., -1.),
        (2, 3, 0., 1.),
    ] {
        let id = g.add_arc(u, v, cost).unwrap();
        g.arc_mut(id).unwrap().consumption[3] = consumption;
    }
    let result = price(&g, &Controls::default()).unwrap();
    assert_eq!(result.minimum_reduced_cost, -2.);
    assert_eq!(result.columns[0].nodes, [0, 1, 3]);
    assert_eq!(result.columns[0].resources[3], 4.);
    assert_eq!(
        result.columns[0]
            .resource_profile
            .iter()
            .map(|q| q[3])
            .collect::<Vec<_>>(),
        [5., 3., 4.]
    );
}

#[test]
fn zero_and_one_compiled_dimension_models_price() {
    fn check<const D: usize>() {
        let mut graph = Graph::<D>::new(3, D).unwrap();
        let first = graph.add_arc(0, 1, -2.).unwrap();
        let second = graph.add_arc(1, 2, -3.).unwrap();
        for r in 0..D {
            for v in 0..3 {
                graph.set_bounds(v, r, 0., 10.).unwrap();
            }
            graph.arc_mut(first).unwrap().consumption[r] = 1.;
            graph.arc_mut(second).unwrap().consumption[r] = 2.;
        }
        let result = price(&graph, &Controls::default()).unwrap();
        assert_eq!(result.minimum_reduced_cost, -5.);
        assert_eq!(result.columns[0].resources, vec![3.; D]);
    }
    check::<0>();
    check::<1>();
}

#[test]
fn engine_label_budgets_remain_enforced_after_unlimited_sweeps() {
    use baldes::labeling::engine::{EngineControls, LabelingEngine};
    use baldes::pricing::phases::Phase;
    let g = scalar_dimensions_fixture::<3>();
    for bidirectional in [false, true] {
        let mut engine = LabelingEngine::prepare(
            &g,
            EngineControls {
                bidirectional,
                ..Default::default()
            },
            Phase {
                check_ng: true,
                jump_arcs: true,
                labels_per_bucket: i64::MAX,
            },
        )
        .unwrap();
        let unlimited = engine.solve(&g, &Controls::default()).unwrap();
        assert_eq!(unlimited.minimum_reduced_cost, -5.);
        let error = engine
            .solve(
                &g,
                &Controls {
                    max_labels: 2,
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(error.message.contains("label limit"), "{error}");
        let bounded = engine
            .solve(
                &g,
                &Controls {
                    max_labels: 100_000,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(bounded.columns, unlimited.columns);
        let repeated = engine.solve(&g, &Controls::default()).unwrap();
        assert_eq!(repeated.columns, unlimited.columns);
    }
}

#[path = "presence.rs"]
mod presence_tests;

#[test]
fn bucket_snapshot_eligibility_preserves_hop_limits_and_finite_budgets() {
    use baldes::labeling::engine::{EngineControls, LabelingEngine};
    use baldes::pricing::phases::Phase;

    let g = cycle_graph();
    for bidirectional in [false, true] {
        for max_route_arcs in [None, Some(3), Some(4)] {
            let mut engine = LabelingEngine::prepare(
                &g,
                EngineControls {
                    bidirectional,
                    use_symmetric_execution: false,
                    steps: [10., 0.].into(),
                    target_buckets: 1,
                    ..Default::default()
                },
                Phase {
                    check_ng: true,
                    jump_arcs: true,
                    labels_per_bucket: i64::MAX,
                },
            )
            .unwrap();
            let controls = Controls {
                max_route_arcs,
                ..Default::default()
            };
            let unlimited = engine.solve(&g, &controls).unwrap();
            assert_eq!(
                unlimited.minimum_reduced_cost,
                if max_route_arcs == Some(3) { -5. } else { -7. }
            );
            let bounded = engine
                .solve(
                    &g,
                    &Controls {
                        max_labels: 100_000,
                        ..controls.clone()
                    },
                )
                .unwrap();
            assert_eq!(bounded.columns, unlimited.columns);
            let error = engine
                .solve(
                    &g,
                    &Controls {
                        max_labels: 2,
                        ..controls.clone()
                    },
                )
                .unwrap_err();
            assert!(error.message.contains("label limit"), "{error}");
            let repeated = engine.solve(&g, &controls).unwrap();
            assert_eq!(repeated.columns, unlimited.columns);
        }
    }
}

#[test]
fn rejected_bucket_refinement_preserves_both_grids_and_indexing() {
    use baldes::graph::buckets::BucketGraph;
    for bidirectional in [false, true] {
        let mut graph = Graph::<2>::new(3, 2).unwrap();
        for vertex in 0..3 {
            for resource in 0..2 {
                graph.set_bounds(vertex, resource, 0., 8.).unwrap();
            }
        }
        graph.add_arc(0, 1, -1.).unwrap();
        graph.add_arc(1, 2, 0.).unwrap();
        let original = BucketGraph::prepare(&graph, [4.; 2], 20, bidirectional).unwrap();
        for failure in 0..3 {
            let mut grid = original.clone();
            let last = grid.order.len() - 1;
            grid.upper[last][1] = match failure {
                0 => grid.lower[last][1] - 1.,
                1 => f64::MAX,
                _ => f64::NAN,
            };
            let before = format!("{grid:?}");
            assert!(grid.decrease_steps(&graph).is_err());
            assert_eq!(format!("{grid:?}"), before);
            grid.upper[last][1] = original.upper[last][1];
            grid.decrease_steps(&graph).unwrap();
            let mut expected = original.clone();
            expected.decrease_steps(&graph).unwrap();
            // Clones share one lineage, so each refinement issues a fresh version.
            assert_eq!(expected.version, grid.version + 1);
            expected.version = grid.version;
            assert_eq!(format!("{grid:?}"), format!("{expected:?}"));
        }
    }
}

#[test]
fn failed_round_refinement_reports_error_and_can_be_retried() {
    let mut solver = baldes::pricing::Solver::<2>::new(3, 1).unwrap();
    solver.graph = graph(3, 1, &[(0, 1, -1., 1.), (1, 2, 0., 1.)]);
    solver.bucket_steps[0] = 2.;
    let first = solver.price_phase(0, 8, false).unwrap();
    let grid = &mut solver.engine.as_mut().unwrap().grid;
    let last = grid.order.len() - 1;
    let upper = grid.upper[last][0];
    grid.upper[last][0] = grid.lower[last][0] - 1.;
    let rejected = format!("{grid:?}");
    solver.round.pending_decrease = true;
    assert!(solver.column_generation_terminated(0, 0).is_err());
    assert!(!solver.round.pending_decrease);
    assert_eq!(solver.bucket_steps[0], 2.);
    assert_eq!(
        format!("{:?}", solver.engine.as_ref().unwrap().grid),
        rejected
    );
    solver.engine.as_mut().unwrap().grid.upper[last][0] = upper;
    solver.round.pending_decrease = true;
    solver.column_generation_terminated(0, 0).unwrap();
    assert_eq!(solver.bucket_steps[0], 1.);
    let retried = solver.price_phase(0, 8, false).unwrap();
    assert_eq!(retried.minimum_reduced_cost, first.minimum_reduced_cost);
    assert_eq!(retried.columns[0].arcs, first.columns[0].arcs);
}

#[test]
fn raw_objective_round_reports_unrepresentable_refinement_without_losing_search() {
    let mut solver = baldes::pricing::Solver::<2>::new(3, 1).unwrap();
    for v in 0..3 {
        solver.graph.set_bounds(v, 0, 0., 0.02).unwrap();
    }
    for (id, (tail, head)) in [(0, 1), (1, 2)].into_iter().enumerate() {
        let arc = solver.graph.add_arc(tail, head, 0.).unwrap();
        solver.graph.arc_mut(arc).unwrap().variables = vec![(id, 1.)];
    }
    solver.bucket_steps[0] = 0.04;
    solver.cache_variable_costs(&[-1., 0.]).unwrap();
    let before = solver.price_functor_phase(0, 8).unwrap();
    solver.round.pending_decrease = true;
    let error = solver.column_generation_terminated(0, 0).unwrap_err();
    assert!(error.to_string().contains("cannot be refined further"));
    assert_eq!(solver.bucket_steps[0], 0.04);
    assert!(!solver.round.pending_decrease);
    let after = solver.price_functor_phase(0, 8).unwrap();
    assert_eq!(after.minimum_reduced_cost, before.minimum_reduced_cost);
    assert_eq!(after.columns[0].arcs, before.columns[0].arcs);
}

mod load_completion;

#[test]
fn enumeration_feasibility_filters_retained_paths_and_survives_node_forks() {
    #[derive(Debug)]
    struct RejectVertexOne;
    impl baldes::pricing::EnumerationFeasibilityCheck for RejectVertexOne {
        fn is_feasible(&self, route: &baldes::Route) -> baldes::Result<bool> {
            assert_eq!(route.nodes.len(), route.arcs.len() + 1);
            assert_eq!(route.resource_profile.len(), route.nodes.len());
            Ok(!route.nodes.contains(&1))
        }
    }
    let mut solver = baldes::pricing::Solver::<2>::new(4, 1).unwrap();
    solver.graph = graph(
        4,
        1,
        &[
            (0, 1, -3., 1.),
            (1, 3, 0., 1.),
            (0, 2, -1., 1.),
            (2, 3, 0., 1.),
        ],
    );
    solver.set_enumeration_feasibility_check(Some(std::sync::Arc::new(RejectVertexOne)));
    // Ordinary labeling retains its original domain and exact minimum.
    assert_eq!(
        solver
            .price_phase(0, 10, false)
            .unwrap()
            .minimum_reduced_cost,
        -3.
    );
    let mut child = solver.fork_for_node();
    let routes = child.enumerate(0.).unwrap();
    assert_eq!(routes.len(), 1);
    assert_eq!(routes[0].nodes, [0, 2, 3]);
    let retained = child.price_phase(0, 10, false).unwrap();
    assert!(retained.exact);
    assert_eq!(retained.minimum_reduced_cost, -1.);
    assert_eq!(retained.columns.len(), 1);
    assert_eq!(solver.enumerate(0.).unwrap().len(), 1);
    child.set_enumeration_feasibility_check(None);
    assert!(child.enumeration.is_none());
    assert_eq!(child.enumerate(0.).unwrap().len(), 2);
    assert_eq!(
        solver
            .price_phase(0, 10, false)
            .unwrap()
            .minimum_reduced_cost,
        -1.
    );
}

#[test]
fn failed_enumeration_feasibility_check_does_not_publish_a_partial_universe() {
    #[derive(Debug)]
    struct FailingCheck;
    impl baldes::pricing::EnumerationFeasibilityCheck for FailingCheck {
        fn is_feasible(&self, _: &baldes::Route) -> baldes::Result<bool> {
            Err(baldes::core::error::OrError {
                kind: baldes::core::error::ErrorKind::Runtime,
                message: "application feasibility failed".into(),
            })
        }
    }
    let mut solver = baldes::pricing::Solver::<2>::new(2, 0).unwrap();
    solver.graph.add_arc(0, 1, -1.).unwrap();
    solver.set_enumeration_feasibility_check(Some(std::sync::Arc::new(FailingCheck)));
    assert!(solver
        .enumerate(0.)
        .unwrap_err()
        .to_string()
        .contains("application feasibility failed"));
    assert!(solver.enumeration.is_none());
}

#[test]
fn enumeration_feasibility_distinguishes_parallel_physical_arc_paths() {
    #[derive(Debug)]
    struct RejectFirstArc;
    impl baldes::pricing::EnumerationFeasibilityCheck for RejectFirstArc {
        fn is_feasible(&self, route: &baldes::Route) -> baldes::Result<bool> {
            Ok(!route.arcs.contains(&71))
        }
    }
    let mut solver = baldes::pricing::Solver::<2>::new(2, 0).unwrap();
    solver.graph.add_arc(0, 1, -3.).unwrap();
    solver.graph.add_arc(0, 1, -1.).unwrap();
    // Public IDs are sparse and reversed relative to physical vector slots.
    solver.graph.edit().arcs[0].id = 71;
    solver.graph.edit().arcs[1].id = 19;
    solver.set_enumeration_feasibility_check(Some(std::sync::Arc::new(RejectFirstArc)));
    let routes = solver.enumerate(0.).unwrap();
    assert_eq!(routes.len(), 1);
    assert_eq!(routes[0].arcs, [19]);
    let retained = solver.price_phase(0, 10, false).unwrap();
    assert!(retained.exact);
    assert_eq!(retained.minimum_reduced_cost, -1.);
}
