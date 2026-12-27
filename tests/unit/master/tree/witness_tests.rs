use super::*;

fn problem() -> Problem<2> {
    let mut graph = Graph::<2>::new(3, 0).unwrap();
    graph.add_arc(0, 1, 1.).unwrap();
    graph.add_arc(1, 2, 0.).unwrap();
    Problem {
        rows: vec![Row {
            sense: RowSense::Equal,
            rhs: 1.,
        }],
        networks: vec![Network {
            id: 7,
            graph,
            multiplicity: Window {
                lower: 0.,
                upper: 2.,
            },
            arc_entries: vec![vec![(0, 1.)], vec![]],
            route_entries: vec![],
            activity_entries: vec![],
        }],
    }
}

fn root() -> Output<2> {
    let mut options = Options::default();
    options.cg.stabilize = false;
    options.cg.artificial_cost = 100.;
    options.preprocessing.enabled = false;
    crate::master::model::solve(problem(), options).unwrap()
}

#[test]
fn initial_incumbent_keeps_the_replayed_cost_within_the_claim_tolerance() {
    let root = root();
    let mut route = root.routes[0].clone();
    route.route.original_cost = 99.;
    route.route.cost = -3.;
    let options = tree_adapter::ModelTreeOptions {
        initial_solution: Some((
            1. - 1e-8,
            vec![FixedRoute {
                route,
                quantity: 1.,
            }],
        )),
        ..Default::default()
    };
    let output = root.snapshot.solve_tree(options).unwrap();
    assert_eq!(output.incumbent, 1.);
    assert_eq!(output.routes[0].route.route.cost, 1.);
    assert_eq!(output.routes[0].route.route.original_cost, 1.);
}

#[test]
fn initial_incumbent_rejects_fractional_route_copies() {
    let mut problem = problem();
    problem.rows[0].sense = RowSense::GreaterEqual;
    problem.networks[0].arc_entries[0][0].1 = 2.;
    let route = NetworkRoute {
        network: 7,
        route: problem.networks[0]
            .graph
            .elementary_route(&[0, 1])
            .unwrap()
            .unwrap(),
    };
    // A half copy satisfies the row at cost 0.5. The cheapest integer solution costs 1.
    let seed = FixedRoute {
        route,
        quantity: 0.5,
    };
    for limit in [0, 10] {
        let options = tree_adapter::ModelTreeOptions {
            node_limit: limit,
            initial_solution: Some((0.5, vec![seed.clone()])),
            ..Default::default()
        };
        let error = crate::master::tree::solve(problem.clone(), options).unwrap_err();
        assert!(error.to_string().contains("integer route quantities"));
    }
}

#[test]
fn resumed_tree_requires_every_fixed_copy_in_the_initial_solution() {
    let mut model = problem();
    model.rows[0].sense = RowSense::GreaterEqual;
    let root = crate::master::model::solve(model, Options::default()).unwrap();
    let fixed = root.snapshot.fix_route(0, 2.).unwrap();
    let copy = FixedRoute {
        route: root.routes[0].clone(),
        quantity: 1.,
    };
    let options = |copies: usize, node_limit| tree_adapter::ModelTreeOptions {
        initial_solution: Some((copies as f64, vec![copy.clone(); copies])),
        node_limit,
        ..Default::default()
    };
    for budget in [0, 10] {
        assert!(fixed
            .solve_tree(options(1, budget))
            .unwrap_err()
            .to_string()
            .contains("omits fixed route copies"));
        assert_eq!(fixed.solve_tree(options(2, budget)).unwrap().incumbent, 2.);
        assert_eq!(
            root.snapshot
                .solve_tree(options(1, budget))
                .unwrap()
                .incumbent,
            1.
        );
    }
}

#[test]
fn fixed_copy_matching_distinguishes_selections_and_sums_split_quantities_exactly() {
    let root = root();
    let copy = |value, quantity| {
        let mut route = root.routes[0].clone();
        route.route.coupled_values = vec![(0, value)];
        FixedRoute { route, quantity }
    };
    let limit = 2f64.powi(53);
    let required = [copy(-0., limit), copy(0., 1.), copy(7., 1.)];
    assert!(!includes_fixed_routes(
        &required,
        &[copy(7., 2.), copy(0., limit)]
    ));
    assert!(includes_fixed_routes(
        &required,
        &[copy(7., 1.), copy(0., 1.), copy(0., limit)]
    ));
}

#[test]
fn retained_witness_replays_profiles_in_the_child_start_domain() {
    let mut model = problem();
    model.rows.clear();
    let network = &mut model.networks[0];
    network
        .graph
        .add_resource(crate::graph::ResourceKind::Disposable)
        .unwrap();
    network.arc_entries[0].clear();
    let route = FixedRoute {
        quantity: 2.,
        route: NetworkRoute {
            network: network.id,
            route: network.graph.elementary_route(&[0, 1]).unwrap().unwrap(),
        },
    };
    let opts = Options {
        synchronized_services: vec![SynchronizedService {
            id: 17,
            resource: 0,
            vehicles_required: 2,
            reward: 3.,
            start: [0, 10],
            members: vec![SynchronizedServiceMember {
                network: network.id,
                vertex: 1,
            }],
        }],
        ..Default::default()
    };
    let mut root = crate::master::model::solve(model, opts).unwrap().snapshot;
    root.state.pricing_witness = Some((-1., vec![route], vec![(0, 1.)]));
    let child = root.with_synchronized_start(17, 5, 8).unwrap();
    let (cost, routes, _) = retained_witness(&child).unwrap().unwrap();
    assert_eq!(cost, -1.);
    assert_eq!(routes[0].route.route.resource_profile[1][0], 5.);
    assert_eq!(
        retained_witness(&root).unwrap().unwrap().1[0]
            .route
            .route
            .resource_profile[1][0],
        0.
    );
}

#[test]
fn opposite_signed_finite_row_limits_are_compared_without_overflow() {
    let root = root();
    let mut routes = [FixedRoute {
        route: root.routes[0].clone(),
        quantity: 1.,
    }];
    let mut state = root.snapshot.state;
    for (sense, rhs, activity) in [
        (RowSense::LessEqual, f64::MAX, -f64::MAX),
        (RowSense::GreaterEqual, -f64::MAX, f64::MAX),
    ] {
        state.shared_rows[0] = Row { sense, rhs };
        Arc::make_mut(&mut state.oracles[0].network.arc_entries)[0][0].1 = activity;
        assert_eq!(
            validate_routes(&state, &mut routes, &mut []).unwrap(),
            Some(1.)
        );
        state.shared_rows[0].sense = RowSense::Equal;
        assert_eq!(validate_routes(&state, &mut routes, &mut []).unwrap(), None);
    }
}

#[test]
fn incumbent_resource_feasibility_uses_exact_consumption_and_original_costs() {
    let half_ulp = f64::EPSILON / 2.;
    for (increments, upper, sink_upper, expected) in [
        (&[1., half_ulp][..], 1., 1., None),
        (
            &[1., 3. * half_ulp, 3. * half_ulp][..],
            2.,
            f64::from_bits(1f64.to_bits() + 3),
            Some(3.),
        ),
        (&[1., half_ulp, -1.][..], 2., 0., None),
        (&[0.5, -0.75, 0.25][..], 2., 2., Some(3.)),
    ] {
        let mut model = problem();
        let network = &mut model.networks[0];
        let graph = &mut network.graph;
        *graph = Graph::new(increments.len() + 1, 2).unwrap();
        graph.edit().initial[1] = Some(0.);
        for v in 0..graph.vertices.len() {
            graph.set_bounds(v, 0, 0., 1.).unwrap();
            graph.set_bounds(v, 1, 0., upper).unwrap();
        }
        graph.set_bounds(graph.sink, 1, 0., sink_upper).unwrap();
        let arcs: Vec<_> = (0..increments.len())
            .map(|v| graph.add_arc(v, v + 1, 1.).unwrap())
            .collect();
        let mut route = graph.elementary_route(&arcs).unwrap().unwrap();
        route.original_cost = -100.;
        for (arc, &increment) in graph.edit().arcs.iter_mut().zip(increments) {
            arc.consumption[1] = increment;
        }
        network.arc_entries.resize(increments.len(), vec![]);
        let fixed = FixedRoute {
            route: NetworkRoute {
                network: network.id,
                route,
            },
            quantity: 1.,
        };
        let restored = crate::master::model::solve::prepare_with_seed_routes(
            model.clone(),
            vec![],
            Options::default(),
            std::slice::from_ref(&fixed),
            &[],
            &[],
        );
        match (restored, expected) {
            (Ok((_, state, _)), Some(cost)) => assert_eq!(
                validate_routes(&state, &mut state.fixed_routes.clone(), &mut []).unwrap(),
                Some(cost)
            ),
            (Err(_), None) => {}
            _ => panic!("fixed-route replay disagrees with the expected witness"),
        }
        let (_, state, _) = crate::master::model::solve::prepare_with_seed_routes(
            model,
            vec![],
            Options::default(),
            &[],
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(
            validate_routes(&state, &mut [fixed], &mut []).unwrap(),
            expected
        );
    }
}

#[test]
fn rounded_lp_witness_uses_original_arc_costs_and_exact_shared_rows() {
    let mut model = problem();
    model.networks[0].graph.arc_mut(0).unwrap().cost = 1e6;
    model.networks[0].graph.arc_mut(1).unwrap().cost = 0.25;
    model.rows[0].rhs = 1. - 1e-12;
    let options = Options {
        preprocessing: PreprocessingOptions {
            enabled: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut output = crate::master::model::solve(model, options).unwrap();
    let node = &mut output.snapshot;
    node.state.shared_rows[0].rhs = 1.;
    let replay = |node: &NodeSnapshot<2>| {
        replay_integer_witness(
            &node.state,
            &node.master,
            |i| node.warm.columns[i].as_ref().map(|m| m.tag),
            1e-6,
        )
        .unwrap()
    };
    let (cost, mut fixed, _) = replay(node).unwrap();
    assert_eq!(cost, 1_000_000.25);
    fixed[0].quantity = 2.;
    assert!(validate_routes(&node.state, &mut fixed, &mut [])
        .unwrap()
        .is_none());
    node.state.shared_rows[0].rhs = 1. + 1e-12;
    assert!(replay(node).is_none());
}

#[test]
fn a_recorded_node_list_cannot_hide_an_endpoint_from_a_branch() {
    let mut graph = Graph::<2>::new(4, 0).unwrap();
    for v in 0..3 {
        graph.add_arc(v, v + 1, 1.).unwrap();
    }
    let root = crate::master::model::solve(
        Problem::set_partitioning(graph, 1.).unwrap(),
        Options::default(),
    )
    .unwrap();
    let child = root
        .snapshot
        .with_ryan_foster(
            &[RyanFosterMember {
                network: 0,
                first: 1,
                second: 2,
            }],
            false,
        )
        .unwrap();
    let mut fixed = FixedRoute {
        route: root.routes[0].clone(),
        quantity: 1.,
    };
    fixed.route.route.nodes[2] = 3;
    assert!(validate_routes(&child.state, &mut [fixed], &mut [])
        .unwrap()
        .is_none());
}

#[test]
fn paired_witness_replays_selected_values_and_original_activity_rows() {
    let corpus: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/coupled/metasolver-paired-preparation.json"
    ))
    .unwrap();
    let (problem, _) =
        crate::master::model::format::Model::from_json(&corpus["cases"][0]["model"].to_string())
            .unwrap()
            .compile::<2>()
            .unwrap();
    let mut model = Problem::set_partitioning(problem.networks[0].graph.clone(), 1.).unwrap();
    for row in &mut model.rows {
        row.sense = RowSense::LessEqual;
    }
    model.rows[1].rhs = 3.;
    model.networks[0]
        .activity_entries
        .push(AccumulatedActivityEntry {
            row: 1,
            resource: 0,
            coefficient: 1.,
        });
    let route = model.networks[0]
        .graph
        .elementary_route(&[1, 2])
        .unwrap()
        .unwrap();
    assert_eq!(route.coupled_values, [(0, 3.)]);
    let mut fixed = [FixedRoute {
        route: NetworkRoute { network: 0, route },
        quantity: 1.,
    }];
    let (_, mut state, _) = crate::master::model::solve::prepare_with_seed_routes(
        model,
        vec![],
        Options::default(),
        &[],
        &[],
        &[],
    )
    .unwrap();
    assert_eq!(
        validate_routes(&state, &mut fixed, &mut []).unwrap(),
        Some(-17.)
    );
    state.shared_rows[1].rhs = 2.;
    assert_eq!(validate_routes(&state, &mut fixed, &mut []).unwrap(), None);
    fixed[0].route.route.coupled_values[0].1 = 2.;
    assert_eq!(validate_routes(&state, &mut fixed, &mut []).unwrap(), None);
}
