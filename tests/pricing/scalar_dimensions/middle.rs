mod common;
use baldes::{price, Controls, Graph, ResourceKind};
use common::scalar_dimensions_fixture;

#[test]
fn all_scalar_dimensions_participate_in_dominance_and_reconstruction() {
    common::check_dominance::<4>();
}

#[test]
fn general_dimensions_match_independent_dag_path_search() {
    common::check_dag_search::<5>();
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
fn models_cannot_exceed_their_compiled_capacity() {
    assert!(Graph::<4>::new(3, 5).is_err());
    let mut g = Graph::<4>::new(3, 4).unwrap();
    assert!(g.add_resource(ResourceKind::Disposable).is_err());
    // Public metadata is validated before any scalar coordinate is accessed.
    g.edit().resources.push(ResourceKind::Disposable);
    assert!(price(&g, &Controls::default()).is_err());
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
