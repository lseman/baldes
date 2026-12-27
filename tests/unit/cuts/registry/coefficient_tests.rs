use super::*;

#[test]
fn reused_registry_clone_replaces_route_cache_and_keeps_cut_memory_independent() {
    let mut graph = Graph::<2>::new(4, 0).unwrap();
    for v in 0..3 {
        graph.add_arc(v, v + 1, 1.).unwrap();
    }
    let mut source = CutRegistry::default();
    source.add_strong_k_path_cut(4, &[1, 2], 1, -1.).unwrap();
    source.pricing_order = vec![0];
    source.round_duals = true;
    source.separation_phase = 4;
    let route = source.route(&graph, &[1, 2]).unwrap();

    let mut other_graph = Graph::<2>::new(4, 0).unwrap();
    for (id, tail, head) in [(10, 0, 2), (11, 2, 1), (12, 1, 3)] {
        other_graph.add_arc_with_id(id, tail, head, 1.).unwrap();
    }
    let mut copy = source.clone();
    copy.ends.get_mut().1.clear();
    copy.route(&other_graph, &[2, 1]).unwrap();
    copy.add_strong_k_path_cut(4, &[1], 1, 0.).unwrap();
    copy.retired.insert(0);
    copy.clone_from(&source);

    assert_eq!(copy.cuts, source.cuts);
    assert_eq!(copy.retired, source.retired);
    assert_eq!(copy.pricing_order, source.pricing_order);
    assert!(copy.round_duals);
    assert_eq!(copy.separation_phase, 4);
    assert_eq!(copy.route(&graph, &[1, 2]).unwrap(), route);
    copy.cuts[0].memory.fill(false);
    copy.cuts[0].weights.fill(0);
    copy.ends.get_mut().1.clear();
    assert!(source.cuts[0].memory.iter().any(|&v| v));
    assert!(source.cuts[0].weights.iter().any(|&v| v != 0));
    assert!(!source.ends.borrow().1.is_empty());
    assert_eq!(source.route(&graph, &[1, 2]).unwrap(), route);
}

#[test]
fn build_memory_policy_and_generated_cut_pricing_agree() {
    let node = cfg!(feature = "rank-one-node-memory");
    let mut options = Options::default();
    options.set("BALDESrankOneCutsMemoryType", 0.).unwrap();
    assert_eq!(
        memory_policy(&options).unwrap().memory_type,
        if node {
            MemoryType::Vertex
        } else {
            MemoryType::Automatic
        }
    );
    options.set("BALDESrankOneCutsMemoryType", 1.).unwrap();
    assert_eq!(
        memory_policy(&options).unwrap().memory_type,
        if node {
            MemoryType::Vertex
        } else {
            MemoryType::Arc
        }
    );
    assert_eq!(MemoryType::Vertex.for_build(), MemoryType::Vertex);
    assert_eq!(MemoryType::AllVertices.for_build(), MemoryType::AllVertices);
    let mut graph = Graph::<2>::new(6, 1).unwrap();
    graph.edit().elementary = true;
    for v in 0..6 {
        graph.set_bounds(v, 0, 0., 5.).unwrap();
    }
    for tail in 0..6 {
        for head in 0..6 {
            if tail != head && tail != graph.sink && head != graph.source {
                let id = graph.add_arc(tail, head, -1.).unwrap();
                graph.arc_mut(id).unwrap().consumption[0] = 1.;
            }
        }
    }
    let columns: Vec<_> = [vec![1, 4, 2], vec![1, 3], vec![2, 3]]
        .into_iter()
        .map(|vertices| FractionalColumn {
            vertices,
            arc_ids: None,
            value: 0.5,
            graph_id: 0,
            enumerated: false,
        })
        .collect();
    let mut registry = CutRegistry::default();
    registry.parameters.max_rank = 3;
    registry.parameters.memory_type = MemoryType::Arc;
    assert_eq!(registry.separate(&graph, &[1, 2, 3], &columns).unwrap(), 1);
    assert_eq!(
        registry.cuts[0].memory_kind,
        if node {
            MemoryKind::Vertex
        } else {
            MemoryKind::Arc
        }
    );
    if node {
        assert!(registry.cuts[0].arc_memory_for_graph(0).is_empty());
        assert!(registry.cuts[0].memory_for_graph(0)[4]);
    }
    for column in &columns {
        assert_eq!(
            registry
                .coefficient(&graph, 0, &column.vertices, false)
                .unwrap(),
            1
        );
    }
    registry.cuts[0].dual = -0.7;
    fn oracle(g: &Graph<2>, cuts: &CutRegistry, path: &mut Vec<usize>, best: &mut f64) {
        let value = -(path.len() as f64 + 1.)
            - cuts.cuts[0].dual * cuts.coefficient(g, 0, path, false).unwrap() as f64;
        *best = best.min(value);
        for v in 1..5 {
            if !path.contains(&v) {
                path.push(v);
                oracle(g, cuts, path, best);
                path.pop();
            }
        }
    }
    let mut expected = f64::INFINITY;
    oracle(&graph, &registry, &mut vec![], &mut expected);
    for direction in [0., 1., 2.] {
        let mut solver = crate::pricing::Solver::<2>::new(6, 1).unwrap();
        solver.graph = graph.clone();
        solver.cuts = registry.clone();
        solver
            .options
            .set("BALDESuseBidirectionalSearch", direction)
            .unwrap();
        let output = solver.price(1000, false).unwrap();
        assert!(
            (output.minimum_reduced_cost - expected).abs() < 1e-8,
            "{direction}: {output:?}"
        );
    }
}

#[test]
fn dense_packing_matches_graph_support_for_walks_and_memory_policies() {
    let mut dense = RankOneCut {
        weights: vec![0, 1, -1, 4],
        graph_support: BTreeMap::new(),
        graph_pricing_support: BTreeMap::new(),
        general_kpath_support: None,
        memory: vec![],
        graph_dependent_memory: false,
        graph_memories: BTreeMap::new(),
        memory_kind: MemoryKind::Vertex,
        arc_memory: BTreeSet::new(),
        graph_arc_memories: BTreeMap::new(),
        arc_weights: BTreeMap::new(),
        graph_arc_weights: Default::default(),
        visit_once: false,
        type2: false,
        denominator: 2,
        dual: 0.0,
        class: CutClass::Packing,
        rhs: 0,
        kind: -1,
        id: 0,
        ordered_support: None,
    };
    dense.memory = vec![true; 4];
    assert_eq!(coefficient(&dense, 7, &[(0, 3, 0)], false).unwrap(), 2);
    // A sparse graph-specific support forces the general implementation.
    // Include repeats, out-of-range vertices, signed/large weights, and
    // memory breaks in both implementations.
    for denominator in [1, 2, 3] {
        dense.denominator = denominator;
        for mask in 0..16 {
            dense.memory = (0..4).map(|v| mask & (1 << v) != 0).collect();
            for policy in 0..3 {
                dense.graph_dependent_memory = policy != 0;
                dense.graph_memories.clear();
                if policy == 1 {
                    dense.graph_memories.insert(7, dense.memory.clone());
                }
                for native in [false, true] {
                    dense.type2 = native;
                    dense.class = if native {
                        CutClass::Covering
                    } else {
                        CutClass::Packing
                    };
                    let mut sparse = dense.clone();
                    sparse
                        .graph_support
                        .insert(7, dense.weights.iter().copied().enumerate().collect());
                    for code in 0..3125usize {
                        let mut digits = code;
                        let mut tail = 0;
                        let mut route = vec![];
                        for id in 0..5 {
                            let head = digits % 5;
                            digits /= 5;
                            route.push((tail, head, id));
                            tail = head;
                        }
                        for enumerated in [false, true] {
                            assert_eq!(
                                coefficient(&dense, 7, &route, enumerated).unwrap(),
                                coefficient(&sparse, 7, &route, enumerated).unwrap()
                            );
                        }
                    }
                    assert_eq!(coefficient(&dense, 7, &[], false).unwrap(), 0);
                    for enumerated in [false, true] {
                        let broken = [(0, 1, 0), (2, 3, 1)];
                        assert_eq!(
                            coefficient(&dense, 7, &broken, enumerated).map_err(|e| e.to_string()),
                            coefficient(&sparse, 7, &broken, enumerated).map_err(|e| e.to_string())
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[cfg(not(feature = "rank-one-node-memory"))]
fn rank_one_rounds_inherit_only_active_arc_memories() {
    for graph_dependent in [false, true] {
        for retired in [false, true] {
            let mut graph = Graph::<2>::new(6, 1).unwrap();
            graph.edit().graph_id = 7;
            for tail in 0..6 {
                for head in 0..6 {
                    if tail != head {
                        graph.add_arc(tail, head, 1.0).unwrap();
                    }
                }
            }
            let remembered = graph
                .arcs
                .iter()
                .find(|a| a.tail == 4 && a.head == 2)
                .unwrap()
                .id;
            let mut registry = CutRegistry::default();
            registry.parameters.max_rank = 3;
            registry.parameters.graph_id = 7;
            registry.parameters.memory_type = MemoryType::Arc;
            let mut columns: Vec<_> = [vec![1, 4, 2], vec![1, 3], vec![2, 3]]
                .into_iter()
                .map(|vertices| FractionalColumn {
                    vertices,
                    arc_ids: None,
                    value: 0.5,
                    graph_id: 7,
                    enumerated: false,
                })
                .collect();
            // Physical vertex IDs differ from the separator's row IDs.
            let customers = [3, 1, 2];
            assert_eq!(registry.separate(&graph, &customers, &columns).unwrap(), 1);
            assert!(registry.cuts[0]
                .arc_memory_for_graph(7)
                .contains(&remembered));
            registry.cuts[0].graph_dependent_memory = graph_dependent;
            if retired {
                registry.retire(0);
            }
            let previous = registry.cuts[0].clone();
            columns[0].vertices = vec![1, 2];
            assert_eq!(registry.separate(&graph, &[2, 3, 1], &columns).unwrap(), 1);
            assert_eq!(registry.cuts[0], previous);
            assert_eq!(registry.cuts[1].weights, previous.weights);
            assert_eq!(
                registry.cuts[1]
                    .arc_memory_for_graph(7)
                    .contains(&remembered),
                !retired
            );
            assert_eq!(registry.coefficient(&graph, 1, &[1, 2], false).unwrap(), 1);
            assert_eq!(
                registry.coefficient(&graph, 1, &[1, 4, 2], false).unwrap(),
                i32::from(!retired)
            );
        }
    }
}

#[test]
fn vertex_budget_includes_active_cuts_and_releases_retired_cuts() {
    for memory_type in [
        MemoryType::Automatic,
        MemoryType::Arc,
        MemoryType::Vertex,
        MemoryType::AllVertices,
    ] {
        let mut graph = Graph::<2>::new(5, 1).unwrap();
        graph.edit().graph_id = 7;
        for tail in 0..5 {
            for head in 0..5 {
                if tail != head {
                    graph.add_arc(tail, head, 1.).unwrap();
                }
            }
        }
        let columns: Vec<_> = [vec![1, 2], vec![1, 3], vec![2, 3]]
            .into_iter()
            .map(|vertices| FractionalColumn {
                vertices,
                arc_ids: None,
                value: 0.5,
                graph_id: 7,
                enumerated: false,
            })
            .collect();
        let mut registry = CutRegistry::default();
        registry.parameters.max_rank = 3;
        registry.parameters.graph_id = 7;
        registry.parameters.memory_type = memory_type;
        registry.parameters.max_per_vertex = 1;
        assert_eq!(registry.separate(&graph, &[3, 1, 2], &columns).unwrap(), 1);
        let original = registry.cuts[0].clone();
        assert_eq!(registry.separate(&graph, &[2, 3, 1], &columns).unwrap(), 0);
        assert_eq!(registry.cuts[0], original);
        registry.retire(0);
        assert_eq!(registry.separate(&graph, &[1, 2, 3], &columns).unwrap(), 1);
    }
}

#[test]
fn vertex_budget_option_reaches_default_separator_and_rejects_negative_limits() {
    let mut graph = Graph::<2>::new(5, 1).unwrap();
    for tail in 0..5 {
        for head in 0..5 {
            if tail != head {
                graph.add_arc(tail, head, 1.).unwrap();
            }
        }
    }
    let columns: Vec<_> = [vec![1, 2], vec![1, 3], vec![2, 3]]
        .into_iter()
        .map(|vertices| FractionalColumn {
            vertices,
            arc_ids: None,
            value: 0.5,
            graph_id: 0,
            enumerated: false,
        })
        .collect();
    let mut options = Options::default();
    options.set("BALDESrankOneCutsMaxNumRows", 3.).unwrap();
    options.set("BALDESrankOneCutsLSnumIterations", 0.).unwrap();
    options.set("BALDESrankOneCutsMaxPerVertex", 1.).unwrap();
    let mut registry = CutRegistry {
        separation_phase: 3,
        ..Default::default()
    };
    assert_eq!(
        registry
            .separate_default(&graph, &options, &[1, 2, 3], &columns)
            .unwrap(),
        1
    );
    assert_eq!(
        registry
            .separate_default(&graph, &options, &[1, 2, 3], &columns)
            .unwrap(),
        0
    );
    options.set("BALDESrankOneCutsMaxPerVertex", 0.).unwrap();
    assert_eq!(
        registry
            .separate_default(&graph, &options, &[1, 2, 3], &columns)
            .unwrap(),
        1
    );
    options.set("BALDESrankOneCutsMaxPerVertex", -1.).unwrap();
    assert!(registry
        .separate_default(&graph, &options, &[1, 2, 3], &columns)
        .is_err());
}

#[test]
fn fractional_routes_preserve_parallel_arcs_and_validate_graph_endpoints() {
    let mut graph = Graph::<2>::new(4, 0).unwrap();
    graph.edit().graph_id = 7;
    let first = graph.add_arc(0, 1, 0.).unwrap();
    let parallel = graph.add_arc(0, 1, 0.).unwrap();
    let last = graph.add_arc(1, 3, 0.).unwrap();
    let mut column = FractionalColumn {
        vertices: vec![1],
        arc_ids: Some(vec![parallel, last]),
        value: 0.5,
        graph_id: 7,
        enumerated: false,
    };
    let registry = CutRegistry::default();
    let index = super::routes::FractionalRouteIndex::new(&graph);
    assert_eq!(
        registry.fractional_route(&graph, &column, &index).unwrap(),
        vec![(0, 1, parallel), (1, 3, last)]
    );
    column.arc_ids = None;
    assert_eq!(
        registry.fractional_route(&graph, &column, &index).unwrap(),
        vec![(0, 1, first), (1, 3, last)]
    );
    column.arc_ids = Some(vec![parallel]);
    assert!(registry.fractional_route(&graph, &column, &index).is_err());
    column.arc_ids = Some(vec![last, parallel]);
    assert!(registry.fractional_route(&graph, &column, &index).is_err());
    column.arc_ids = Some(vec![parallel, 1000]);
    assert!(registry.fractional_route(&graph, &column, &index).is_err());

    let mut other = Graph::<2>::new(4, 0).unwrap();
    other.edit().graph_id = 8;
    let other_last = other.add_arc(1, 3, 0.).unwrap();
    let other_first = other.add_arc(0, 1, 0.).unwrap();
    other.add_arc(0, 1, 0.).unwrap();
    column.arc_ids = None;
    let other_index = super::routes::FractionalRouteIndex::new(&other);
    assert_eq!(
        registry
            .fractional_route(&other, &column, &other_index)
            .unwrap(),
        vec![(0, 1, other_first), (1, 3, other_last)]
    );
}

#[test]
fn rank_one_separation_accepts_exact_parallel_arcs_and_rejects_mismatched_routes() {
    let mut graph = Graph::<2>::new(6, 1).unwrap();
    graph.edit().graph_id = 7;
    for tail in 0..6 {
        for head in 0..6 {
            if tail != head {
                graph.add_arc(tail, head, 1.).unwrap();
            }
        }
    }
    let parallel = graph.add_arc(4, 2, 1.).unwrap();
    let columns: Vec<_> = [vec![1, 4, 2], vec![1, 3], vec![2, 3]]
        .into_iter()
        .map(|vertices| {
            let mut path = vec![graph.source];
            path.extend(&vertices);
            path.push(graph.sink);
            let arc_ids = path
                .windows(2)
                .map(|pair| {
                    if pair == [4, 2] {
                        parallel
                    } else {
                        graph
                            .arcs
                            .iter()
                            .find(|arc| arc.tail == pair[0] && arc.head == pair[1])
                            .unwrap()
                            .id
                    }
                })
                .collect();
            FractionalColumn {
                vertices,
                arc_ids: Some(arc_ids),
                value: 0.5,
                graph_id: 7,
                enumerated: false,
            }
        })
        .collect();
    let mut registry = CutRegistry::default();
    registry.parameters.graph_id = 7;
    registry.parameters.max_rank = 3;
    registry.parameters.memory_type = MemoryType::Arc;
    assert_eq!(registry.separate(&graph, &[1, 2, 3], &columns).unwrap(), 1);
    #[cfg(not(feature = "rank-one-node-memory"))]
    assert!(registry.cuts[0].arc_memory_for_graph(7).contains(&parallel));
    let mut bad = columns;
    bad[0].arc_ids.as_mut().unwrap()[1] = parallel;
    assert!(registry.separate(&graph, &[1, 2, 3], &bad).is_err());
}

#[test]
fn vertex_route_cache_tracks_graph_identity_and_in_place_arc_changes() {
    let mut first = Graph::<2>::new(4, 0).unwrap();
    first.add_arc_with_id(10, 0, 1, 0.).unwrap();
    first.add_arc_with_id(11, 1, 3, 0.).unwrap();
    let mut second = Graph::<2>::new(4, 0).unwrap();
    second.add_arc_with_id(20, 0, 1, 0.).unwrap();
    second.add_arc_with_id(21, 1, 3, 0.).unwrap();
    let registry = CutRegistry::default();
    assert_eq!(
        registry.route(&first, &[1]).unwrap(),
        vec![(0, 1, 10), (1, 3, 11)]
    );
    assert_eq!(
        registry.route(&second, &[1]).unwrap(),
        vec![(0, 1, 20), (1, 3, 21)]
    );
    second.arc_mut(20).unwrap().id = 30;
    assert_eq!(
        registry.route(&second, &[1]).unwrap(),
        vec![(0, 1, 30), (1, 3, 21)]
    );
    second.arc_mut(30).unwrap().head = 2;
    assert!(registry.route(&second, &[1]).is_err());
}
