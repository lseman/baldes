use super::*;

#[test]
fn tolerance_order_uses_first_greater_candidate_even_when_costs_are_not_partitioned() {
    for preserve in [false, true] {
        let mut storage = PathStorage::new(1).unwrap();
        storage.preserve_arc_paths = preserve;
        for (id, multiple) in [0., 2., 1., 1., 0.].into_iter().enumerate() {
            let mut visited = [0; 16];
            visited[0] = 1 << id;
            assert!(storage.insert(Path {
                arcs: vec![id],
                element_hash: 0,
                visited,
                original_cost: multiple * EPSILON,
                reduced_cost: 0.,
            }));
        }
        let order: Vec<_> = storage
            .ordered_paths()
            .iter()
            .map(|path| path.arcs[0])
            .collect();
        assert_eq!(order, [0, 4, 1, 2, 3]);
    }
}

#[test]
fn replacement_keeps_the_native_partition_order_without_replaying_survivors() {
    let mut storage = PathStorage::new(1).unwrap();
    for (id, mask, multiple) in [(0, 0, 2.), (1, 1, 1.), (2, 2, 0.), (3, 0, 0.), (4, 0, 0.)] {
        let mut visited = [0; 16];
        visited[0] = 1 << mask;
        let inserted = storage.insert(Path {
            arcs: vec![id],
            element_hash: 0,
            visited,
            original_cost: multiple * EPSILON,
            reduced_cost: 0.,
        });
        assert_eq!(inserted, id != 4);
    }
    let order: Vec<_> = storage
        .ordered_paths()
        .iter()
        .map(|path| path.arcs[0])
        .collect();
    assert_eq!(order, [2, 3, 1]);
    let mut child = storage.clone();
    child.retain(|path| path.arcs[0] != 2);
    let retained: Vec<_> = child
        .ordered_paths()
        .iter()
        .map(|path| path.arcs[0])
        .collect();
    assert_eq!(retained, [3, 1]);
    assert_eq!(storage.ordered_paths().len(), 3);
}

#[test]
fn duplicate_scan_uses_export_partition_when_storage_buckets_are_coalesced() {
    for count in [1, 8] {
        let mut storage = PathStorage::new(count).unwrap();
        for (id, mask, multiple) in [(0, 0, 2.), (1, 0, 1.), (2, 0, 1.), (3, 1, 1.), (4, 1, 0.)] {
            let mut visited = [0; 16];
            visited[0] = 1 << mask;
            let inserted = storage.insert(Path {
                arcs: vec![id],
                element_hash: mask,
                visited,
                original_cost: multiple * EPSILON,
                reduced_cost: 0.,
            });
            assert_eq!(inserted, id == 0 || id == 3);
        }
        let order: Vec<_> = storage
            .ordered_paths()
            .iter()
            .map(|path| path.arcs[0])
            .collect();
        assert_eq!(order, [0, 3]);
    }
}

#[test]
fn export_order_survives_partition_tuning_replacement_retention_and_forks() {
    let mut graph = Graph::<2>::new(4, 1).unwrap();
    for (tail, head, cost) in [(0, 1, 1.), (1, 3, 1.), (0, 2, 2.), (2, 3, 2.), (1, 2, 1.)] {
        graph.add_arc(tail, head, cost).unwrap();
    }
    for count in [1, 8] {
        let mut storage = PathStorage::new(count).unwrap();
        let make = |arcs: Vec<usize>, hash, visited, cost| {
            let mut bits = [0; 16];
            bits[0] = visited;
            Path {
                arcs,
                element_hash: hash,
                visited: bits,
                original_cost: cost,
                reduced_cost: cost,
            }
        };
        storage.insert(make(vec![0, 1], 1, 2, 2.));
        storage.insert(make(vec![2, 3], 0, 1, 4.));
        storage.insert(make(vec![0, 4, 3], 1, 3, 4.));
        let paths = |s: &PathStorage| {
            s.routes(&graph)
                .unwrap()
                .into_iter()
                .map(|r| r.arcs)
                .collect::<Vec<_>>()
        };
        assert_eq!(paths(&storage), [vec![0, 1], vec![0, 4, 3], vec![2, 3]]);
        let mut child = storage.clone();
        child.retain(|p| p.arcs != [0, 1]);
        assert_eq!(paths(&child), [vec![0, 4, 3], vec![2, 3]]);
        assert!(child.insert(make(vec![0, 4, 3], 1, 3, 3.5)));
        assert_eq!(paths(&child), [vec![0, 4, 3], vec![2, 3]]);
        assert_eq!(paths(&storage).len(), 3);
        child.inspect(&graph, 3., &[], &[]).unwrap();
        assert!(paths(&child).is_empty());
        assert!(child.preserved_costs.is_empty());
    }
}

#[test]
fn pricing_preserves_canonical_ties_and_reconstructs_only_selected_paths() {
    let mut graph = Graph::<1>::new(4, 1).unwrap();
    for (tail, head) in [(0, 1), (1, 3), (0, 2), (2, 3)] {
        graph.add_arc(tail, head, 0.).unwrap();
    }
    let mut storage = PathStorage::new(1).unwrap();
    storage.preserve_arc_paths = true;
    let make = |arcs, hash, cost| Path {
        arcs,
        element_hash: hash,
        visited: [0; 16],
        original_cost: 0.,
        reduced_cost: cost,
    };
    storage.insert(make(vec![0, 1], 1, -0.));
    storage.insert(make(vec![2, 3], 0, 0.));
    let (routes, minimum) = storage.priced_routes(&graph, 1, false, 0.).unwrap();
    assert_eq!(routes[0].arcs, [0, 1]);
    assert!(minimum.is_sign_negative());

    // Deliberately make the unselected path impossible to reconstruct. Ranking
    // can still return the valid selected route without replaying that path.
    graph.edit().arcs[2].consumption[0] = 2e5;
    assert!(storage.routes(&graph).is_err());
    assert_eq!(
        storage.priced_routes(&graph, 1, false, 0.).unwrap().0.len(),
        1
    );
    assert!(storage
        .priced_routes(&graph, 0, false, 0.)
        .unwrap()
        .0
        .is_empty());
    assert!(storage.priced_routes(&graph, 2, false, 0.).is_err());
}

#[test]
fn preserved_identity_index_is_shared_until_membership_changes() {
    let mut graph = Graph::<1>::new(4, 1).unwrap();
    for (tail, head) in [(0, 1), (1, 3), (0, 2), (2, 3)] {
        graph.add_arc(tail, head, 0.).unwrap();
    }
    let make = |arcs| Path {
        arcs,
        element_hash: 0,
        visited: [0; 16],
        original_cost: 0.,
        reduced_cost: 0.,
    };
    let mut parent = PathStorage::new(1).unwrap();
    parent.preserve_arc_paths = true;
    parent.insert(make(vec![0, 1]));
    parent.insert(make(vec![2, 3]));
    let mut child = parent.clone();
    assert!(!child.insert(make(vec![0, 1])));
    child.inspect(&graph, f64::INFINITY, &[], &[]).unwrap();
    child.retain(|_| true);
    assert!(Arc::ptr_eq(&child.preserved_costs, &parent.preserved_costs));
    assert!(Arc::ptr_eq(&child.export_rows, &parent.export_rows));
    child.retain(|p| p.arcs != [0, 1]);
    assert!(!Arc::ptr_eq(
        &child.preserved_costs,
        &parent.preserved_costs
    ));
    assert!(!Arc::ptr_eq(&child.export_rows, &parent.export_rows));
    assert_eq!(parent.len, 2);
    assert_eq!(child.len, 1);
    let retained: &[usize] = &[2, 3];
    assert!(Arc::ptr_eq(
        parent.preserved_costs.get_key_value(retained).unwrap().0,
        child.preserved_costs.get_key_value(retained).unwrap().0
    ));
    assert!(child.insert(make(vec![0, 1])));
    assert!(!child.insert(make(vec![0, 1])));
    assert_eq!(child.routes(&graph).unwrap().len(), 2);
}

#[test]
fn custom_native_candidate_sequence_coalesces_equal_masks_when_enabled() {
    // Captured at the native custom-resource insertion entry. Each row stores
    // its hash partition, unioned element mask, cost and before/after sizes.
    for preserve in [false, true] {
        let mut storage = PathStorage::new(1).unwrap();
        storage.preserve_arc_paths = preserve;
        for (id, row) in
            include_str!("../../../fixtures/coupled/custom_enumeration_candidates_native.txt")
                .lines()
                .enumerate()
        {
            let fields: Vec<_> = row.split_whitespace().collect();
            let partition: u32 = fields[0].parse().unwrap();
            let mut visited = [0; 16];
            visited[0] = fields[1].parse().unwrap();
            let cost: f64 = fields[2].parse().unwrap();
            let native_before: usize = fields[3].parse().unwrap();
            let native_after: usize = fields[4].parse().unwrap();
            let native_unchanged = fields[5] == "1";
            let inserted = storage.insert(Path {
                arcs: vec![id],
                element_hash: partition,
                visited,
                original_cost: cost,
                reduced_cost: 0.,
            });
            if preserve {
                assert!(inserted, "candidate={id}");
            } else {
                assert_eq!(inserted, native_after > native_before, "candidate={id}");
                assert_eq!(!inserted, native_unchanged, "candidate={id}");
            }
        }
        assert_eq!(storage.len, if preserve { 20 } else { 10 });
    }
}

#[test]
fn paired_duplicates_replace_only_strictly_cheaper_paths_in_the_child() {
    use crate::graph::coupled::{CoupledResource, PairedResourceMode};
    let mut graph = Graph::<2>::new(2, 0).unwrap();
    graph.add_arc(0, 1, 1.).unwrap();
    graph
        .set_coupled_resources(&[CoupledResource::PairedFront {
            mode: PairedResourceMode::CostUnbounded,
        }])
        .unwrap();
    let kernel = graph.coupled_kernel().unwrap();
    let identity = Arc::new(());
    let insert = |storage: &mut PathStorage, cost, contribution| {
        storage.insert_with_machine_contribution(
            Path {
                arcs: vec![0],
                element_hash: 1,
                visited: [0; 16],
                original_cost: cost,
                reduced_cost: -10.,
            },
            Some((
                identity.clone(),
                Some(contribution),
                Some(0),
                kernel.root(true),
                kernel.root(false),
            )),
        )
    };
    let mut parent = PathStorage::new(4).unwrap();
    parent.preserve_arc_paths = true;
    assert!(insert(&mut parent, 3., 10.));
    let mut child = parent.clone();
    assert!(!insert(&mut child, 4., 11.));
    assert!(!insert(&mut child, 3. - EPSILON / 2., 12.));
    assert!(Arc::ptr_eq(&parent.preserved_costs, &child.preserved_costs));
    assert_eq!(child.machine_contribution(&[0]), Some(10.));
    assert!(insert(&mut child, 2., 13.));
    assert!(!insert(&mut child, 2.5, 14.));
    assert_eq!(child.len, 1);
    assert_eq!(child.ordered_paths()[0].original_cost, 2.);
    assert_eq!(child.machine_contribution(&[0]), Some(13.));
    assert_eq!(parent.ordered_paths()[0].original_cost, 3.);
    assert_eq!(parent.machine_contribution(&[0]), Some(10.));
}
