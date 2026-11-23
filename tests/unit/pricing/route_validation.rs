use super::*;

#[test]
fn batch_checks_sparse_physical_ids_and_new_batches_observe_ng_edits() {
    let mut solver = Solver::<1>::new(4, 0).unwrap();
    for (id, tail, head) in [(81, 0, 1), (57, 1, 2), (12, 2, 1), (44, 1, 3)] {
        solver.graph.add_arc_with_id(id, tail, head, 1.).unwrap();
    }
    let repeated = [0, 1, 2, 1, 3];
    let path = [81, 57, 12, 44];
    {
        let mut checker = solver.route_relaxation();
        assert!(checker.accepts(&repeated, &path).unwrap());
        assert!(!checker.accepts(&[0, 2], &[81]).unwrap());
        assert!(checker.accepts(&[0, 1], &[99]).is_err());
        assert!(checker.accepts(&[0, 1, 3], &[81, 44]).unwrap());
        assert!(checker.accepts(&[2], &[]).unwrap());
    }
    solver.graph.set_ng(2, &[1, 2]).unwrap();
    let mut checker = solver.route_relaxation();
    assert!(!checker.accepts(&repeated, &path).unwrap());
    assert!(checker.accepts(&[0, 1, 3], &[81, 44]).unwrap());
}

#[test]
fn dimension_and_hop_checks_precede_ng_preparation() {
    let mut solver = Solver::<1>::new(3, 0).unwrap();
    solver
        .graph
        .set_route_domain(crate::graph::RouteDomain::BoundedWalks { max_arcs: 1 })
        .unwrap();
    solver.graph.edit().vertices[0].memory.push(99);
    let mut checker = solver.route_relaxation();
    assert!(!checker.accepts(&[0, 1, 2], &[0, 1]).unwrap());
    assert_eq!(
        checker.accepts(&[], &[]).unwrap_err().message,
        "route node/arc dimensions"
    );
    assert!(checker.accepts(&[0], &[]).is_err());
}

#[test]
fn selection_replay_uses_arc_positions_for_full_and_partial_sparse_paths() {
    use crate::graph::coupled::CoupledResource;
    let mut solver = Solver::<2>::new(4, 1).unwrap();
    for (id, tail, head) in [(4, 0, 1), (17, 1, 2), (29, 2, 3), (8, 1, 3)] {
        solver.graph.add_arc_with_id(id, tail, head, 1.).unwrap();
    }
    solver
        .set_coupled_resources(&[CoupledResource::Selection {
            initial: 3,
            allowed: vec![3, 0, 3, 3],
            vertices: vec![],
            relaxed: true,
        }])
        .unwrap();
    let mut checker = solver.route_relaxation();
    assert!(checker.accepts(&[0, 1, 3], &[4, 8]).unwrap());
    assert!(checker.accepts(&[0, 1], &[4]).unwrap());
    assert!(!checker.accepts(&[0, 1, 2], &[4, 17]).unwrap());
    assert!(!checker.accepts(&[0, 1, 2, 3], &[4, 17, 29]).unwrap());
}
