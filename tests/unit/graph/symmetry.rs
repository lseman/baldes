use super::{reverse_arcs, Graph};

#[test]
fn reverse_positions_follow_split_depots_and_reject_ambiguous_pairs() {
    let mut graph = Graph::<2>::new(4, 0).unwrap();
    for (id, tail, head, cost) in [(71, 1, 2, 5.), (3, 0, 1, 7.), (8, 2, 1, 5.), (44, 1, 3, 7.)] {
        graph.add_arc_with_id(id, tail, head, cost).unwrap();
    }
    assert_eq!(reverse_arcs(&graph), Some(vec![2, 3, 0, 1]));
    graph.arc_mut(44).unwrap().cost = 3.;
    assert_eq!(reverse_arcs(&graph), None);
    graph.arc_mut(44).unwrap().cost = 7.;
    let mut ambiguous = graph.clone();
    ambiguous.add_arc_with_id(88, 0, 1, 7.).unwrap();
    assert_eq!(reverse_arcs(&ambiguous), None);
    graph.edit().arcs.pop();
    assert_eq!(reverse_arcs(&graph), None);
}

#[cfg(feature = "clp")]
#[test]
fn reversal_requires_both_directions_to_share_branch_exclusions() {
    use crate::graph::coupled::CoupledResource;

    let mut graph = Graph::<2>::new(4, 0).unwrap();
    for (tail, head) in [(0, 1), (1, 3), (0, 2), (2, 3)] {
        graph.add_arc(tail, head, 0.).unwrap();
    }
    graph
        .set_coupled_resources(&[CoupledResource::Selection {
            initial: 1,
            allowed: vec![1; 4],
            vertices: vec![],
            relaxed: false,
        }])
        .unwrap();
    assert_eq!(reverse_arcs(&graph), Some(vec![1, 0, 3, 2]));
    graph.exclude_arcs(|a| a.id == 0);
    assert_eq!(reverse_arcs(&graph), None);
    graph.exclude_arcs(|a| a.id == 1);
    assert_eq!(reverse_arcs(&graph), Some(vec![1, 0, 3, 2]));
}
