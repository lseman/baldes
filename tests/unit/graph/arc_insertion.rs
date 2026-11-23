use super::*;

#[test]
fn bulk_insertion_starts_after_highest_id_and_advances_only_on_success() {
    let mut graph = Graph::<2>::new(3, 2).unwrap();
    graph.add_arc_with_id(i32::MAX - 2, 0, 1, 1.).unwrap();
    graph.add_arc_with_id(5, 1, 2, 2.).unwrap();

    let consumption = [2., 3.].into();
    {
        let mut append = graph.arc_appender();
        assert!(append.push(0, 3, 0., -7., consumption).is_err());
        assert_eq!(
            append.push(0, 1, 4., -7., consumption).unwrap(),
            i32::MAX - 1
        );
        assert!(append.push(0, 2, f64::NAN, -7., consumption).is_err());
        assert_eq!(append.push(1, 2, 5., -7., consumption).unwrap(), i32::MAX);
        assert!(append.push(0, 2, 6., -7., consumption).is_err());
    }
    assert_eq!(graph.arcs.len(), 4);
    assert_eq!(graph.arcs[2].consumption, consumption);
    assert_eq!(graph.arcs[3].reduced_cost, -7.);
    assert!(graph.add_arc_with_id(5, 0, 1, 0.).is_err());
}

#[test]
fn validation_accepts_sparse_and_reordered_ids_and_rejects_nonadjacent_duplicates() {
    let mut graph = Graph::<2>::new(3, 0).unwrap();
    for id in [2, 19, i32::MAX] {
        graph.add_arc_with_id(id, 0, 2, 1.).unwrap();
    }
    graph.validate().unwrap();
    graph.edit().arcs.swap(0, 1);
    graph.validate().unwrap();
    graph.edit().arcs[2].id = 19;
    assert!(graph.validate().is_err());
}
