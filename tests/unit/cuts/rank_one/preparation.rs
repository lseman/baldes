use super::*;

#[test]
fn packing_neighbours_average_graphs_and_break_ties_by_set_index() {
    let graph = |row: Vec<f64>| GraphData {
        elem_set_distances: vec![row; 4],
        ..Default::default()
    };
    let a = graph(vec![4., 0., 2., 1.]);
    let b = graph(vec![0., 4., 2., 0.]);
    let mut sep = Separation {
        num_packing_sets: 4,
        ..Default::default()
    };
    for (size, expected) in [
        (1, 0b1000),
        (2, 0b1001),
        (3, 0b1011),
        (4, 15),
        (0, 15),
        (-1, 15),
    ] {
        sep.params.neighbourhood_size = size;
        assert!(sep.calculate_packing_neighbours(&[&a, &b]));
        assert!(sep
            .packing_neighbours
            .iter()
            .all(|bits| bits[0] == expected));
    }
    assert!(!sep.calculate_packing_neighbours(&[&graph(vec![f64::NAN; 4])]));
    assert!(!sep.calculate_packing_neighbours(&[&graph(vec![0.; 3])]));
}
