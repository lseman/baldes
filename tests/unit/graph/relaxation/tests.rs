use super::*;

fn graph() -> Graph<1> {
    let mut g = Graph::<1>::new(4, 1).unwrap();
    for (u, v) in [(0, 1), (0, 2), (1, 2), (2, 1), (1, 3), (2, 3)] {
        g.add_arc(u, v, 1.).unwrap();
    }
    g.add_elementarity_set(&[1]).unwrap();
    g.add_elementarity_set(&[2]).unwrap();
    for v in &mut g.edit().vertices {
        v.memory.clear();
    }
    g
}

const DISTANCES: [f64; 4] = [0., 1., 1., 0.];

#[test]
fn sparse_arc_ids_preserve_cycle_positions_and_strengthened_memories() {
    let mut dense = graph();
    // Both elements occur at vertex 1 and on its incoming arc, in differing order.
    dense.edit().vertices[1].elements = vec![1, 0];
    dense.edit().vertices[2].elements.clear();
    dense.edit().arcs[3].elements = vec![0, 1];
    let mut sparse = dense.clone();
    for arc in &mut sparse.edit().arcs {
        arc.id = 100 - 3 * arc.id;
    }
    let positions = [0, 2, 3, 4];
    for graph in [&mut dense, &mut sparse] {
        let arcs = positions.map(|i| graph.arcs[i].id).to_vec();
        let detected = cycles(graph, &arcs).unwrap();
        assert_eq!(
            detected.iter().map(|c| c.element).collect::<Vec<_>>(),
            [0, 1]
        );
        for cycle in detected {
            assert_eq!((cycle.begin, cycle.end), (1, 2));
            assert_eq!(cycle.arcs, [2, 3]);
        }
        let paths = [FractionalPath { arcs, value: 1. }];
        let counts = strengthen(graph, &paths, &Controls::default()).unwrap();
        assert_eq!((counts.non_elementary, counts.columns_forbidden), (1, 1));
    }
    assert_eq!(dense.vertices, sparse.vertices);
}

#[test]
fn distance_memories_fill_every_vertex_and_arc_when_all_are_empty() {
    let mut g = graph();
    assert!(initialize_distances(&mut g, &DISTANCES, 2).unwrap());
    assert!(g.vertices[0].memory.is_empty());
    assert_eq!(g.vertices[1].memory, [0, 1]);
    assert_eq!(g.vertices[2].memory, [0, 1]);
    assert!(g.vertices[3].memory.is_empty());
}

#[test]
fn distance_memories_write_nothing_when_any_memory_exists() {
    // Native scans all vertex then all arc memories before writing anything.
    let mut g = graph();
    g.edit().vertices[2].memory = vec![1];
    assert!(!initialize_distances(&mut g, &DISTANCES, 2).unwrap());
    assert!(g.vertices[1].memory.is_empty());
    assert_eq!(g.vertices[2].memory, [1]);

    let mut g = graph();
    g.edit().arcs[5].memory = vec![1];
    assert!(!initialize_distances(&mut g, &DISTANCES, 2).unwrap());
    assert!(g.vertices.iter().all(|v| v.memory.is_empty()));
}

#[test]
fn unknown_arc_after_a_strengthened_path_preserves_the_original_graph() {
    let mut g = graph();
    let paths = [
        FractionalPath {
            arcs: vec![0, 2, 3, 4],
            value: 1.,
        },
        FractionalPath {
            arcs: vec![i32::MAX],
            value: 0.5,
        },
    ];
    for mode in [0, 1] {
        let controls = Controls {
            mode,
            ..Default::default()
        };
        let before = g.clone();
        let mut updated = before.clone();
        assert_eq!(
            strengthen(&mut updated, &paths[..1], &controls)
                .unwrap()
                .columns_forbidden,
            1
        );
        assert_ne!(updated, before);
        assert!(strengthen(&mut g, &paths, &controls).is_err());
        assert_eq!(g, before);
    }
}
