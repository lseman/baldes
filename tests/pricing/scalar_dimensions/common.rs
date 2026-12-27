//! Checks shared by the per-dimension test targets.
//!
//! Every resource dimension compiles its own labeling engine. Keep each target
//! to a few dimensions so the targets build in parallel.
#![allow(dead_code)]
use baldes::labeling::engine::{EngineControls, LabelingEngine};
use baldes::labeling::NO_ROUTE_COST;
use baldes::pricing::phases::Phase;
use baldes::{price, Controls, Graph};

pub fn scalar_dimensions_fixture<const D: usize>() -> Graph<D> {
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

pub fn check_dominance<const D: usize>() {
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

// Exhaustive search intentionally uses separate scalar transition code.
fn visit<const D: usize>(g: &Graph<D>, vertex: usize, q: &[f64], cost: f64, best: &mut f64) {
    if vertex == g.sink {
        *best = best.min(cost);
        return;
    }
    for a in g.arcs.iter().filter(|a| a.tail == vertex) {
        let mut next = q.to_vec();
        let mut feasible = true;
        for (r, value) in next[..g.resources.len()].iter_mut().enumerate() {
            let w = g.vertices[a.head].bounds[r];
            *value = (*value + a.consumption[r]).max(w.lower);
            if *value > w.upper {
                feasible = false;
                break;
            }
        }
        if feasible {
            visit(g, a.head, &next, cost + a.cost, best);
        }
    }
}
pub fn check_dag_search<const D: usize>() {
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

pub fn check_small_model<const D: usize>() {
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
