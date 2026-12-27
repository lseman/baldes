use super::*;
use crate::rng::Xoroshiro128Plus;

/// Two resources, NG memories and random costs. `equality` makes the second
/// resource an equality one, which disables the specialized dominance scans.
fn graph(rng: &mut Xoroshiro128Plus, equality: bool) -> Graph<2> {
    let customers = 8;
    let mut graph = Graph::<2>::new(customers + 2, 2).unwrap();
    let data = graph.edit();
    if equality {
        data.resources[1] = ResourceKind::Equality;
    }
    for (v, vertex) in data.vertices.iter_mut().enumerate() {
        let lower = if v == 0 || v > customers {
            0.
        } else {
            rng.uniform_below(12) as f64
        };
        vertex.bounds[0] = crate::Window::new(lower, 40.).unwrap();
        vertex.bounds[1] = crate::Window::new(0., 9.).unwrap();
        if (1..=customers).contains(&v) {
            vertex.memory = (1..=customers)
                .filter(|e| (e + v) % 3 != 0 || *e == v)
                .collect();
        }
    }
    if equality {
        // Backward labels start from a fixed sink value: exactly five visits.
        data.vertices[customers + 1].bounds[1] = crate::Window::new(5., 5.).unwrap();
    }
    for tail in 0..=customers {
        for head in 1..customers + 2 {
            if tail == head || (tail == 0 && head == customers + 1) {
                continue;
            }
            graph.add_arc(tail, head, 0.).unwrap();
            let data = graph.edit();
            let arc = data.arcs.last_mut().unwrap();
            arc.cost = 1. + rng.uniform_below(9) as f64;
            arc.reduced_cost = arc.cost - rng.uniform_below(9) as f64 / 1.5;
            arc.consumption[0] = 1. + rng.uniform_below(6) as f64 * 0.7;
            arc.consumption[1] = f64::from(head <= customers);
        }
    }
    graph
}

/// A sweep instantiated for branching but given no branch resources builds
/// every record before dominance. Give it a finite label budget so it
/// also tests eligibility per arc instead of prefiltering the bucket.
#[test]
fn deferred_records_match_a_sweep_that_builds_every_label() {
    let mut rng = Xoroshiro128Plus::new(7);
    let mut generated = 0;
    let mut dominated = 0;
    let mut crossings = 0;
    for case in 0..12 {
        let graph = graph(&mut rng, case % 4 == 3);
        for (check_ng, jump_arcs, labels_per_bucket, dominance_mode, max_route_arcs) in [
            (false, false, 1, 0, None),
            (false, false, i64::MAX, 0, None),
            (true, false, 3, 0, None),
            (true, true, i64::MAX, 0, None),
            (false, false, 8, 1, Some(5)),
            (true, true, 8, 1, Some(6)),
            (true, false, 8, 0, Some(5)),
            (true, false, 8, 0, Some(0)),
        ] {
            for forward in [true, false] {
                let run = |deferred: bool| {
                    let mut engine = LabelingEngine::prepare(
                        &graph,
                        EngineControls {
                            bidirectional: true,
                            dominance_mode,
                            steps: [4., 3.].into(),
                            target_buckets: 20,
                            use_symmetric_execution: false,
                            ..Default::default()
                        },
                        Phase {
                            check_ng,
                            jump_arcs,
                            labels_per_bucket,
                        },
                    )
                    .unwrap();
                    engine.forward.labels.set_mode(true, false);
                    engine.backward.labels.set_mode(true, false);
                    engine.root(&graph, forward).unwrap();
                    let (mut terminals, counts) = (vec![], Default::default());
                    let mut sweep = engine.sweep(forward, &mut terminals, &counts);
                    assert!(sweep.ctx.scalar_extensions(&graph));
                    assert!(sweep.storage.labels.kind() == RecordKind::Ordinary);
                    let controls = Controls {
                        max_labels: if deferred { usize::MAX } else { usize::MAX - 1 },
                        max_route_arcs,
                        ..Default::default()
                    };
                    let now = Instant::now();
                    match (deferred, forward) {
                        (true, true) => sweep.run_records::<false, true, false, OrdinaryLabel<2>>(
                            &graph, &controls, now,
                        ),
                        (true, false) => sweep
                            .run_records::<false, false, false, OrdinaryLabel<2>>(
                                &graph, &controls, now,
                            ),
                        (false, true) => sweep.run_records::<true, true, false, OrdinaryLabel<2>>(
                            &graph, &controls, now,
                        ),
                        (false, false) => sweep
                            .run_records::<true, false, false, OrdinaryLabel<2>>(
                                &graph, &controls, now,
                            ),
                    }
                    .unwrap();
                    let crossing: usize = sweep.storage.crossing.iter().map(Vec::len).sum();
                    let checks = (
                        sweep.extension_checks.to_vec(),
                        sweep.filter_checks.to_vec(),
                    );
                    let storage = format!("{:?}", sweep.storage);
                    let counts = (engine.statistics.generated, engine.statistics.dominated);
                    let statistics = format!("{:?}", engine.statistics);
                    (storage, statistics, checks, terminals, counts, crossing)
                };
                let (actual, expected) = (run(true), run(false));
                assert_eq!(actual, expected, "case={case} forward={forward}");
                generated += actual.4 .0;
                dominated += actual.4 .1;
                crossings += actual.5;
            }
        }
    }
    assert!(generated > 1_000 && dominated > 1_000 && crossings > 0);
}
