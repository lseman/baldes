use super::floor_isize;

#[test]
fn bucket_component_order_matches_native_tarjan_capture() {
    for line in include_str!("../../../fixtures/cuts/bucket_tarjan_native.txt")
        .lines()
        .chain(include_str!("../../../fixtures/cuts/bucket_tarjan_natural.txt").lines())
    {
        let mut fields = line.split_whitespace().map(|x| x.parse::<i32>().unwrap());
        let n = fields.next().unwrap() as usize;
        let root = fields.next().unwrap() as usize;
        let edges: Vec<Vec<usize>> = (0..n)
            .map(|_| {
                let len = fields.next().unwrap() as usize;
                (0..len).map(|_| fields.next().unwrap() as usize).collect()
            })
            .collect();
        let expected: Vec<_> = (0..n).map(|_| fields.next().unwrap()).collect();
        assert!(fields.next().is_none());
        let mut reached = vec![false; n];
        let mut pending = vec![root];
        while let Some(vertex) = pending.pop() {
            if !std::mem::replace(&mut reached[vertex], true) {
                pending.extend(edges[vertex].iter().copied());
            }
        }
        let (components, count) = super::components::component_indices(&edges, root);
        let actual: Vec<_> = components
            .iter()
            .zip(&reached)
            .map(|(&c, &seen)| if seen { (count - 1 - c) as i32 } else { -1 })
            .collect();
        assert_eq!(actual, expected, "root {root}, edges {edges:?}");
    }
}

#[test]
fn standard_bucket_graph_components_match_native_model() {
    use super::{BucketGraph, Graph};

    let capture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../fixtures/cuts/bucket_tarjan_standard_model.json"
    ))
    .unwrap();
    let mut graph = Graph::<2>::new(11, 1).unwrap();
    for vertex in 0..11 {
        graph.set_bounds(vertex, 0, 0., 2.).unwrap();
    }
    for arc in capture["arcs"].as_array().unwrap() {
        let tail = arc[0].as_u64().unwrap() as usize;
        let head = arc[1].as_u64().unwrap() as usize;
        let id = graph.add_arc(tail, head, 0.).unwrap();
        graph.arc_mut(id).unwrap().consumption[0] = arc[2].as_f64().unwrap();
    }
    let grid = BucketGraph::prepare(&graph, [1., 0.], 100, true).unwrap();
    for (index, direction) in [&grid.forward, &grid.backward].iter().enumerate() {
        let actual: Vec<_> = direction
            .buckets
            .iter()
            .flatten()
            .map(|bucket| bucket.component.map(|value| value as i32).unwrap_or(-1))
            .collect();
        let expected: Vec<_> = capture["components"][index]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn automatic_bucket_width_is_positive_for_negative_resource_windows() {
    use super::{BucketGraph, Graph};
    let mut graph = Graph::<1>::new(3, 1).unwrap();
    graph.add_arc(0, 1, -2.).unwrap();
    graph.add_arc(1, 2, -3.).unwrap();
    for (lo, hi, width) in [(-6., -4., 2.), (-3., -1., 1.), (-1., 1., 1.)] {
        for v in 0..3 {
            graph.set_bounds(v, 0, lo, hi).unwrap();
        }
        let automatic = BucketGraph::prepare(&graph, [0.], 100, true).unwrap();
        assert_eq!(automatic.step[0], width);
        let explicit = BucketGraph::prepare(&graph, [width], 100, true).unwrap();
        for forward in [true, false] {
            assert_eq!(
                automatic.direction(forward).corners,
                explicit.direction(forward).corners
            );
        }
    }
}

#[test]
fn automatic_grid_supports_large_resource_windows() {
    use super::{BucketGraph, Graph};
    let mut graph = Graph::<2>::new(3, 1).unwrap();
    for vertex in 0..3 {
        graph.set_bounds(vertex, 0, 0., 100_000_000.).unwrap();
    }
    for (tail, head) in [(0, 1), (1, 2)] {
        let arc = graph.add_arc(tail, head, 0.).unwrap();
        graph.arc_mut(arc).unwrap().consumption[0] = 1_000_000.;
    }
    let automatic = BucketGraph::prepare(&graph, [0.; 2], 100, true).unwrap();
    assert_eq!(automatic.step[0], 1_000_000.);
    let explicit = BucketGraph::prepare(&graph, [1_000_000.; 2], 100, true).unwrap();
    for forward in [true, false] {
        assert_eq!(
            automatic.direction(forward).corners,
            explicit.direction(forward).corners
        );
        assert_eq!(
            automatic.direction(forward).current_arcs,
            explicit.direction(forward).current_arcs
        );
    }
    graph.set_bounds(1, 0, 0., 1e13).unwrap();
    assert!(BucketGraph::prepare(&graph, [0.; 2], 100, true).is_err());
}

#[test]
fn bucket_floor_matches_standard_floor_at_numeric_boundaries() {
    for value in [
        0.,
        -0.,
        1.,
        -1.,
        1.5,
        -1.5,
        1e-6,
        -1e-6,
        isize::MIN as f64,
        isize::MAX as f64,
        f64::MIN,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        for bits in [
            value.to_bits().wrapping_sub(1),
            value.to_bits(),
            value.to_bits().wrapping_add(1),
        ] {
            let x = f64::from_bits(bits);
            assert_eq!(floor_isize(x), x.floor() as isize, "x={x:?}");
        }
    }
    for n in -1000..1000 {
        let x = n as f64 / 7.;
        assert_eq!(floor_isize(x), x.floor() as isize, "x={x:?}");
    }
    // Sample the entire IEEE-754 bit range, including subnormal values
    // and overflow, against the standard-library operation.
    let mut rng = crate::rng::Xoroshiro128Plus::from_seed(0x8e71_23a4_917b_cdef);
    for _ in 0..10000 {
        let bits = rng.next();
        let x = f64::from_bits(bits);
        assert_eq!(floor_isize(x), x.floor() as isize, "bits={bits:x} x={x:?}");
    }
}

fn dense_graph(resources: usize) -> super::Graph<2> {
    let mut graph = super::Graph::<2>::new(5, resources).unwrap();
    for v in 0..5 {
        for r in 0..resources {
            graph.set_bounds(v, r, 0., 20.).unwrap();
        }
    }
    for tail in 0..4 {
        for head in 1..5 {
            if tail == head {
                continue;
            }
            for consumption in [1., 2., 3.] {
                let id = graph.add_arc(tail, head, 0.).unwrap();
                for r in 0..resources {
                    graph.arc_mut(id).unwrap().consumption[r] = consumption / (r + 1) as f64;
                }
            }
        }
    }
    graph
}

#[test]
fn halfway_flag_updates_preserve_sparse_arc_ids_and_pruned_storage_order() {
    use super::BucketGraph;
    for (resources, bidirectional) in [(1, false), (1, true), (2, false), (2, true)] {
        let graph = dense_graph(resources);
        let mut grid = BucketGraph::prepare(&graph, [4.; 2], 20, bidirectional).unwrap();
        let mut serial = 0;
        for direction in [&mut grid.forward, &mut grid.backward] {
            for bucket in direction.buckets.iter_mut().flatten() {
                bucket.arcs.retain(|arc| arc.physical % 5 != 0);
                bucket.arcs.reverse();
                for arc in &mut bucket.arcs {
                    arc.id = serial * 11 + 7;
                    serial += 1;
                }
            }
        }
        for movement in [true, false, true, true, false] {
            let mut expected = grid.clone();
            let middle = if movement {
                expected.middle
                    + (expected.upper[expected.order.len() - 1][0] - expected.middle) * 0.05
            } else {
                expected.middle - (expected.middle - expected.lower[0][0]) * 0.05
            };
            expected.middle = (middle * 10. + 0.5).floor() / 10.;
            grid.move_middle(&graph, movement);
            assert_eq!(grid.middle.to_bits(), expected.middle.to_bits());
            for direction in [true, false] {
                let original = &expected.direction(direction).buckets;
                let actual = &grid.direction(direction).buckets;
                assert_eq!(original.len(), actual.len());
                for (old, new) in original.iter().flatten().zip(actual.iter().flatten()) {
                    assert_eq!(old.arcs.len(), new.arcs.len());
                    for (a, b) in old.arcs.iter().zip(&new.arcs) {
                        assert_eq!(
                            (a.id, a.from, a.physical, a.jump),
                            (b.id, b.from, b.physical, b.jump)
                        );
                        assert_eq!(b.flags, expected.flags(&graph, direction, a));
                    }
                }
            }
        }
    }
}

#[test]
fn bucket_refinement_transfers_fixings_and_scales_existing_depths() {
    use super::BucketGraph;
    for (resources, bidirectional) in [(1, false), (1, true), (2, false), (2, true)] {
        let graph = dense_graph(resources);
        let mut grid = BucketGraph::prepare(&graph, [4.; 2], 20, bidirectional).unwrap();
        for direction in [&mut grid.forward, &mut grid.backward] {
            for bucket in direction.buckets.iter_mut().flatten() {
                bucket.arcs.retain(|arc| arc.physical != 0);
            }
        }
        let old_depths = [grid.forward.depth.clone(), grid.backward.depth.clone()];
        let versions = (grid.version, grid.backward_version);
        grid.decrease_steps(&graph).unwrap();
        assert_eq!(grid.step[0], if resources == 1 { 2. } else { 2.9 });
        assert_eq!(grid.version, versions.0 + 1);
        assert_eq!(grid.backward_version, versions.1 + i32::from(bidirectional));
        for (i, direction) in [true, false].into_iter().enumerate() {
            if !direction && !bidirectional {
                continue;
            }
            let d = grid.direction(direction);
            assert!(d
                .buckets
                .iter()
                .flatten()
                .flat_map(|b| &b.arcs)
                .all(|a| a.physical != 0));
            let factor = if resources == 1 { 2. } else { 1.4 };
            let expected: Vec<_> = old_depths[i]
                .iter()
                .map(|&depth| {
                    if depth < 1 {
                        1
                    } else {
                        (depth as f64 * factor) as i32
                    }
                })
                .collect();
            assert_eq!(d.depth, expected);
        }
        grid.step[0] = 0.05;
        let before = format!("{grid:?}");
        assert!(grid.decrease_steps(&graph).is_err());
        assert_eq!(format!("{grid:?}"), before);
    }
}

#[test]
fn node_restore_reorders_components_only_after_a_step_change_elsewhere() {
    use super::BucketGraph;
    for (resources, bidirectional) in [(1, false), (1, true), (2, true)] {
        let graph = dense_graph(resources);
        let mut parent = BucketGraph::prepare(&graph, [4.; 2], 20, bidirectional).unwrap();
        // Fixing removes every arc into vertex 2 without reordering components,
        // so its buckets stay marked reachable in the stored grid.
        let fixed: Vec<_> = graph.arcs.iter().map(|a| a.head == 2).collect();
        for direction in [&mut parent.forward, &mut parent.backward] {
            for bucket in direction.buckets.iter_mut().flatten() {
                bucket.arcs.retain(|arc| !fixed[arc.physical]);
            }
        }
        let vertex = parent.internal[2];
        assert!(parent.forward.buckets[vertex].iter().any(|b| b.reachable));
        let directions = |grid: &BucketGraph| format!("{:?}{:?}", grid.forward, grid.backward);
        let stored = directions(&parent);

        // No step change since the store: the stored order is kept.
        let mut child = parent.clone();
        child.restore_step_version(&graph).unwrap();
        assert_eq!(directions(&child), stored);

        // A sibling refines the steps; the next restore reorders on its own arcs.
        parent.clone().decrease_steps(&graph).unwrap();
        let mut detached = parent.clone();
        detached.detach_step_versions();
        let mut child = parent.clone();
        child.restore_step_version(&graph).unwrap();
        let mut expected = parent.clone();
        for forward in [true, false] {
            if !forward && !bidirectional {
                continue;
            }
            expected
                .order_components_preserving_depth(&graph, forward)
                .unwrap();
            expected.refresh_counts(&graph, forward);
            expected.regenerate_jumps(&graph, forward);
        }
        assert_eq!(directions(&child), directions(&expected));
        assert_ne!(directions(&child), stored);
        assert!(child.forward.buckets[vertex]
            .iter()
            .all(|b| !b.reachable && b.arcs.is_empty()));
        assert_eq!(child.forward.depth, parent.forward.depth);
        assert_eq!(child.backward.depth, parent.backward.depth);
        assert_eq!((child.step, child.version), (parent.step, parent.version));

        // The restore made this version current again for the whole lineage.
        let mut sibling = parent.clone();
        sibling.restore_step_version(&graph).unwrap();
        assert_eq!(directions(&sibling), stored);

        // A detached lineage never observes the other lineage's refinement.
        detached.restore_step_version(&graph).unwrap();
        assert_eq!(directions(&detached), stored);
    }
}

#[test]
fn bucket_refinement_indexes_old_cells_with_the_grid_row_width() {
    use super::{BucketGraph, Graph};
    use crate::graph::Window;
    use std::collections::BTreeSet;
    // Axis 0 spans 0.3 with step 0.1: the grid holds ⌊(0.3 + 1e-6)/0.1⌋ + 1 = 4
    // cells per row, while ⌊0.3/0.1⌋ + 1 = 3 because 0.3/0.1 rounds below 3.
    let mut graph = Graph::<2>::new(3, 2).unwrap();
    for v in 0..3 {
        graph.set_bounds(v, 0, 0., 0.3).unwrap();
        graph.set_bounds(v, 1, 0., 2.).unwrap();
    }
    graph.add_arc(0, 1, 0.).unwrap();
    for limit in [0.5, 1.5, 2.] {
        let id = graph.add_arc(1, 2, 0.).unwrap();
        graph.arc_mut(id).unwrap().bounds[1] = Some(Window::new(0., limit).unwrap());
    }
    let arcs = |grid: &BucketGraph, forward: bool| -> Vec<BTreeSet<usize>> {
        grid.direction(forward)
            .buckets
            .iter()
            .flatten()
            .map(|b| b.arcs.iter().map(|a| a.physical).collect())
            .collect()
    };
    for bidirectional in [false, true] {
        let mut grid = BucketGraph::prepare(&graph, [0.1, 1.], 20, bidirectional).unwrap();
        assert_eq!(grid.stride[grid.internal[1]][1], 4);
        grid.decrease_steps(&graph).unwrap();
        // Without fixing, refinement keeps exactly the arcs a fresh grid has.
        let fresh = BucketGraph::prepare(&graph, grid.step, 20, bidirectional).unwrap();
        for forward in [true, false] {
            if !forward && !bidirectional {
                continue;
            }
            assert_eq!(
                arcs(&grid, forward),
                arcs(&fresh, forward),
                "forward={forward}"
            );
        }
    }
}

#[test]
fn automatic_grid_preserves_large_scaled_window_precision() {
    use super::{BucketGraph, Graph};
    let mut graph = Graph::<2>::new(3, 1).unwrap();
    for vertex in 0..3 {
        graph.set_bounds(vertex, 0, 0., 220_000.123_4).unwrap();
    }
    let arc = graph.add_arc(0, 1, 0.).unwrap();
    graph.arc_mut(arc).unwrap().consumption[0] = 1.;
    graph.add_arc(1, 2, 0.).unwrap();
    let grid = BucketGraph::prepare(&graph, [0.; 2], 25, true).unwrap();
    assert_eq!(grid.step[0].to_bits(), 8_800.005_f64.to_bits());
    // The captured reference binary converts the scaled window to i32 and
    // obtains 8_800.004_8; retaining the exact grid unit avoids that overflow.
    assert_ne!(grid.step[0].to_bits(), 8_800.004_8_f64.to_bits());
}

#[cfg(feature = "clp")]
#[test]
fn successive_arc_exclusions_preserve_branch_grid_positions_and_window_hulls() {
    use super::{BucketGraph, Graph};
    use crate::graph::coupled::CoupledResource;
    use crate::Window;

    let mut graph = Graph::<2>::new(3, 2).unwrap();
    for v in 0..3 {
        for r in 0..2 {
            graph.set_bounds(v, r, 0., 10.).unwrap();
        }
    }
    for (id, lo, hi) in [(13, 0., 4.), (29, 3., 7.), (37, 6., 10.)] {
        graph.add_arc_with_id(id, 0, 1, 0.).unwrap();
        let arc = graph.arc_mut(id).unwrap();
        arc.bounds[0] = Some(Window::new(lo, hi).unwrap());
        arc.bounds[1] = Some(Window::new(10. - hi, 10. - lo).unwrap());
    }
    graph.add_arc_with_id(41, 1, 2, 0.).unwrap();
    graph
        .set_coupled_resources(&[CoupledResource::Selection {
            initial: 1,
            allowed: vec![1; 4],
            vertices: vec![],
            relaxed: false,
        }])
        .unwrap();

    let route = graph.elementary_route(&[13, 41]).unwrap().unwrap();
    let mut branch = graph.clone();
    branch.exclude_arcs(|a| a.id == 13);
    let mut descendant = branch.clone();
    descendant.exclude_arcs(|a| a.id == 37);
    assert!(!branch.same_topology(&descendant));
    assert_eq!(descendant.exact_route_feasibility(&route), Some(false));
    assert!(descendant.elementary_route(&route.arcs).unwrap().is_none());
    assert!(branch.elementary_route(&[37, 41]).unwrap().is_some());
    assert!(graph.elementary_route(&route.arcs).unwrap().is_some());
    for scalar_relaxation in [false, true] {
        if scalar_relaxation {
            descendant.set_coupled_resources(&[]).unwrap();
        }
        let grid = BucketGraph::prepare(&descendant, [2., 2.], 8, true).unwrap();
        let head = grid.internal[1];
        assert_eq!(grid.lower[head], [3., 3.]);
        assert_eq!(grid.upper[head], [7., 7.]);
        assert_eq!(grid.arc_order, [1, 3]);
    }
}

#[test]
fn refinement_preserves_parallel_arc_order_and_local_fixings() {
    use super::BucketGraph;
    for resources in [1, 2] {
        let graph = dense_graph(resources);
        let mut grid = BucketGraph::prepare(&graph, [4.; 2], 20, true).unwrap();
        // Parallel arcs use reverse physical order. Remove one in successive
        // cells and scramble storage so iteration order cannot mask a bug.
        let mut shuffled = grid.clone();
        for candidate in [&mut grid, &mut shuffled] {
            for direction in [&mut candidate.forward, &mut candidate.backward] {
                for bucket in direction.buckets.iter_mut().flatten() {
                    bucket
                        .arcs
                        .retain(|a| (a.physical + a.from.bucket) % 3 != 0);
                }
            }
        }
        for direction in [&mut shuffled.forward, &mut shuffled.backward] {
            for bucket in direction.buckets.iter_mut().flatten() {
                bucket.arcs.reverse();
            }
        }
        grid.decrease_steps(&graph).unwrap();
        shuffled.decrease_steps(&graph).unwrap();
        for forward in [true, false] {
            let direction = grid.direction(forward);
            assert_eq!(
                format!("{direction:?}"),
                format!("{:?}", shuffled.direction(forward))
            );
            let mut maximum = 0;
            for (v, row) in direction.buckets.iter().enumerate() {
                let degree = graph
                    .arcs
                    .iter()
                    .filter(|a| a.tail == grid.order[v])
                    .count();
                for bucket in row.iter().filter(|b| b.reachable) {
                    maximum += degree;
                    let ordinary: Vec<_> = bucket
                        .arcs
                        .iter()
                        .filter(|a| a.jump.is_none())
                        .map(|a| a.physical)
                        .collect();
                    let expected: Vec<_> = grid
                        .arc_order
                        .iter()
                        .copied()
                        .filter(|i| ordinary.contains(i))
                        .collect();
                    assert_eq!(ordinary, expected);
                    if resources == 1 {
                        // A step of 4 becomes 2, so each pair of new cells
                        // inherits exactly one old cell's excluded arcs.
                        let parent = bucket.id.bucket / 2;
                        assert!(ordinary.iter().all(|&i| (i + parent) % 3 != 0));
                    }
                }
            }
            assert_eq!(direction.maximum_arcs, maximum);
            let before = format!("{direction:?}");
            grid.regenerate_jumps(&graph, forward);
            assert_eq!(before, format!("{:?}", grid.direction(forward)));
        }
    }
}

#[test]
fn one_dimensional_predecessors_skip_gaps_and_reset_at_each_vertex() {
    use super::BucketGraph;
    let mut graph = dense_graph(1);
    for (index, arc) in graph.edit().arcs.iter_mut().enumerate() {
        arc.consumption[0] = 4. * (1 + index % 3) as f64;
    }
    let grid = BucketGraph::prepare(&graph, [1., 0.], 20, true).unwrap();
    for direction in [&grid.forward, &grid.backward] {
        let mut skipped_gap = false;
        for row in &direction.buckets {
            for (k, bucket) in row.iter().enumerate() {
                let expected = row[..k].iter().rev().find(|b| b.reachable).map(|b| b.id);
                skipped_gap |= bucket.reachable && expected.is_some_and(|id| id.bucket + 1 < k);
                assert_eq!(bucket.predecessors.len(), usize::from(expected.is_some()));
                assert_eq!(
                    bucket.predecessors.first().map(|p| (p.bucket, p.minimum)),
                    expected.map(|id| (id, 0))
                );
            }
        }
        assert!(skipped_gap);
    }
}

#[test]
fn two_dimensional_predecessors_match_exhaustive_reachable_frontiers() {
    use super::{components::grid_predecessors, BucketId};
    for mask in 0..512 {
        let reached: [bool; 9] = std::array::from_fn(|i| mask & (1 << i) != 0);
        for bucket in 0..9 {
            let id = BucketId { vertex: 2, bucket };
            let mut actual = Vec::new();
            grid_predecessors(id, 3, &reached, &mut actual);
            // Enumerate the rectangle and discard every cell dominated
            // by another reachable cell in both coordinates.
            let candidates: Vec<_> = (0..bucket)
                .filter(|&i| reached[i] && i % 3 <= bucket % 3)
                .collect();
            let frontier: Vec<_> = candidates
                .iter()
                .rev()
                .copied()
                .filter(|&i| {
                    !candidates
                        .iter()
                        .any(|&j| j != i && j / 3 >= i / 3 && j % 3 >= i % 3)
                })
                .collect();
            assert_eq!(actual.len(), frontier.len(), "mask {mask}, bucket {bucket}");
            for (k, pred) in actual.iter().enumerate() {
                assert_eq!(
                    pred.bucket,
                    BucketId {
                        vertex: 2,
                        bucket: frontier[k]
                    }
                );
                assert_eq!(
                    pred.minimum,
                    frontier.get(k + 1).map_or(0, |next| (next / 3 + 1) * 3)
                );
            }
        }
    }
}
