//! Run with `cargo run --release --example paired_composition_bench`.
//! Each size processes about three million inner segments with a reused map.
use baldes::graph::coupled::descriptor::{
    FrontOperationPolicy, FrontierBudget, FrontierOutcome, PreparedCompositionMap,
    PreparedSlopeFunction,
};
use std::{hint::black_box, time::Instant};

fn alternating(segments: usize, delta: f64) -> PreparedSlopeFunction {
    let pairs = std::iter::once((0., 0.))
        .chain((1..=segments).map(|i| {
            let slope = if i % 2 == 0 { 1. + delta } else { 1. - delta };
            (slope, i as f64)
        }))
        .collect();
    PreparedSlopeFunction::from_prepared_pairs(pairs).unwrap()
}

fn main() {
    for segments in [4, 32, 256] {
        let inner = alternating(segments, 0.25);
        let outer = alternating(segments, 0.5);
        let budget = FrontierBudget::default();
        let FrontierOutcome::Complete(map) = PreparedCompositionMap::new(&inner, budget) else {
            panic!("failed to prepare {segments} segments");
        };
        let iterations = 3_000_000 / segments;
        let mut checksum = 0u64;
        let start = Instant::now();
        for _ in 0..iterations {
            let result = map.compose(
                black_box(&outer),
                0.,
                segments as f64,
                FrontOperationPolicy::StrictDomain,
                budget,
            );
            let FrontierOutcome::Complete(front) = result else {
                panic!("composition failed for {segments} segments");
            };
            for (x, y) in front.pairs() {
                checksum = checksum
                    .wrapping_mul(31)
                    .wrapping_add(x.to_bits() ^ y.to_bits());
            }
        }
        let ns = start.elapsed().as_nanos() / iterations as u128;
        println!(
            "segments={segments} iterations={iterations} ns_per_call={ns} checksum={checksum}"
        );
    }
}
