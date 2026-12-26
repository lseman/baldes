use super::*;

#[test]
fn merges_rows_and_keeps_only_the_dual_feasible_prefix() {
    let batch = ColumnBatch::prepare(
        &[
            (5., &[(1, 3.), (0, 2.), (1, -3.)]),
            (1., &[(0, 1.)]),
            (3., &[(1, 1.)]),
        ],
        2,
        &[2., 1.],
        true,
        1e-7,
    )
    .unwrap();
    assert_eq!(batch.starts, [0, 1, 2]);
    assert_eq!(batch.indices, [0, 0, 1]);
    assert_eq!(batch.values, [2., 1., 1.]);
    assert_eq!(batch.reduced, [1.]);
}

#[test]
fn rejects_nonfinite_sums_even_without_a_solution() {
    let entries = [(0, f64::MAX), (0, f64::MAX)];
    assert!(entries_of(&entries, 1).is_err());
    assert!(ColumnBatch::prepare(&[(0., &entries)], 1, &[], false, 0.).is_err());
}
