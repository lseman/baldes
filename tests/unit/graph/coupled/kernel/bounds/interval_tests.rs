use super::{dot, Range};

#[test]
fn mixed_dots_match_ordered_interval_products_under_cancellation() {
    let points = [1e16, 1., -1e16, f64::from_bits(1)];
    let ranges = [
        Range::point(1.),
        Range { lo: -2., hi: 3. },
        Range::point(1.),
        Range::point(-0.5),
    ];
    let expected = points
        .iter()
        .zip(ranges)
        .fold(Range::point(0.), |sum, (&x, y)| {
            sum.add(Range::point(x).multiply(y))
        });
    assert_eq!(dot(&points, &ranges), expected);
    assert_eq!(dot(&ranges, &points), expected);
    assert_eq!(dot(&points.map(Range::point), &ranges), expected);
    assert_eq!(dot(&points[..3], &ranges), Range::unknown());
}

#[test]
fn roundoff_bound_rejects_unbounded_magnitudes_and_excessive_term_counts() {
    let sum = Range::point(1.);
    assert_eq!(
        sum.with_sum_roundoff(Range::unknown(), 1.),
        Range::unknown()
    );
    assert_eq!(
        sum.with_sum_roundoff(sum, (1u64 << 51) as f64),
        Range::unknown()
    );
}
