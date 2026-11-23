use super::*;

#[test]
fn disposable_windows_compare_opposite_finite_extremes_without_overflow() {
    let window = Window::new(-f64::MAX, f64::MAX).unwrap();
    for endpoint in [-f64::MAX, f64::MAX] {
        let mut arrival = ExactSum::default();
        arrival.add(endpoint).unwrap();
        assert_eq!(project_arrival(&mut arrival, window, false), Some(true));
        assert_eq!(arrival.compare(endpoint), Some(std::cmp::Ordering::Equal));
    }
}

#[test]
fn fractional_arrivals_keep_the_residual_across_rejected_integer_windows() {
    for (rounded, residual, first_integer) in
        [(1., f64::EPSILON / 2., 2.), (-1., -f64::EPSILON / 2., -1.)]
    {
        let mut arrival = ExactSum::default();
        arrival.add(rounded).unwrap();
        arrival.add(residual).unwrap();
        let missed = Window::new(first_integer - 1., first_integer - 0.5).unwrap();
        assert_eq!(project_arrival(&mut arrival, missed, true), Some(false));
        let next = Window::new(first_integer, first_integer + 1.).unwrap();
        assert_eq!(project_arrival(&mut arrival, next, true), Some(true));
        assert_eq!(
            arrival.compare(first_integer),
            Some(std::cmp::Ordering::Equal)
        );
    }
}
