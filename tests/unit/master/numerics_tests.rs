use super::ExactSum;

#[test]
fn exact_sum_preserves_cancellation_and_rounds_objective_up() {
    let mut sum = ExactSum::default();
    for x in [1e16, 1., -1e16] {
        sum.add(x).unwrap();
    }
    assert_eq!(sum.upper(), Some(1.));
    sum.add(-1.).unwrap();
    assert_eq!(sum.sign(), 0.);
    sum.add(1.).unwrap();
    sum.add(f64::EPSILON / 4.).unwrap();
    assert_eq!(sum.upper(), Some(f64::from_bits(1f64.to_bits() + 1)));
}

#[test]
fn exact_sum_keeps_residuals_after_overflow_and_leading_term_cancellation() {
    let mut sum = ExactSum::default();
    sum.add(f64::MAX).unwrap();
    sum.add(1.).unwrap();
    sum.add(f64::MIN_POSITIVE).unwrap();
    assert!(sum.add(f64::MAX).is_none());
    sum.add(-f64::MAX).unwrap();
    assert_eq!(sum.upper(), Some(1f64.next_up()));
    sum.add(-1.).unwrap();
    assert!(sum.product_upper(f64::INFINITY, 0.).is_none());
    assert_eq!(sum.upper(), Some(f64::MIN_POSITIVE));
}

#[test]
fn fractional_product_upper_preserves_subnormal_remainders_and_cancellation() {
    let unit = f64::from_bits(1);
    for n in -31i32..=31 {
        for k in -31..=31 {
            let mut sum = ExactSum::default();
            sum.product_upper(f64::from(n) * unit, f64::from(k) / 8.)
                .unwrap();
            let rounded_units = sum.upper().unwrap() / unit;
            let numerator = n * k;
            let ceiling = -(-numerator).div_euclid(8);
            assert!(rounded_units >= f64::from(ceiling), "n={n}, k={k}");
            assert!(rounded_units <= f64::from(ceiling + 1), "n={n}, k={k}");
        }
    }
    let mut sum = ExactSum::default();
    sum.product_upper(unit, 2.5).unwrap();
    sum.add(-2. * unit).unwrap();
    assert_eq!(sum.upper(), Some(unit));

    let mut exact = ExactSum::default();
    exact.product_upper(f64::MIN_POSITIVE, 0.5).unwrap();
    assert_eq!(exact.upper(), Some(f64::MIN_POSITIVE / 2.));
    exact.product_upper(0., 0.5).unwrap();
    assert_eq!(exact.upper(), Some(f64::MIN_POSITIVE / 2.));
}

#[test]
fn finite_sums_near_the_binary64_limit_keep_the_half_ulp_residual() {
    let small = -3. * 2f64.powi(970);
    for terms in [[f64::MAX, small], [small, f64::MAX]] {
        let mut sum = ExactSum::default();
        for term in terms {
            sum.add(term).unwrap();
        }
        let upper = f64::MAX.next_down();
        assert_eq!(sum.upper(), Some(upper));
        assert_eq!(sum.compare(upper), Some(std::cmp::Ordering::Less));
        assert_eq!(
            sum.compare(upper.next_down()),
            Some(std::cmp::Ordering::Greater)
        );
        sum.add(-upper).unwrap();
        assert_eq!(sum.upper(), Some(-2f64.powi(970)));
    }
}
