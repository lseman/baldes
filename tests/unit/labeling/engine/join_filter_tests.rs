use super::*;

#[test]
fn join_masks_match_scalar_rejections_at_boundaries_and_offsets() {
    let values = [
        f64::NEG_INFINITY,
        -EPSILON,
        -0.,
        0.,
        EPSILON,
        1. - EPSILON,
        (1. - EPSILON).next_down(),
        1.,
        1. + EPSILON,
        (1. + EPSILON).next_up(),
        f64::INFINITY,
        f64::NAN,
    ];
    let columns = [values.to_vec(), values.iter().copied().rev().collect()];
    let upper = [1. + EPSILON, 2. + EPSILON];
    let initial = [0., 1.];
    for x in values {
        let f = [x, 1.];
        for start in 0..=values.len() - 8 {
            let windows = JoinFilter::Windows.rejected(&f, &columns, start);
            let consumption =
                JoinFilter::Consumption { upper, initial }.rejected(&f, &columns, start);
            for lane in 0..8 {
                let b = |r: usize| columns[r][start + lane];
                assert_eq!(
                    windows & (1 << lane) != 0,
                    (0..2).any(|r| b(r) + EPSILON < f[r])
                );
                assert_eq!(
                    consumption & (1 << lane) != 0,
                    (0..2).any(|r| upper[r] < f[r] + b(r) - initial[r])
                );
            }
        }
    }
}
