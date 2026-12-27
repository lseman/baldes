use super::*;
use crate::Window;

#[test]
fn nested_and_shared_parents_transform_suffix_coefficients_in_slot_order() {
    let cumulative = |slot, increment, weight| NumericOperation::Cumulative {
        slot,
        increment,
        weight,
        cost_coefficient: 1.,
    };
    let dependent = |slot, parent, offset, factor| NumericOperation::Dependent {
        slot,
        parent,
        offset,
        factor,
        bounds: Window::new(-50., 50.).unwrap(),
    };
    let operations = [
        cumulative(0, 1., 2.),
        dependent(1, 0, 3., 2.),
        cumulative(2, -2., -1.),
        dependent(3, 1, 4., -3.),
        dependent(4, 0, -1., 0.5),
    ];
    let map = BackwardAffineMap::prepare(&operations, 5, 1., false).unwrap();
    assert_eq!(map.constant, 4.);
    assert_eq!(map.offsets, [1., 5., -2., -11., -0.5]);
    let mut rows = map
        .entry_bounds()
        .map(|bound| bound.coefficients.as_slice());
    assert_eq!(rows.next().unwrap(), [2., 1., 0., 0., 0.]);
    assert_eq!(rows.next().unwrap(), [-6., -3., 0., 1., 0.]);
    assert_eq!(rows.next().unwrap(), [0.5, 0., 0., 0., 1.]);
    assert!(rows.next().is_none());
    let mut costs = map.coefficients.clone();
    map.add_suffix_coefficients(&mut costs, &[-1., 1., 0.125, 2., 4.])
        .unwrap();
    assert_eq!(costs, [-7., -5., -0.875, 2., 4.]);

    // The diagonal cancels the large prefix before later slots contribute.
    let large = 2_f64.powi(54);
    let mut costs = [large, 0., 0., 0., 0.];
    map.add_suffix_coefficients(&mut costs, &[-large, 0.5, 0., 0., 0.])
        .unwrap();
    assert_eq!(costs[0], 1.);
    assert!(map
        .add_suffix_coefficients(&mut costs, &[0., f64::MAX, 0., 0., 0.])
        .is_err());
}
