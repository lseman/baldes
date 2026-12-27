use super::*;

#[test]
fn doubled_retry_mode_keeps_its_base_alpha_instead_of_applying_angle_updates() {
    // Native updateAfterPricingProblemSolution, mode 2 and round zero:
    // no columns leaves base .8 unchanged, then doubles distance from one.
    for (gradient, columns) in [(1., 0), (1., 1), (-1., 1)] {
        let mut smoothing = DualPriceSmoothing::new(Parameters {
            alpha_factor: 2.,
            initial_alpha: 0.8,
            ..Default::default()
        });
        smoothing.center = vec![0.];
        smoothing.pricing = vec![1.];
        smoothing.raw = vec![2.];
        smoothing.active = true;
        smoothing.after_pricing(&Feedback {
            negative_columns: columns,
            subgradient_available: true,
            subgradient: vec![gradient],
            lagrangian: f64::NEG_INFINITY,
            phase: 0,
        });
        assert_eq!(smoothing.alpha, 0.8);
        assert_eq!(
            smoothing.effective_alpha,
            if columns == 0 {
                1. - 2. * (1. - 0.8)
            } else {
                0.8
            }
        );
    }
}

#[test]
fn retry_stop_uses_the_native_relative_and_absolute_zero_gate() {
    let mut smoothing = DualPriceSmoothing::new(Parameters {
        alpha_factor: 0.5,
        ..Default::default()
    });
    smoothing.alpha = 0.666667;
    smoothing.effective_alpha = smoothing.alpha;
    smoothing.misprices = 2;
    smoothing.active = true;
    smoothing.center = vec![0.];
    smoothing.raw = vec![2.];
    smoothing.pricing = vec![1.];
    smoothing.after_pricing(&Feedback {
        negative_columns: 0,
        subgradient_available: false,
        subgradient: vec![],
        lagrangian: f64::NEG_INFINITY,
        phase: 0,
    });
    // Actual native replay at this public mutable state. The alpha lies just
    // above the absolute epsilon, but below its relative+absolute stop gate.
    assert_eq!(smoothing.effective_alpha, 1.0000000000287557e-6);
    assert!(!smoothing.active);
    assert_eq!(smoothing.pricing, smoothing.raw);
}

#[test]
fn angle_increase_respects_the_near_one_relative_margin() {
    let mut smoothing = DualPriceSmoothing {
        alpha: 0.9989989999001,
        center: vec![0.],
        pricing: vec![1.],
        ..Default::default()
    };
    smoothing.after_pricing(&Feedback {
        negative_columns: 1,
        subgradient_available: true,
        subgradient: vec![-1.],
        lagrangian: f64::NEG_INFINITY,
        phase: 0,
    });
    // Equality with .999 - (max(|alpha|,.999)*1e-10 + tolerance)
    // is not below the native gate. The former min incorrectly increased it.
    assert_eq!(smoothing.alpha, 0.9989989999001);
}

#[test]
fn unavailable_solution_moves_to_raw_center_without_replacing_direction() {
    let mut smoothing = DualPriceSmoothing::new(Parameters {
        beta_factor: 0.5,
        ..Parameters::default()
    });
    smoothing.center = vec![0., 0.];
    smoothing.raw = vec![2., 3.];
    smoothing.pricing = vec![1., 1.];
    smoothing.subgradient = vec![0.6, 0.8];
    smoothing.after_pricing(&Feedback {
        negative_columns: 0,
        subgradient_available: false,
        subgradient: vec![1., 1.],
        lagrangian: 100.,
        phase: 0,
    });
    smoothing.after_master(&[3., 4.], &[RowSense::Equal; 2], 1., 0, false);
    assert_eq!(smoothing.center, [2., 3.]);
    assert_eq!(smoothing.subgradient, [0.6, 0.8]);
    assert!(!smoothing.directional_available);
}

#[test]
fn unavailable_pricing_solution_retains_the_previous_angle() {
    for previous in [0.25, f64::NAN] {
        let mut smoothing = DualPriceSmoothing::new(Parameters::default());
        smoothing.angle = previous;
        smoothing.center = vec![0., 0.];
        smoothing.pricing = vec![1., -1.];
        smoothing.after_pricing(&Feedback {
            negative_columns: 0,
            subgradient_available: false,
            subgradient: vec![1., 1.],
            lagrangian: f64::NEG_INFINITY,
            phase: 0,
        });
        assert!(smoothing.angle == previous || smoothing.angle.is_nan() && previous.is_nan());
        assert_eq!(smoothing.alpha, 0.4);
    }
}

#[test]
fn directional_point_matches_compiled_r101_pricing_point() {
    let mut smoothing = DualPriceSmoothing::new(Parameters {
        beta_factor: 0.5,
        ..Parameters::default()
    });
    smoothing.center = vec![0., 2.76, 2.76, 2.76, 2.76, 2.76];
    smoothing.raw = vec![0., 5.52, 5.52, 5.52, 5.52, 5.52];
    smoothing.subgradient = vec![
        0.,
        -0.8944271909999159,
        0.22360679774997896,
        0.22360679774997896,
        0.22360679774997896,
        0.22360679774997896,
    ];
    smoothing.senses = vec![
        RowSense::LessEqual,
        RowSense::Equal,
        RowSense::Equal,
        RowSense::Equal,
        RowSense::Equal,
        RowSense::Equal,
    ];
    smoothing.publish(0.4, true);
    assert_eq!(
        smoothing.pricing,
        vec![
            0.,
            1.5890311703550772,
            4.5164532444673835,
            4.5164532444673835,
            4.5164532444673835,
            4.5164532444673835
        ]
    );
}

#[test]
// Preserve the recorded binary64 inputs from the reference pricing workflow.
#[allow(clippy::approx_constant)]
fn automatic_direction_is_invalidated_before_pending_center_installation() {
    // Fractional three-customer workflow, first pricing after a capacity
    // row: the reference retains its old vector but clears its validity.
    let mut smoothing = DualPriceSmoothing::new(Parameters {
        beta_factor: 1.,
        ..Parameters::default()
    });
    smoothing.pricing = vec![
        0.,
        1.7071067811865475,
        1.7071067811865475,
        1.7071067811865475,
    ];
    smoothing.raw = smoothing.pricing.clone();
    smoothing.after_pricing(&Feedback {
        subgradient_available: true,
        negative_columns: 0,
        subgradient: vec![0., -2., -2., 1.],
        lagrangian: 5.121320343559642,
        phase: 0,
    });
    smoothing.restart_schedule(2);
    smoothing.after_master(
        &[
            0.,
            1.414213562373095,
            1.414213562373095,
            1.414213562373095,
            -0.5857864376269051,
        ],
        &[
            RowSense::LessEqual,
            RowSense::Equal,
            RowSense::Equal,
            RowSense::Equal,
            RowSense::LessEqual,
        ],
        1.,
        2,
        false,
    );
    assert_eq!(
        smoothing.pricing,
        vec![
            0.,
            1.5606601717798212,
            1.5606601717798212,
            1.5606601717798212,
            -0.29289321881345254
        ]
    );
}

#[test]
fn mispricing_retry_retains_the_first_angle() {
    let mut smoothing = DualPriceSmoothing {
        center: vec![0.],
        pricing: vec![1.],
        active: true,
        ..Default::default()
    };
    let mut feedback = Feedback {
        subgradient_available: true,
        negative_columns: 0,
        subgradient: vec![1.],
        lagrangian: f64::NEG_INFINITY,
        phase: 0,
    };
    assert!(smoothing.after_pricing(&feedback));
    assert_eq!(smoothing.angle, 1.);
    assert_eq!(smoothing.misprices, 1);
    feedback.subgradient = vec![-1.];
    assert!(!smoothing.after_pricing(&feedback));
    assert_eq!(smoothing.angle, 1.);
}

#[test]
fn effective_alpha_preserves_compiled_operation_order() {
    let mut smoothing = DualPriceSmoothing::default();
    smoothing.alpha = 0.09000000000000002;
    smoothing.effective_alpha = smoothing.alpha;
    smoothing.center = vec![0.];
    smoothing.pricing = vec![1.];
    smoothing.active = true;
    assert!(smoothing.after_pricing(&Feedback {
        subgradient_available: true,
        negative_columns: 0,
        subgradient: vec![1.],
        lagrangian: f64::NEG_INFINITY,
        phase: 0,
    }));
    // R101/5 pricing call 11, directly observed in the compiled reference.
    assert_eq!(smoothing.effective_alpha, -0.8199999999999998);
}

#[test]
fn angle_threshold_is_independent_of_bound_tolerance() {
    for (angle, expected_alpha) in [(2e-12, 0.4), (-2e-12, 0.55), (5e-13, 0.5), (-5e-13, 0.5)] {
        let mut smoothing = DualPriceSmoothing {
            center: vec![0., 0.],
            pricing: vec![1., 0.],
            ..Default::default()
        };
        assert!(!smoothing.after_pricing(&Feedback {
            subgradient_available: true,
            negative_columns: 1,
            subgradient: vec![angle, 1.],
            lagrangian: f64::NEG_INFINITY,
            phase: 1,
        }));
        assert_eq!(smoothing.alpha, expected_alpha, "angle {angle}");
    }
}

#[test]
fn row_remapping_compacts_pending_center_and_handles_short_maps() {
    let mut smoothing = DualPriceSmoothing {
        center: vec![1., 2., 3., 4.],
        raw: vec![5., 6., 7., 8.],
        pricing: vec![9., 10., 11., 12.],
        subgradient: vec![13., 14., 15., 16.],
        angle_center: vec![17., 18., 19., 20.],
        senses: vec![
            RowSense::Equal,
            RowSense::LessEqual,
            RowSense::GreaterEqual,
            RowSense::Equal,
        ],
        next_center: Some((vec![21., 22., 23., 24.], vec![25., 26., 27., 28.])),
        excluded_rows: vec![0, 1, 2, 3],
        ..Default::default()
    };

    smoothing.remap_rows(&[Some(0), None, Some(1)]);

    assert_eq!(smoothing.center, [1., 3.]);
    assert_eq!(smoothing.raw, [5., 7.]);
    assert_eq!(smoothing.pricing, [9., 11.]);
    assert_eq!(smoothing.subgradient, [13., 15.]);
    assert_eq!(smoothing.angle_center, [17., 19.]);
    assert_eq!(smoothing.senses, [RowSense::Equal, RowSense::GreaterEqual]);
    assert_eq!(
        smoothing.next_center,
        Some((vec![21., 23.], vec![25., 27.]))
    );
    assert_eq!(smoothing.excluded_rows, [0, 1]);

    smoothing.remap_rows(&[]);
    assert!(smoothing.center.is_empty());
    assert!(smoothing.raw.is_empty());
    assert!(smoothing.pricing.is_empty());
    assert_eq!(smoothing.next_center, Some((vec![], vec![])));
}

#[test]
fn resumed_automatic_schedule_continues_from_the_floored_previous_alpha() {
    // Native recordStabilizationInfo/setupStab: a resumed solve (cut round
    // or child node) starts at max(previous alpha, 0.5) in automatic mode.
    for (previous, expected) in [(0.55, 0.55), (0.25, 0.5), (0.5 - 5e-7, 0.5 - 5e-7)] {
        let parent = DualPriceSmoothing {
            alpha: previous,
            ..Default::default()
        };
        let mut child = DualPriceSmoothing::default();
        child.inherit_center(&parent, 0);
        assert_eq!(child.alpha, expected);
    }
    // A fixed factor below one ignores the recorded alpha.
    let mut parent = DualPriceSmoothing::new(Parameters {
        alpha_factor: 0.3,
        ..Default::default()
    });
    parent.alpha = 0.9;
    let mut child = DualPriceSmoothing::new(Parameters {
        alpha_factor: 0.3,
        ..Default::default()
    });
    child.inherit_center(&parent, 0);
    assert_eq!(child.alpha, 0.3f32 as f64);
}

#[test]
fn active_smoothing_centers_on_the_priced_point_without_a_subgradient() {
    // Native updateOnLagrBoundChange centers participating rows on their
    // smoothed value whether or not a best pricing solution exists.
    let mut smoothing = DualPriceSmoothing {
        center: vec![0., 0.],
        raw: vec![2., 3.],
        pricing: vec![1., 1.5],
        active: true,
        ..Default::default()
    };
    smoothing.after_pricing(&Feedback {
        negative_columns: 0,
        subgradient_available: false,
        subgradient: vec![1., 1.],
        lagrangian: 100.,
        phase: 0,
    });
    smoothing.after_master(&[3., 4.], &[RowSense::Equal; 2], 1., 0, false);
    assert_eq!(smoothing.center, [1., 1.5]);
}

#[test]
fn plain_smoothing_does_not_clamp_row_signs() {
    // recomputeSmoothedValue clamps only on its directional branch.
    let mut smoothing = DualPriceSmoothing {
        center: vec![1.],
        raw: vec![1.],
        senses: vec![RowSense::LessEqual],
        ..Default::default()
    };
    smoothing.publish(0.5, false);
    assert_eq!(smoothing.pricing, [1.]);
    let mut directional = DualPriceSmoothing::new(Parameters {
        beta_factor: 0.5,
        ..Parameters::default()
    });
    directional.center = vec![1.];
    directional.raw = vec![2.];
    directional.senses = vec![RowSense::LessEqual];
    directional.publish(0.5, true);
    assert_eq!(directional.pricing, [0.]);
}

#[test]
fn automatic_direction_without_incumbent_subgradient_still_clamps() {
    // With beta factor one and no valid incumbent subgradient the reference
    // uses a zero incumbent angle: the raw dual on the directional branch.
    let mut smoothing = DualPriceSmoothing::new(Parameters {
        beta_factor: 1.,
        ..Parameters::default()
    });
    smoothing.center = vec![0., 1.];
    smoothing.raw = vec![1., 3.];
    smoothing.senses = vec![RowSense::Equal, RowSense::LessEqual];
    smoothing.publish(0.5, true);
    assert_eq!(smoothing.pricing[0], 0.5);
    assert_eq!(smoothing.pricing[1], 0.);
}

#[test]
fn centre_without_subgradient_invalidates_the_direction() {
    let mut smoothing = DualPriceSmoothing::new(Parameters {
        beta_factor: 1.,
        ..Parameters::default()
    });
    smoothing.center = vec![0.];
    smoothing.raw = vec![1.];
    smoothing.pricing = vec![1.];
    for (available, expected) in [(true, true), (false, false)] {
        smoothing.center_bound = f64::NEG_INFINITY;
        smoothing.after_pricing(&Feedback {
            negative_columns: 1,
            subgradient_available: available,
            subgradient: vec![1.],
            lagrangian: 1.,
            phase: 0,
        });
        assert_eq!(smoothing.directional_available, expected);
    }
}

#[test]
fn smoothing_gate_uses_the_relative_and_absolute_zero_test() {
    for (alpha, active) in [(1e-6, false), (1e-6 + 1e-12, true)] {
        let mut smoothing = DualPriceSmoothing {
            alpha,
            ..Default::default()
        };
        smoothing.after_master(&[1.], &[RowSense::Equal], 0., 0, false);
        assert_eq!(smoothing.active, active, "{alpha}");
    }
}

#[test]
fn smoothing_center_acceptance_matches_native_binary64_boundaries() {
    let capture: serde_json::Value =
        serde_json::from_str(include_str!("center_comparison_capture.json")).unwrap();
    let cases = capture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 1064);
    assert_eq!(capture["old_addition_mismatches"], 45);
    for case in cases {
        let old = f64::from_bits(case["old_bits"].as_u64().unwrap());
        let new = f64::from_bits(case["new_bits"].as_u64().unwrap());
        let accepted = case["accepted"].as_bool().unwrap();
        let mut smoothing = DualPriceSmoothing::default();
        smoothing.after_master(&[0.], &[RowSense::Equal], 0., 0, false);
        smoothing.center_bound = old;
        smoothing.center_phase = 0;
        smoothing.after_pricing(&Feedback {
            negative_columns: 1,
            subgradient_available: false,
            subgradient: vec![],
            lagrangian: new,
            phase: 0,
        });
        assert_eq!(
            smoothing.center_bound.to_bits(),
            if accepted { new } else { old }.to_bits(),
            "{case}"
        );
    }
}
