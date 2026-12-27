use super::*;

#[test]
fn original_rounding_precedes_association_and_survives_resume_without_option_reinstall() {
    let mut v = variable();
    v.cost = -0.1234567893;
    v.integer = false;
    v.arcs = vec![(0, 0.5), (2, 0.5)];
    for mode in [cg::BoundMode::Numerical, cg::BoundMode::Certified] {
        let (problem, registry) = compile_pricing_variables(alternatives(), &[v.clone()]).unwrap();
        let mut configured = options();
        configured.cg.bound_mode = mode;
        registry.configure_pricing(&mut configured);
        let output = solve(problem, configured).unwrap();
        let raw = v.cost * 0.5;
        assert_eq!(output.master.lp, raw);
        assert!(output.master.bound <= raw);
        assert!(raw - output.master.bound < 1e-12);
        let cached = output.snapshot.state.oracles[0].solver.graph.arcs[0].reduced_cost;
        assert_eq!(cached, -0.061728395);
        assert_ne!(cached, (raw * 1e8 + 0.5).floor() / 1e8);
        let resumed = output.snapshot.solve(options()).unwrap();
        assert_eq!(resumed.master.lp, raw);
        assert_eq!(
            resumed.snapshot.state.oracles[0].solver.graph.arcs[0].reduced_cost,
            cached
        );
    }
}

#[test]
fn original_cost_cache_preserves_base_costs_overlapping_associations_and_appended_rows() {
    let mut problem = alternatives();
    problem.rows.push(Row {
        sense: RowSense::Equal,
        rhs: 1.,
    });
    problem.networks[0].graph.arc_mut(0).unwrap().cost = 0.125;
    problem.networks[0].arc_entries[0] = vec![(0, 0.25)];
    let mut first = variable();
    first.integer = false;
    first.cost = -0.1234567893;
    first.entries = vec![(0, 0.125)];
    first.arcs = vec![(0, 0.5), (2, 0.5)];
    let mut second = first.clone();
    second.id = 1;
    second.cost = 0.3333333333;
    second.arcs = vec![(0, -0.25)];
    let (problem, registry) =
        compile_pricing_variables(problem, &[first.clone(), second.clone()]).unwrap();
    let mut network: OracleNetwork<2> = problem.networks.into_iter().next().unwrap().into();
    let index = network
        .graph
        .arcs
        .iter()
        .enumerate()
        .map(|(p, a)| (a.id, p))
        .collect();
    Arc::make_mut(&mut network.arc_entries)[0].push((1, 0.7));
    let round = |c: f64| (c * 1e8 + 0.5).floor() / 1e8;
    let expected = 0.125 - 0.1 * 0.25 - 0.2 * 0.7
        + round(first.cost - 0.1 * 0.125) * 0.5
        + round(second.cost - 0.1 * 0.125) * -0.25;
    let cached = registry.costs[0]
        .cached(&network, &index, &[0.1, 0.2], 0)
        .unwrap();
    assert_eq!(cached[0], expected);
    Arc::make_mut(&mut network.arc_entries)[0][0].1 = 9.;
    assert!(registry.costs[0]
        .cached(&network, &index, &[0.1, 0.2], 0)
        .is_none());
}

#[test]
fn original_cost_decomposition_copies_the_association_to_new_physical_arcs() {
    let mut v = variable();
    v.integer = false;
    v.cost = -0.1234567893;
    v.arcs = vec![(0, 0.5), (2, 0.5)];
    let (mut problem, registry) = compile_pricing_variables(alternatives(), &[v]).unwrap();
    let network = &mut problem.networks[0];
    let cost = network.graph.arcs[0].cost;
    let copy = network.graph.add_arc(0, 1, cost).unwrap();
    network.arc_entries.push(network.arc_entries[0].clone());
    let mut model = registry.costs[0].clone();
    model.copy_arcs(std::iter::once((copy, 0)));
    let network: OracleNetwork<2> = problem.networks.into_iter().next().unwrap().into();
    let index = network
        .graph
        .arcs
        .iter()
        .enumerate()
        .map(|(p, a)| (a.id, p))
        .collect();
    let cached = model.cached(&network, &index, &[], 0).unwrap();
    assert_eq!(cached[0], -0.061728395);
    assert_eq!(cached[index[&copy]], cached[0]);
}

fn alternatives() -> Problem<2> {
    let mut graph = Graph::<2>::new(4, 0).unwrap();
    for (tail, head) in [(0, 1), (1, 3), (0, 2), (2, 3)] {
        graph.add_arc(tail, head, 0.).unwrap();
    }
    Problem {
        rows: vec![],
        networks: vec![Network {
            id: 7,
            graph,
            multiplicity: Window {
                lower: 0.,
                upper: 1.,
            },
            arc_entries: vec![vec![]; 4],
            route_entries: vec![],
            activity_entries: vec![],
        }],
    }
}

fn variable() -> OriginalPricingVariable {
    OriginalPricingVariable {
        accumulated_resource: None,
        network: 7,
        id: 0,
        cost: -1.,
        entries: vec![],
        arcs: vec![(0, 1.), (2, 1.)],
        integer: true,
        priority: 3.,
    }
}

#[test]
fn original_registration_retains_explicit_selection_metadata() {
    let (_, registry) = compile_pricing_variables(alternatives(), &[variable()]).unwrap();
    let mut tree = ModelTreeOptions::default();
    tree.branching_registry.branch_selection.insert(
        "X_7_0".into(),
        BranchSelection {
            family: "custom-original".into(),
            rule: BranchSelectionRule::HighestPriority,
            variable_priority: 9.,
            default_factor: -2.,
        },
    );
    registry.configure_tree(&mut tree).unwrap();
    let metadata = &tree.branching_registry.branch_selection["X_7_0"];
    assert_eq!(metadata.family, "custom-original");
    assert_eq!(metadata.rule, BranchSelectionRule::HighestPriority);
    assert_eq!(metadata.variable_priority, 9.);
    assert_eq!(metadata.default_factor, -2.);
}

#[test]
fn scalar_aggregate_registration_retains_its_own_admission_control() {
    let (_, registry) = compile_pricing_variables(alternatives(), &[variable()]).unwrap();
    let aggregate = AggregateVariableBranching {
        id: 0,
        priority: 2.,
        networks: vec![],
    };
    let mut tree = ModelTreeOptions::default();
    registry.configure_tree(&mut tree).unwrap();
    registry
        .compile_branching(
            &mut tree.branching_registry,
            &[],
            std::slice::from_ref(&aggregate),
        )
        .unwrap();
    assert_eq!(tree.branching_registry.aggregate_admission["AGG_0"], 1e-8);
    assert!(!tree
        .branching_registry
        .aggregate_admission
        .contains_key("X_7_0"));

    let mut custom = ModelTreeOptions::default();
    custom
        .branching_registry
        .aggregate_admission
        .insert("AGG_0".into(), 0.02);
    registry
        .compile_branching(
            &mut custom.branching_registry,
            &[],
            std::slice::from_ref(&aggregate),
        )
        .unwrap();
    assert_eq!(custom.branching_registry.aggregate_admission["AGG_0"], 0.02);

    let mut invalid = ModelTreeOptions::default();
    invalid
        .branching_registry
        .aggregate_admission
        .insert("AGG_0".into(), f64::NAN);
    assert!(registry
        .compile_branching(&mut invalid.branching_registry, &[], &[aggregate])
        .is_err());
    assert!(invalid.branching_registry.mapped_variables.is_empty());
    assert!(invalid.branching_registry.aggregate_admission["AGG_0"].is_nan());
    assert!(invalid.branching_registry.aggregate_projection.is_empty());
}

#[test]
fn pricing_batch_accepts_admission_after_aggregate_and_rolls_back_on_failure() {
    let (_, pricing) = compile_pricing_variables(alternatives(), &[variable()]).unwrap();
    let aggregate = AggregateVariableBranching {
        id: 0,
        priority: 2.,
        networks: vec![],
    };
    let mut registry = BranchingRegistry::default();
    registry
        .register_batch_with_pricing(
            &pricing,
            [
                BranchingRegistration::AggregateVariable(aggregate.clone()),
                BranchingRegistration::AggregateAdmission {
                    name: "AGG_0".into(),
                    threshold: 0.2,
                },
            ],
        )
        .unwrap();
    assert_eq!(registry.aggregate_admission["AGG_0"], 0.2);
    assert_eq!(registry.mapped_variables.len(), 1);
    let before = registry.construction_order().to_vec();
    assert!(registry
        .register_batch_with_pricing(
            &pricing,
            [
                BranchingRegistration::Policy(NetworkBranchingPolicy::Phased),
                BranchingRegistration::AggregateVariable(aggregate),
            ]
        )
        .is_err());
    assert_eq!(registry.policy(), NetworkBranchingPolicy::MultiplicityFirst);
    assert_eq!(registry.construction_order(), before);
    assert_eq!(registry.mapped_variables.len(), 1);
}

#[test]
fn registered_aggregate_projects_eligible_originals_but_keeps_every_child_member() {
    let mut problem = alternatives();
    let base = problem.networks[0].clone();
    problem.networks.clear();
    for id in [7, 8, 9] {
        let row = problem.rows.len();
        problem.rows.push(Row {
            sense: RowSense::Equal,
            rhs: 0.25,
        });
        let mut network = base.clone();
        network.id = id;
        network.route_entries = vec![(row, 1.)];
        problem.networks.push(network);
    }
    let definitions: Vec<_> = [9, 7, 8]
        .into_iter()
        .map(|network| {
            let mut v = variable();
            v.network = network;
            v.integer = network != 8;
            v.cost = 0.;
            v
        })
        .collect();
    let (problem, registry) = compile_pricing_variables(problem, &definitions).unwrap();
    assert_eq!(
        registry
            .variables
            .iter()
            .map(|v| v.network)
            .collect::<Vec<_>>(),
        [7, 8, 9]
    );
    assert_eq!(registry.registration_order[&(9, 0)], 0);
    assert_eq!(registry.registration_order[&(7, 0)], 1);
    let output = solve(problem, options()).unwrap();
    let mut tree = ModelTreeOptions::default();
    registry
        .compile_branching(
            &mut tree.branching_registry,
            &[],
            &[AggregateVariableBranching {
                id: 0,
                priority: 2.,
                networks: vec![],
            }],
        )
        .unwrap();
    assert_eq!(
        tree.branching_registry.mapped_variables[0].networks.len(),
        3
    );
    assert_eq!(
        tree.branching_registry.mapped_variables[0].value(&output),
        Some(0.75)
    );
    assert_eq!(
        tree.branching_registry.aggregate_projection["AGG_0"].value(&output, true),
        Some(0.5)
    );
    assert!(
        crate::master::model::model_strong::mapped_proposals(&output, &tree)
            .unwrap()
            .is_empty()
    );
    tree.branching_registry
        .aggregate_admission
        .insert("AGG_0".into(), 0.3);
    tree.branching_registry.strong_branching = Some(Default::default());
    let proposals = crate::master::model::model_strong::mapped_proposals(&output, &tree).unwrap();
    assert_eq!(proposals.len(), 1);
    assert!(proposals[0].fresh);
    assert_eq!(proposals[0].value, 0.75);
}

fn options() -> Options {
    let mut options = Options::default();
    options.cg.stabilize = false;
    options.preprocessing.enabled = false;
    options
}

#[test]
fn alternative_aliases_keep_one_original_activity_and_finite_optimum() {
    let (problem, registry) = compile_pricing_variables(alternatives(), &[variable()]).unwrap();
    assert_eq!(registry.branch_variables()[0].name, "X_7_0");
    assert_eq!(
        registry.branch_variables()[0].networks[0].arcs,
        [(0, 1.), (2, 1.)]
    );
    let output = solve(problem, options()).unwrap();
    assert_eq!(output.master.status, cg::Status::Optimal);
    assert_eq!(output.master.lp, -1.);
    assert_eq!(
        registry.activity(7, 0, &output).unwrap(),
        Bounds {
            lower: 1.,
            upper: 1.
        }
    );
    let mut tree = ModelTreeOptions::default();
    registry.configure_tree(&mut tree).unwrap();
    assert_eq!(tree.branching_registry.mapped_variables.len(), 1);
    assert_eq!(tree.branching_registry.mapped_variables[0].priority, 1.);
    let selection = &tree.branching_registry.branch_selection["X_7_0"];
    assert_eq!(selection.variable_priority, 3.);
    assert_eq!(selection.default_factor, 3.);
    assert_eq!(selection.rule, BranchSelectionRule::MostFractional);
    let before = tree.branching_registry.mapped_variables.len();
    assert!(registry.configure_tree(&mut tree).is_err());
    assert_eq!(tree.branching_registry.mapped_variables.len(), before);
}

#[test]
fn setters_replace_same_variable_but_distinct_variables_and_base_rows_add() {
    let mut problem = alternatives();
    problem.rows.push(Row {
        sense: RowSense::Equal,
        rhs: 1.,
    });
    let shared_arc = problem.networks[0].graph.arc_mut(0).unwrap();
    shared_arc.id = 42;
    shared_arc.cost = 3.;
    problem.networks[0].arc_entries[0] = vec![(0, 1.)];
    let mut first = variable();
    first.arcs = vec![(42, 9.), (42, 0.5), (2, 1.), (2, 0.)];
    first.integer = false;
    first.entries = vec![(0, 2.)];
    let mut second = variable();
    second.id = 1;
    second.cost = -2.;
    second.arcs = vec![(42, 0.25)];
    second.integer = false;
    second.entries = vec![(0, 4.)];
    let (compiled, registry) = compile_pricing_variables(problem, &[second, first]).unwrap();
    assert_eq!(compiled.networks[0].graph.arcs[0].cost, 2.);
    assert_eq!(compiled.networks[0].graph.arcs[2].cost, 0.);
    assert_eq!(
        compiled.networks[0].arc_entries[0],
        [(0, 1.), (0, 1.), (0, 1.)]
    );
    assert_eq!(registry.variables()[0].arcs, [(42, 0.5)]);
    assert!(registry.branch_variables().is_empty());
    let output = solve(compiled, options()).unwrap();
    assert!((output.master.lp - 2. / 3.).abs() < 1e-8);
    let activity = registry.activity(7, 0, &output).unwrap();
    assert!(activity.lower <= 1. / 6. && activity.upper >= 1. / 6.);
}

#[test]
fn batched_activity_keeps_scalar_bounds_and_validation_for_unused_arcs() {
    let mut problem = alternatives();
    let mut other = problem.networks[0].clone();
    other.id = 9;
    problem.networks.push(other);
    let mut used = variable();
    used.integer = false;
    used.arcs = vec![(0, 1. / 3.)];
    let mut unused = used.clone();
    unused.id = 10;
    unused.arcs = vec![(2, 1.)];
    let mut second_network = unused.clone();
    second_network.network = 9;
    let (_, registry) =
        compile_pricing_variables(problem, &[second_network, unused, used]).unwrap();

    let column = |network, arcs, quantity| OriginalColumn {
        network,
        arcs,
        quantity,
        coupled_values: None,
    };
    for extra in [
        column(9, &[2, 3], -0.5),
        column(7, &[99], 1.),
        column(7, &[1], f64::NAN),
        column(7, &[], f64::INFINITY),
        column(7, &[99], -0.),
        column(11, &[99], 1.),
    ] {
        let columns = [column(7, &[0, 1], 0.1), extra];
        let bits = |bounds: Bounds| (bounds.lower.to_bits(), bounds.upper.to_bits());
        let mut reported = Vec::new();
        let actual = registry
            .for_each_activity(columns, |v, b| {
                reported.push((v.network, v.id, bits(b)));
            })
            .map(|()| reported);
        let expected = registry
            .variables()
            .iter()
            .map(|v| {
                let bounds = registry.activity_from_columns(v.network, v.id, columns)?;
                Ok((v.network, v.id, bits(bounds)))
            })
            .collect::<Result<Vec<_>>>();
        assert_eq!(
            actual.map_err(|e| e.to_string()),
            expected.map_err(|e| e.to_string())
        );
    }
}

#[test]
fn serial_half_associations_are_integer_and_signed_costs_keep_their_algebra() {
    let mut problem = alternatives();
    problem.networks[0].graph = Graph::<2>::new(3, 0).unwrap();
    problem.networks[0].graph.add_arc(0, 1, 0.).unwrap();
    problem.networks[0].graph.add_arc(1, 2, 0.).unwrap();
    problem.networks[0].arc_entries = vec![vec![]; 2];
    let mut alias = variable();
    alias.arcs = vec![(0, 0.5), (1, 0.5)];
    let (compiled, registry) =
        compile_pricing_variables(problem.clone(), &[alias.clone()]).unwrap();
    let output = solve(compiled, options()).unwrap();
    assert_eq!(output.master.lp, -1.);
    assert_eq!(
        registry.activity(7, 0, &output).unwrap(),
        Bounds {
            lower: 1.,
            upper: 1.
        }
    );
    alias.cost = 1.;
    alias.arcs = vec![(0, -0.5), (1, -0.5)];
    let (compiled, registry) = compile_pricing_variables(problem, &[alias]).unwrap();
    let output = solve(compiled, options()).unwrap();
    assert_eq!(output.master.lp, -1.);
    assert_eq!(
        registry.activity(7, 0, &output).unwrap(),
        Bounds {
            lower: -1.,
            upper: -1.
        }
    );
}

#[test]
fn invalid_identity_association_and_integer_path_claims_fail_compilation() {
    let original = alternatives();
    let mut v = variable();
    assert!(compile_pricing_variables(original.clone(), &[v.clone(), v.clone()]).is_err());
    v.network = 42;
    assert!(compile_pricing_variables(original.clone(), &[v.clone()]).is_err());
    v = variable();
    v.arcs = vec![(100, 1.)];
    assert!(compile_pricing_variables(original.clone(), &[v.clone()]).is_err());
    v.arcs = vec![(0, 0.5), (2, 0.5)];
    assert!(compile_pricing_variables(original.clone(), &[v.clone()]).is_err());
    v.integer = false;
    assert!(compile_pricing_variables(original.clone(), &[v.clone()]).is_ok());
    v.entries = vec![(0, 1.)];
    assert!(compile_pricing_variables(original.clone(), &[v.clone()]).is_err());
    v.entries.clear();
    v.cost = f64::MAX;
    v.arcs = vec![(0, 2.)];
    assert!(compile_pricing_variables(original.clone(), &[v]).is_err());
    assert_eq!(original.networks[0].graph.arcs[0].cost, 0.);
}

#[test]
fn formatted_registry_survives_resume_fixed_copies_and_tree_reporting() {
    let model = format::Model::from_json(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/multi_network_original_variables.json"
    )))
    .unwrap();
    let (problem, registry) = model.compile::<2>().unwrap();
    let root = solve(problem, options()).unwrap();
    let resumed = root.snapshot.solve(options()).unwrap();
    assert_eq!(
        resumed.master.lp, -1.,
        "resuming must not expand costs twice"
    );
    let selected = root.values.iter().position(|q| *q > 0.5).unwrap();
    let fixed = root
        .snapshot
        .fix_route(selected, 1.)
        .unwrap()
        .solve(options())
        .unwrap();
    let report = format::SolveResult::root(&fixed, 0.)
        .with_original_variables(&registry)
        .unwrap();
    assert_eq!(report.original_variables.len(), 1);
    assert_eq!(report.original_variables[0].lower, 1.);
    assert_eq!(report.original_variables[0].upper, 1.);
    let mut tree = ModelTreeOptions {
        node: options(),
        ..Default::default()
    };
    registry.configure_tree(&mut tree).unwrap();
    let tree = root.snapshot.solve_tree(tree).unwrap();
    let report = format::SolveResult::tree(&tree, 0.)
        .with_original_variables(&registry)
        .unwrap();
    assert_eq!(report.incumbent, Some(-1.));
    assert_eq!(report.original_variables[0].lower, 1.);
    assert_eq!(report.original_variables[0].upper, 1.);
}

#[test]
fn branching_expressions_and_aggregates_compile_to_mapped_variables() {
    let mut problem = alternatives();
    let mut copy = problem.networks[0].clone();
    copy.id = 8;
    problem.networks.push(copy);
    let first = variable();
    let mut other = variable();
    other.id = 1;
    other.arcs = vec![(0, 1.)];
    let mut second = variable();
    second.network = 8;
    second.arcs = vec![(1, 1.)];
    let (_, registry) = compile_pricing_variables(problem, &[first, other, second]).unwrap();
    let expression = registry
        .expression(&BranchingExpression {
            name: "flow".into(),
            priority: 4.,
            terms: vec![
                BranchingTerm {
                    network: Some(7),
                    id: 0,
                    coefficient: 2.,
                },
                BranchingTerm {
                    network: Some(7),
                    id: 1,
                    coefficient: -1.,
                },
                BranchingTerm {
                    network: None,
                    id: 5,
                    coefficient: 3.,
                },
            ],
        })
        .unwrap();
    assert_eq!(expression.priority, 4.);
    assert_eq!(expression.networks.len(), 1);
    assert_eq!(expression.networks[0].arcs, [(0, 1.), (2, 2.)]);
    assert_eq!(expression.masters, [(5, 3.)]);
    let aggregate = registry
        .aggregate(&AggregateVariableBranching {
            id: 0,
            priority: 2.,
            networks: vec![],
        })
        .unwrap();
    assert_eq!(aggregate.name, "AGG_0");
    let networks: Vec<_> = aggregate
        .networks
        .iter()
        .map(|n| (n.network, n.arcs.clone()))
        .collect();
    assert_eq!(networks, [(7, vec![(0, 1.), (2, 1.)]), (8, vec![(1, 1.)])]);
    assert!(registry
        .aggregate(&AggregateVariableBranching {
            id: 1,
            priority: 2.,
            networks: vec![8],
        })
        .is_err());
    assert!(registry
        .expression(&BranchingExpression {
            name: "unknown".into(),
            priority: 1.,
            terms: vec![BranchingTerm {
                network: Some(8),
                id: 9,
                coefficient: 1.,
            }],
        })
        .is_err());
    let mut tree = ModelTreeOptions::default();
    registry.configure_tree(&mut tree).unwrap();
    let duplicate = BranchingExpression {
        name: "X_7_0".into(),
        priority: 1.,
        terms: vec![BranchingTerm {
            network: Some(7),
            id: 0,
            coefficient: 1.,
        }],
    };
    assert!(registry
        .compile_branching(&mut tree.branching_registry, &[duplicate], &[])
        .is_err());
    registry
        .compile_branching(
            &mut tree.branching_registry,
            &[],
            &[AggregateVariableBranching {
                id: 0,
                priority: 2.,
                networks: vec![7, 8],
            }],
        )
        .unwrap();
    assert!(tree
        .branching_registry
        .mapped_variables
        .iter()
        .any(|v| v.name == "AGG_0"));
}
