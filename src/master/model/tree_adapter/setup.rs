//! Validate tree inputs and prepare branch families before opening the frontier.
use super::*;

pub(super) fn prepare<const D: usize>(
    start: &Start<D>,
    options: &mut ModelTreeOptions,
) -> Result<Vec<i32>> {
    validate_options(&options.node)?;
    options.node.integer_primal_termination = true;
    options.branching_registry.branch_priorities.validate()?;
    if options
        .master_heuristic
        .as_ref()
        .is_some_and(|h| h.name.trim().is_empty())
    {
        return Err(invalid("master heuristic name must be nonempty"));
    }
    if options
        .primal_heuristics
        .iter()
        .any(|h| h.name.trim().is_empty())
    {
        return Err(invalid("primal heuristic name must be nonempty"));
    }

    // Project both entry points once. A resumed node carries arc exclusions,
    // the current shared rows and any inherited incidence configuration.
    let (networks, row_count, variables, inherited) = match start {
        Start::Fresh(problem, variables) => (
            problem
                .networks
                .iter()
                .map(|n| (n.id, &n.graph, &[][..]))
                .collect::<Vec<_>>(),
            problem.rows.len(),
            variables.as_slice(),
            None,
        ),
        Start::Snapshot(node) => (
            node.state
                .oracles
                .iter()
                .map(|o| {
                    (
                        o.network.id,
                        o.network.graph.as_ref(),
                        o.solver.forbidden_arcs.as_slice(),
                    )
                })
                .collect(),
            node.state.shared_rows.len(),
            node.state.master_variables.as_slice(),
            node.state
                .cuts
                .as_ref()
                .and_then(|cuts| cuts.incidence_config()),
        ),
    };
    let graphs = || networks.iter().map(|&(id, graph, _)| (id, graph));
    path_counts::validate(&options.branching_registry.paths_per_network, graphs())?;
    if let Some(diving) = &options.diving {
        diving.validate()?;
    }
    if let Some(local_search) = &options.local_search {
        local_search.validate()?;
    }
    if !options.absolute_gap.is_finite()
        || options.absolute_gap < 0.
        || !options.relative_gap.is_finite()
        || options.relative_gap < 0.
        || options.threads == 0
    {
        return Err(invalid(
            "tree gaps must be finite and nonnegative and threads positive",
        ));
    }
    if let Some(mip) = &options.restricted_master_mip {
        if !cfg!(feature = "highs") {
            return Err(invalid("restricted master MIP requires the highs feature"));
        }
        if !mip.time_limit.is_finite() || mip.time_limit < 0. {
            return Err(invalid("restricted master MIP time limit"));
        }
    }
    if options.integer_objective {
        integer_objective::validate(start, options)?;
    }
    options.node.gap_mip = options.enumerated_mip.clone();
    if options.enumerated_mip.is_some() {
        if !cfg!(feature = "highs") {
            return Err(invalid("enumerated MIP requires the highs feature"));
        }
        if !options.node.gap_enumeration && options.node.enumeration.is_none() {
            options.node.enumeration = Some(EnumerationOptions::default());
        }
    }

    variable_boxes::prepare(&options.node.variable_boxes, networks.iter().copied())?;
    grouped_boxes::prepare(
        &options.node.grouped_variable_boxes,
        row_count,
        networks.iter().copied(),
    )?;
    if let Some(packing) = &mut options.branching_registry.packing {
        packing.prepare(graphs(), &options.branching_registry.mapped_variables)?;
        options
            .branching_registry
            .register(BranchingRegistration::Policy(
                NetworkBranchingPolicy::Phased,
            ))?;
    }
    for clusters in &mut options.branching_registry.clusters {
        clusters.prepare(graphs())?;
    }
    family_registration::validate_selection(options)?;
    if let Some(ryan_foster) = &mut options.branching_registry.ryan_foster {
        ryan_foster.prepare(
            graphs(),
            options.branching_registry.packing.as_ref(),
            options
                .node
                .separation
                .rank_one_incidence
                .as_ref()
                .or(inherited),
        )?;
    }
    model_mapping::validate::<D>(
        &options.branching_registry.mapped_variables,
        graphs(),
        variables,
    )?;
    if options
        .fixed_solution_separators
        .iter()
        .any(|s| s.name.trim().is_empty())
    {
        return Err(invalid("fixed-solution separator name must be nonempty"));
    }

    family_registration::validate_components(options, |id| {
        graphs().find_map(|(key, graph)| (key == id).then_some(graph))
    })?;
    options.compile_branching_registry()?;
    if let Start::Fresh(problem, variables) = start {
        problem.validate()?;
        if options.node_limit == 0 || options.time_limit.is_zero() {
            // Zero-budget runs still reject malformed synchronization input.
            synchronization::prepare(
                &mut problem.clone(),
                &mut variables.clone(),
                options.node.synchronized_services.clone(),
            )?;
        }
    }
    Ok(graphs().map(|(id, _)| id).collect())
}
