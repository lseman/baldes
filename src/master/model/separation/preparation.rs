//! Validate network partitions and initialize or refresh node separators.
use super::*;

/// The network's (packing row, vertex) pairs in row order.
pub(super) fn partition_rows<const D: usize>(
    rows: &[Row],
    network: &OracleNetwork<D>,
) -> Option<Vec<(usize, usize)>> {
    let g = &network.graph;
    let mut row_of = vec![None; g.vertices.len()];
    for (arc, entries) in g.arcs.iter().zip(network.arc_entries.iter()) {
        if arc.head == g.sink {
            continue;
        }
        let &[(row, value)] = entries.as_slice() else {
            return None;
        };
        if value != 1. || row_of[arc.head].is_some_and(|r| r != row) {
            return None;
        }
        row_of[arc.head] = Some(row);
    }
    let mut customers: Vec<(usize, usize)> = vec![];
    for (v, &row) in row_of[..g.vertices.len()].iter().enumerate() {
        if v == g.source || v == g.sink {
            continue;
        }
        let row = row?;
        let r = rows.get(row)?;
        if r.sense != RowSense::Equal || r.rhs != 1. {
            return None;
        }
        customers.push((row, v));
    }
    customers.sort_unstable();
    if customers.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }
    // The vertex adapter assumes these rows are exactly the sum of arrivals
    // at their mapped vertices. Extra sink-arc or route-wide contributions to
    // those rows would make the generated inequalities refer to other rows.
    let covers = |row| {
        customers
            .binary_search_by_key(&row, |&(row, _)| row)
            .is_ok()
    };
    if network
        .route_entries
        .iter()
        .any(|&(row, value)| value != 0. && covers(row))
        || g.arcs
            .iter()
            .zip(network.arc_entries.iter())
            .any(|(arc, entries)| {
                arc.head == g.sink
                    && entries
                        .iter()
                        .any(|&(row, value)| value != 0. && covers(row))
            })
    {
        return None;
    }
    Some(customers)
}

/// Whether the selected shared rows have contributions outside the vertex
/// arrivals recognized by `partition_rows`.
fn partition_rows_have_other_contributions<const D: usize>(
    state: &State<D>,
    covered: &[usize],
) -> bool {
    let contains = |row: usize| covered.binary_search(&row).is_ok();
    state.master_variables.iter().any(|variable| {
        (variable.bounds.lower != 0. || variable.bounds.upper != 0.)
            && variable
                .entries
                .iter()
                .any(|&(row, value)| value != 0. && contains(row))
    }) || state.oracles.iter().any(|oracle| {
        oracle.route_entries.iter().any(|&(row, value)| {
            value != 0. && row.checked_sub(state.shared_offset).is_some_and(contains)
        }) || oracle
            .activity_rows
            .iter()
            .any(|entry| entry.coefficient != 0. && contains(entry.row))
            || oracle.nonlinear_rows.iter().any(|&(_, row)| contains(row))
            || oracle.knapsack_rows.iter().any(|&(_, row)| contains(row))
            || oracle.presence_rows.iter().any(|&(_, row)| contains(row))
            || oracle
                .ryan_foster_rows
                .iter()
                .any(|(row, _)| contains(*row))
            || oracle
                .arc_set_branch_rows
                .iter()
                .any(|(row, _)| contains(*row))
            || oracle.resource_groups.iter().any(|(row, _)| contains(*row))
    })
}

fn prepare_incidence_rank_one<const D: usize>(
    state: &State<D>,
    config: &RankOneIncidenceConfig,
) -> Result<(IncidenceRankOneState, Option<crate::cuts::MemoryType>)> {
    use crate::cuts::separation::prepare_incidence;
    if config.rows.is_empty()
        || config.rows.len() >= 1024
        || config.graphs.len() != state.oracles.len()
    {
        return Err(invalid("explicit rank-one incidence rows or graphs"));
    }
    let mut sorted = config.rows.clone();
    sorted.sort_unstable();
    if sorted.windows(2).any(|pair| pair[0] == pair[1])
        || sorted.iter().any(|&row| {
            state
                .shared_rows
                .get(row)
                .is_none_or(|entry| entry.sense != RowSense::Equal || entry.rhs != 1.)
        })
        || partition_rows_have_other_contributions(state, &sorted)
    {
        return Err(invalid(
            "explicit rank-one incidence requires exclusive unit equality rows",
        ));
    }
    let mapping: std::collections::BTreeMap<_, _> = config
        .rows
        .iter()
        .enumerate()
        .map(|(set, &row)| (row, set as i32))
        .collect();
    for oracle in &state.oracles {
        let physical = &oracle.network.graph;
        let graph = config
            .graphs
            .iter()
            .find(|graph| graph.id == oracle.network.id)
            .ok_or_else(|| invalid("explicit rank-one incidence graph ID"))?;
        if graph.source != physical.source as i32
            || graph.sink != physical.sink as i32
            || graph.vertices.len() != physical.vertices.len()
            || graph
                .vertices
                .iter()
                .any(|v| v.id < 0 || v.id as usize >= physical.vertices.len())
            || graph.vertices.iter().any(|v| {
                (v.id == graph.source || v.id == graph.sink)
                    && (!v.packing_sets.is_empty() || !v.covering_sets.is_empty())
            })
            || graph.arcs.len() != physical.arcs.len()
            || graph.packing_set_count != config.rows.len() as i32
            || graph.covering_set_count != config.rows.len() as i32
            || oracle
                .network
                .route_entries
                .iter()
                .any(|&(row, value)| value != 0. && mapping.contains_key(&row))
        {
            return Err(invalid(
                "explicit rank-one graph dimensions or route entries",
            ));
        }
        let incidence =
            prepare_incidence(graph).ok_or_else(|| invalid("explicit rank-one graph incidence"))?;
        for (arc, entries) in physical.arcs.iter().zip(oracle.network.arc_entries.iter()) {
            let index = usize::try_from(arc.id).map_err(|_| invalid("explicit rank-one arc ID"))?;
            if incidence.arc_tail.get(index) != Some(&(arc.tail as i32))
                || incidence.arc_head.get(index) != Some(&(arc.head as i32))
            {
                return Err(invalid("explicit rank-one physical arc"));
            }
            let mut contributions = std::collections::BTreeMap::<i32, f64>::new();
            for &(row, value) in entries {
                if let Some(&set) = mapping.get(&row) {
                    *contributions.entry(set).or_default() += value;
                }
            }
            contributions.retain(|_, value| *value != 0.);
            if contributions.values().any(|&value| value != 1.) {
                return Err(invalid("explicit rank-one master row arc coefficients"));
            }
            let expected: Vec<_> = contributions.keys().copied().collect();
            if incidence.arc_packing_sets[index] != expected
                || incidence.arc_covering_sets[index] != expected
            {
                return Err(invalid(
                    "explicit rank-one incidence differs from master rows",
                ));
            }
        }
    }
    let mut params = config.parameters.clone();
    if !(0..=3).contains(&params.memory_type) {
        return Err(invalid("explicit rank-one incidence memory mode"));
    }
    if cfg!(feature = "rank-one-node-memory") && params.memory_type <= 1 {
        params.memory_type = 2;
    }
    let resolved = match params.memory_type {
        0 => None,
        1 => Some(crate::cuts::MemoryType::Arc),
        2 => Some(crate::cuts::MemoryType::Vertex),
        3 => Some(crate::cuts::MemoryType::AllVertices),
        _ => unreachable!(),
    };
    let memory_type = match params.memory_type {
        1 => 1,
        3 => 2,
        _ => 0,
    };
    let max_rank = params.max_num_rows;
    let automatic_memory = params.memory_type == 0;
    let graph_ids = config.graphs.iter().map(|graph| graph.id).collect();
    let refs: Vec<_> = config.graphs.iter().collect();
    let separator = crate::cuts::IncidenceCutSeparator::new(params, &refs)?;
    Ok((
        IncidenceRankOneState {
            config: std::sync::Arc::new(config.clone()),
            separator,
            active: vec![],
            graph_ids,
            memory_type,
            automatic_memory,
            max_rank,
        },
        resolved,
    ))
}

/// Install or refresh the separation state of a node before its solve.
/// A fresh node builds the separators; a resumed node keeps its inherited
/// separators and cuts and restarts the round counters for its depth.
pub(in crate::master::model) fn prepare<const D: usize>(
    state: &mut State<D>,
    options: &Options,
) -> Result<()> {
    let separation = &options.separation;
    let incidence_enabled = separation.rank_one_incidence.is_some()
        || (separation.rank_one.enabled
            && state
                .cuts
                .as_ref()
                .is_some_and(|cuts| cuts.incidence_rank_one.is_some()));
    if incidence_enabled
        && (separation.capacity.is_some()
            || separation.kpath.is_some()
            || separation.general_kpath.is_some()
            || separation.knapsack.is_some()
            || separation.route_recourse.is_some()
            || separation.relaxation_improvement_priority > 0.)
    {
        return Err(invalid(
            "explicit rank-one incidence cannot be combined with other automatic separators",
        ));
    }
    for oracle in &state.oracles {
        let graph = &oracle.network.graph;
        if graph.max_route_arcs().is_some() && !graph.bounded_walks_are_vertex_simple() {
            if separation.relaxation_improvement_priority > 0. {
                return Err(invalid(
                    "dynamic NG strengthening is unsupported for bounded-walk solves",
                ));
            }
            if separation.rank_one.enabled
                || incidence_enabled
                || separation.capacity.is_some()
                || separation.kpath.is_some()
                || separation.general_kpath.is_some()
                || separation.knapsack.is_some()
            {
                return Err(invalid(
                    "bounded-walk separators require hard elementarity groups on every interior vertex",
                ));
            }
        }
    }
    let capacity_priority = if state.node_depth == 0 {
        CAPACITY_PRIORITY
    } else {
        1.
    };
    if let Some(cuts) = state.cuts.as_mut() {
        if let Some(config) = &separation.rank_one_incidence {
            if cuts
                .incidence_rank_one
                .as_ref()
                .is_none_or(|incidence| !incidence.config.same_as(config))
            {
                return Err(invalid(
                    "cannot change explicit rank-one incidence on a retained snapshot",
                ));
            }
        }
        cuts.options = separation.rank_one.clone();
        cuts.options.enabled |=
            cuts.incidence_rank_one.is_some() && separation.rank_one_incidence.is_some();
        cuts.stopped_by_tailing_off = false;
        cuts.capacity_priority = capacity_priority;
        cuts.relaxation_priority = separation.relaxation_improvement_priority;
        cuts.upper_bound = separation.upper_bound.unwrap_or(f64::INFINITY);
        cuts.rounds = 0;
        cuts.tailing = 0;
        cuts.separation_lp = f64::NAN;
        cuts.lp_before_cuts = f64::NAN;
        cuts.removed_columns.clear();
    } else {
        let relaxed_selection = state
            .oracles
            .iter()
            .any(|oracle| oracle.network.graph.selection_relaxed());
        // Relaxed selections in a multi-network master are handled directly
        // by the common controller, without constructing a cut separator.
        if !separation.is_active() && (!relaxed_selection || state.oracles.len() != 1) {
            return Ok(());
        }
        if state.oracles.len() != 1
            && (separation.route_recourse.is_some()
                || state.oracles.iter().any(|o| o.network.id < 0))
        {
            return Err(invalid(
                "several pricing networks do not support route recourse or negative graph IDs",
            ));
        }
        let explicit = if let Some(config) = &separation.rank_one_incidence {
            Some(prepare_incidence_rank_one(state, config)?)
        } else {
            None
        };
        let mut network_customers = vec![];
        if separation.is_active() && explicit.is_none() {
            let mut shared_rows = None;
            for oracle in &state.oracles {
                let pairs =
                    partition_rows(&state.shared_rows, &oracle.network).ok_or_else(|| {
                        invalid(
                            "cut separation requires unit rows partitioning the network vertices",
                        )
                    })?;
                let rows: Vec<usize> = pairs.iter().map(|&(row, _)| row).collect();
                if shared_rows.get_or_insert_with(|| rows.clone()) != &rows {
                    return Err(invalid(
                        "networks sharing rank-one cuts must cover the same packing rows",
                    ));
                }
                network_customers.push(pairs.into_iter().map(|(_, v)| v).collect());
            }
            if (separation.rank_one.enabled
                || separation.capacity.is_some()
                || separation.kpath.is_some())
                && partition_rows_have_other_contributions(
                    state,
                    shared_rows.as_deref().unwrap_or(&[]),
                )
            {
                return Err(invalid(
                    "cut separation requires covered rows without non-vertex contributions",
                ));
            }
        } else {
            network_customers = state.oracles.iter().map(|_| vec![]).collect();
        }
        let customers = network_customers[0].clone();
        let lead_maps: Vec<Vec<Option<usize>>> = state
            .oracles
            .iter()
            .zip(&network_customers)
            .map(|(oracle, own)| {
                let g = &oracle.network.graph;
                let mut map = vec![None; g.vertices.len()];
                map[g.source] = Some(state.oracles[0].network.graph.source);
                map[g.sink] = Some(state.oracles[0].network.graph.sink);
                for (row, &v) in own.iter().enumerate() {
                    map[v] = customers.get(row).copied();
                }
                map
            })
            .collect();
        if let Some((incidence, _)) = &explicit {
            for oracle in &mut state.oracles {
                oracle
                    .solver
                    .set_option("BALDESrankOneCutsMaxNumRows", incidence.max_rank as f64)?;
            }
        }
        let pricing_graphs: Vec<_> = state
            .oracles
            .iter()
            .map(|oracle| oracle.solver.graph.clone())
            .collect();
        let oracle = &mut state.oracles[0];
        let graph = &oracle.network.graph;
        let routing_layout = |demands: usize| {
            graph.source == 0 && graph.sink == demands && graph.vertices.len() == demands + 1
        };
        let mut separator_options = separation.clone();
        let capacity_separator = match separator_options.capacity.take() {
            Some(config) => {
                if !routing_layout(config.demands.len()) {
                    return Err(invalid(
                        "capacity cuts require depot 0, customers 1..n, sink n+1",
                    ));
                }
                let mut separator = CapacitySeparator::new(config.demands, config.capacity)?;
                separator.parameters = config.parameters;
                if let Some(windows) = config.time_windows {
                    separator.set_time_windows(windows)?;
                }
                Some(separator)
            }
            None => None,
        };
        if separator_options.kpath.is_some() && separator_options.general_kpath.is_some() {
            return Err(invalid("select standalone or native k-path configuration"));
        }
        let kpath_separator = if let Some(config) = separator_options.general_kpath.take() {
            for graph in &pricing_graphs {
                let graph_id = graph.graph_id.max(0);
                let input = config
                    .graphs
                    .iter()
                    .find(|g| g.graph.id == graph_id)
                    .ok_or_else(|| invalid("native k-path configuration has no pricing graph"))?;
                if input.graph.source != graph.source as i32
                    || input.graph.sink != graph.sink as i32
                    || input
                        .graph
                        .vertices
                        .iter()
                        .any(|v| v.id < 0 || v.id as usize >= graph.vertices.len())
                {
                    return Err(invalid("native k-path pricing vertices/terminals differ"));
                }
                for arc in &graph.arcs {
                    if !input.graph.arcs.iter().any(|a| {
                        a.id == arc.id && a.tail == arc.tail as i32 && a.head == arc.head as i32
                    }) {
                        return Err(invalid("native k-path pricing arc incidence differs"));
                    }
                }
            }
            let mut separator = GeneralKPathSeparator::new(config.use_packing_sets);
            separator.parameters = config.parameters;
            separator.prepare(
                &config.graphs,
                &config.demands,
                config.capacity,
                config.two_path_resource,
            )?;
            Some(KPathSeparation::General {
                separator,
                graphs: config.graphs,
            })
        } else if let Some(config) = separator_options.kpath.take() {
            if !routing_layout(config.demands.len()) {
                return Err(invalid(
                    "k-path cuts require depot 0, customers 1..n, sink n+1",
                ));
            }
            let mut separator = KPathSeparator::new(config.demands, config.capacity)?;
            separator.parameters = config.parameters;
            if let Some(windows) = config.time_windows {
                separator.set_time_windows(windows)?;
            }
            Some(KPathSeparation::Standalone(separator))
        } else {
            None
        };
        let knapsack_separator = if let Some(mut config) = separator_options.knapsack.take() {
            let graph_id = graph.graph_id.max(0);
            let resources = graph.resources.len();
            let solver = &mut oracle.solver;
            if config.parameters.fenchel.is_some() {
                solver.knapsack_exact_coefficients = true;
            }
            solver.knapsack_resource_indices = config.resource_indices.clone();
            let indices = solver.knapsack_indices();
            if indices.values().any(|&r| r >= resources) {
                return Err(invalid(
                    "knapsack resource mapping exceeds solver coordinates",
                ));
            }
            for row in &config.rows {
                if let Some(&(resource, scale)) = row.graph_resources.get(&graph_id) {
                    if !indices.contains_key(&resource) || !scale.is_finite() || scale <= 0. {
                        return Err(invalid("knapsack original row resource/scaling"));
                    }
                }
            }
            for (name, value) in &options.pricing_options {
                let name = crate::core::options::Options::canonical_name(name).unwrap_or(name);
                match name {
                    "BALDESresConsKnapsackCutsMode" => {
                        config.parameters.use_rounding = *value > 0.;
                        config.parameters.max_one_k = value.abs() as i32;
                    }
                    "BALDESresConsKnapsackCutsMaxNumPerRound" => {
                        config.parameters.max_cuts_per_round = *value as usize
                    }
                    _ => {}
                }
            }
            crate::cuts::knapsack::KnapsackSeparator::with_parameters(config.parameters.clone())?;
            Some(ResourceKnapsackSeparator {
                rows: config.rows,
                parameters: config.parameters,
                ..Default::default()
            })
        } else {
            None
        };
        let (incidence_rank_one, resolved_memory_type) = match explicit {
            Some((state, memory)) => (Some(state), memory),
            None => (None, None),
        };
        let mut rank_one_options = separation.rank_one.clone();
        rank_one_options.enabled |= incidence_rank_one.is_some();
        state.cuts = Some(CutState {
            options: rank_one_options,
            incidence_rank_one,
            resolved_memory_type,
            stopped_by_tailing_off: false,
            lead_maps,
            network_customers,
            rows: vec![],
            memories: vec![],
            lp_before_cuts: f64::NAN,
            separation_lp: f64::NAN,
            rounds: 0,
            tailing: 0,
            capacity_separator,
            capacity_priority,
            capacity_rows: vec![],
            kpath_separator,
            kpath_indices: HashSet::new(),
            knapsack_separator,
            level: f64::INFINITY,
            relaxation_priority: separation.relaxation_improvement_priority,
            upper_bound: separation.upper_bound.unwrap_or(f64::INFINITY),
            recourse: separation.route_recourse.clone(),
            theta: vec![],
            theta_cuts: vec![],
            removed_columns: vec![],
        });
        if separation.route_recourse.is_some() {
            let vertices = state.oracles[0].network.graph.vertices.len();
            let mut theta = vec![None; vertices];
            for (index, variable) in state.master_variables.iter().enumerate() {
                if let Some(v) = variable
                    .id
                    .checked_sub(THETA_VARIABLE_BASE)
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&v| v < vertices)
                {
                    theta[v] = Some(index);
                }
            }
            let g = &state.oracles[0].network.graph;
            if (0..vertices).any(|v| v != g.source && v != g.sink && theta[v].is_none()) {
                return Err(invalid(
                    "route recourse requires a fresh solve with Theta variables",
                ));
            }
            state.cuts.as_mut().unwrap().theta = theta;
        }
    }
    // Resource IDs are original-model IDs; every graph must configure its
    // solver coordinates before graph-specific knapsack separation/pricing.
    if let Some(config) = &options.separation.knapsack {
        for oracle in &mut state.oracles {
            let solver = &mut oracle.solver;
            solver.knapsack_resource_indices = config.resource_indices.clone();
            if config.parameters.fenchel.is_some() {
                solver.knapsack_exact_coefficients = true;
            }
            let indices = solver.knapsack_indices();
            if indices
                .values()
                .any(|&resource| resource >= solver.graph.resources.len())
            {
                return Err(invalid(
                    "knapsack resource mapping exceeds solver coordinates",
                ));
            }
            let graph_id = solver.graph.graph_id.max(0);
            for row in &config.rows {
                if let Some(&(resource, scale)) = row.graph_resources.get(&graph_id) {
                    if !indices.contains_key(&resource) || !scale.is_finite() || scale <= 0. {
                        return Err(invalid("knapsack original row resource/scaling"));
                    }
                }
            }
        }
    }
    let cuts = state.cuts.as_mut().unwrap();
    if let Some(separator) = cuts.capacity_separator.as_mut() {
        for (name, value) in &options.pricing_options {
            // Accept the legacy RCSP aliases of these registered options.
            let name = crate::core::options::Options::canonical_name(name).unwrap_or(name);
            match name {
                "BALDESuseCapacityCuts" => separator.parameters.enabled = *value != 0.,
                "BALDEScapCutsMaxNumPerRound" => {
                    separator.parameters.max_cuts_per_round = *value as usize
                }
                _ => {}
            }
        }
    }
    // Evaluation starts at the highest separator priority.
    cuts.level = cuts
        .separators()
        .first()
        .map_or(0., |&(priority, _)| priority);
    Ok(())
}
