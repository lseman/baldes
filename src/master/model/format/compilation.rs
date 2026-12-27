//! Build a physical pricing graph from one decoded network.
use super::*;

pub(super) fn network<const D: usize>(input: PricingNetwork) -> Result<Network<D>> {
    let mut graph = Graph::<D>::new(input.vertices, input.resources.len())?;
    graph.edit().source = input.source;
    if let Some(sink) = input.sink {
        graph.edit().sink = sink;
    }
    install_resources(&mut graph, input.vertices, input.resources)?;
    if let Some(ng) = input.ng {
        if ng.len() != input.vertices {
            return Err(invalid("NG lists must have one entry per vertex"));
        }
        for (v, elements) in ng.iter().enumerate() {
            graph.set_ng(v, elements)?;
        }
    }
    let arc_entries = append_arcs(&mut graph, input.arcs)?;
    graph.edit().elementary = input.elementary;
    graph.set_route_domain(input.route_domain)?;
    graph.set_coupled_resources(&input.coupled_resources)?;
    for (index, &(resource, base)) in input.paired_waiting_base_resources.iter().enumerate() {
        if input.paired_waiting_base_resources[..index]
            .iter()
            .any(|&(previous, _)| previous == resource)
        {
            return Err(invalid("duplicate paired waiting resource mapping"));
        }
        graph.set_paired_waiting_windows_from_resource(resource, base)?;
    }
    for (index, (resource, inputs)) in input.paired_machine_inputs.iter().enumerate() {
        if input.paired_machine_inputs[..index]
            .iter()
            .any(|(previous, _)| previous == resource)
        {
            return Err(invalid("duplicate paired machine input mapping"));
        }
        graph.set_paired_machine_inputs(*resource, Some(inputs))?;
    }
    for (index, (resource, root)) in input.paired_machine_roots.iter().enumerate() {
        if input.paired_machine_roots[..index]
            .iter()
            .any(|(previous, _)| previous == resource)
        {
            return Err(invalid("duplicate paired machine root mapping"));
        }
        graph.set_paired_machine_root(*resource, Some(root))?;
    }
    for (index, &(resource, bounds)) in input.paired_machine_terminal_bounds.iter().enumerate() {
        if input.paired_machine_terminal_bounds[..index]
            .iter()
            .any(|(previous, _)| *previous == resource)
        {
            return Err(invalid("duplicate paired machine terminal bounds"));
        }
        let bounds = crate::graph::Window::new(bounds[0], bounds[1])?;
        match graph.install_paired_machine_backward_root(
            resource,
            bounds,
            crate::graph::coupled::descriptor::FrontierBudget::default(),
        ) {
            crate::graph::coupled::descriptor::FrontierOutcome::Complete(()) => {}
            crate::graph::coupled::descriptor::FrontierOutcome::Empty => {
                return Err(invalid("paired machine backward root is empty"));
            }
            crate::graph::coupled::descriptor::FrontierOutcome::Unknown(reason) => {
                return Err(invalid(format!(
                    "paired machine backward root unavailable: {reason:?}"
                )));
            }
        }
    }
    for (index, program) in input.paired_front_programs.iter().enumerate() {
        if input.paired_front_programs[..index]
            .iter()
            .any(|p| p.resource == program.resource)
            || input
                .paired_machine_inputs
                .iter()
                .any(|(r, _)| *r == program.resource)
            || input
                .paired_machine_roots
                .iter()
                .any(|(r, _)| *r == program.resource)
            || input
                .paired_machine_terminal_bounds
                .iter()
                .any(|(r, _)| *r == program.resource)
        {
            return Err(invalid("duplicate paired front-program inputs"));
        }
        install_front_program(&mut graph, program)?;
    }
    for (index, (resource, rates)) in input.paired_machine_waiting_rates.iter().enumerate() {
        if input.paired_machine_waiting_rates[..index]
            .iter()
            .any(|(previous, _)| previous == resource)
            || input
                .paired_front_programs
                .iter()
                .any(|program| program.resource == *resource)
        {
            return Err(invalid("duplicate paired machine waiting rates"));
        }
        graph.set_paired_machine_waiting_rates(*resource, rates)?;
    }
    if input.front_program_domain {
        graph.set_front_program_domain(true)?;
    }
    graph.set_coupled_objective_coefficients(&input.coupled_objective_coefficients)?;
    if !input.paired_owner_registration_bounds.is_empty() {
        graph.set_paired_owner_registration_bounds(
            &input
                .paired_owner_registration_bounds
                .iter()
                .map(|&(resource, [lower, upper])| {
                    (
                        resource,
                        [
                            lower.unwrap_or(f64::NEG_INFINITY),
                            upper.unwrap_or(f64::INFINITY),
                        ],
                    )
                })
                .collect::<Vec<_>>(),
        )?;
    }
    graph.validate()?;
    Ok(Network {
        id: input.id,
        graph,
        // Multiplicity is an aggregate count domain, not a resource
        // window. The shared validator permits an infinite upper cap.
        multiplicity: Window {
            lower: input.multiplicity[0],
            upper: input.multiplicity[1],
        },
        arc_entries,
        route_entries: input.route_entries,
        activity_entries: input.activity_entries,
    })
}

fn install_front_program<const D: usize>(
    graph: &mut Graph<D>,
    program: &PairedFrontProgram,
) -> Result<()> {
    use crate::graph::coupled::descriptor::{FrontierBudget, FrontierOutcome};
    use crate::graph::coupled::MachineArcFunctionInput;
    let windows = |bounds: [f64; 2]| crate::graph::Window::new(bounds[0], bounds[1]);
    let arcs = program
        .arcs
        .iter()
        .enumerate()
        .map(|(physical_arc, arc)| {
            let truncated = arc.waiting_rate.trunc();
            if !arc.waiting_rate.is_finite()
                || truncated < f64::from(i32::MIN)
                || truncated > f64::from(i32::MAX)
            {
                return Err(invalid(
                    "paired waiting rate is outside the supported machine range",
                ));
            }
            Ok(MachineArcFunctionInput {
                physical_arc,
                tail_bounds: windows(arc.tail_bounds)?,
                waiting_bounds: windows(arc.waiting_bounds)?,
                waiting_rate: truncated as i32,
                base: &arc.base,
                dependent: arc.dependent.input()?,
                dependent_lower: arc.dependent_lower.input()?,
                dependent_upper: arc.dependent_upper.input()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let waiting_rates: Vec<_> = program.arcs.iter().map(|arc| arc.waiting_rate).collect();
    match graph.prepare_paired_front_program_with_rates(
        program.resource,
        &arcs,
        program.root.input()?,
        windows(program.source_bounds)?,
        windows(program.terminal_bounds)?,
        &waiting_rates,
        FrontierBudget::default(),
    ) {
        FrontierOutcome::Complete(()) => {}
        other => {
            return Err(invalid(format!(
                "paired front program unavailable: {other:?}"
            )))
        }
    }
    if let Some(bounds) = &program.vertex_bounds {
        let bounds = bounds
            .iter()
            .copied()
            .map(windows)
            .collect::<Result<Vec<_>>>()?;
        graph.set_paired_bucket_vertex_bounds(program.resource, &bounds)?;
    }
    Ok(())
}

fn install_resources<const D: usize>(
    graph: &mut Graph<D>,
    vertices: usize,
    resources: Vec<Resource>,
) -> Result<()> {
    for (r, resource) in resources.into_iter().enumerate() {
        graph.edit().resources[r] = match resource.kind.as_str() {
            "disposable" => ResourceKind::Disposable,
            "equality" => ResourceKind::Equality,
            _ => return Err(invalid("resource kind must be disposable or equality")),
        };
        graph.edit().initial[r] = resource.initial;
        #[cfg(feature = "multi-time-windows")]
        if let Some(unions) = resource.time_windows {
            if unions.len() != vertices {
                return Err(invalid("time_windows must have one entry per vertex"));
            }
            for (vertex, union) in unions.into_iter().enumerate() {
                if let Some(union) = union {
                    let windows = union
                        .into_iter()
                        .map(|[a, b]| Window::new(a, b))
                        .collect::<Result<Vec<_>>>()?;
                    graph.set_time_windows(vertex, r, &windows)?;
                }
            }
        }
        if let Some(bounds) = resource.bounds {
            if bounds.len() != vertices {
                return Err(invalid("resource bounds must have one pair per vertex"));
            }
            for (v, [lower, upper]) in bounds.into_iter().enumerate() {
                graph.set_bounds(v, r, lower, upper)?;
            }
        }
    }
    Ok(())
}

/// Preserve the physical arc order, including parallel arcs with different row entries.
fn append_arcs<const D: usize>(
    graph: &mut Graph<D>,
    arcs: Vec<Arc>,
) -> Result<Vec<Vec<(usize, f64)>>> {
    let resources = graph.resources.len();
    let mut append = graph.arc_appender();
    let mut arc_entries = Vec::with_capacity(arcs.len());
    for input in arcs {
        if (!input.consumption.is_empty() && input.consumption.len() != resources)
            || (!input.bounds.is_empty() && input.bounds.len() != resources)
        {
            return Err(invalid(
                "arc consumption/bounds must match the resource count",
            ));
        }
        let mut bounds = crate::graph::ScalarValues::filled(resources, None);
        for (r, window) in input.bounds.into_iter().enumerate() {
            bounds[r] = window.map(|[l, u]| Window::new(l, u)).transpose()?;
        }
        append.push_with_bounds(
            input.tail,
            input.head,
            input.cost,
            input.cost,
            input.consumption.into(),
            bounds,
        )?;
        arc_entries.push(input.entries);
    }
    Ok(arc_entries)
}
