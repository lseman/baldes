//! Separate rank-one and k-path cuts and synchronize network registries.
use super::*;

impl<const D: usize> Round<'_, D> {
    /// Coefficient of registry cut `index` for a route of `network`, using
    /// that network's registry and graph.
    fn network_coefficient(
        &self,
        index: usize,
        network: i32,
        path: &[(usize, usize, i32)],
        enumerated: bool,
    ) -> Result<f64> {
        let oracle = self.oracle_of(network)?;
        Ok(oracle
            .solver
            .cuts
            .route_coefficient(&oracle.solver.graph, index, path, enumerated)? as f64)
    }

    /// Queue rows for registry cuts `before..` and refresh changed memories
    /// of installed registry rows. Returns whether any installed row changed.
    /// With several networks, new cuts of the first registry are mirrored into
    /// every other registry at the same index; each network prices them on
    /// its own graph support, and every column uses its network's coefficient.
    pub(super) fn install_registry_cuts(
        &mut self,
        master: &mut ClpMaster,
        rows: &mut NewRows,
        before: usize,
        sense: impl Fn(&crate::cuts::CutRegistry, usize) -> RowSense,
        kpath: bool,
    ) -> Result<bool> {
        let after = self.state.oracles[0].solver.cuts.cuts.len();
        if self.state.oracles.len() > 1 {
            let added: Vec<_> = self.state.oracles[0].solver.cuts.cuts[before..after].to_vec();
            for oracle in self.state.oracles.iter_mut().skip(1) {
                let registry = &mut oracle.solver.cuts;
                // Cuts registered per network (strong k-path) are already there.
                if registry.cuts.len() == before {
                    registry.cuts.extend(added.iter().cloned());
                } else if registry.cuts.len() != after {
                    return Err(invalid("network cut registries are out of step"));
                }
            }
        }
        // Resolve arc IDs and enumeration membership once per route, not once
        // per cut and route. Membership does not change while rows are installed.
        let paths = self
            .tagged
            .iter()
            .map(|&(_, tag)| {
                let route = &self.state.routes[tag];
                Ok((
                    route.network,
                    physical(self.oracle_of(route.network)?, &route.route)?,
                    self.oracle_of(route.network)?.is_enumerated(&route.route),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let fixed_paths = self
            .state
            .fixed_routes
            .iter()
            .map(|fixed| {
                let route = &fixed.route;
                Ok((
                    route.network,
                    physical(self.oracle_of(route.network)?, &route.route)?,
                    self.oracle_of(route.network)?.is_enumerated(&route.route),
                    fixed.quantity,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        for index in before..after {
            let mut entries = vec![];
            for (&(column, _), (network, path, enumerated)) in self.tagged.iter().zip(&paths) {
                let c = self.network_coefficient(index, *network, path, *enumerated)?;
                if c != 0. {
                    entries.push((column, c));
                }
            }
            let mut fixed = 0.;
            for (network, path, enumerated, quantity) in &fixed_paths {
                fixed += self.network_coefficient(index, *network, path, *enumerated)? * quantity;
            }
            if !fixed.is_finite() {
                return Err(invalid("fixed-route contribution overflow"));
            }
            let registry = &self.state.oracles[0].solver.cuts;
            let cut = &registry.cuts[index];
            let shared = rows.push(sense(registry, index), cut.rhs as f64, fixed, entries);
            let memory = self
                .state
                .oracles
                .iter()
                .map(|oracle| {
                    CutMemory::capture(
                        &oracle.solver.cuts.cuts[index],
                        oracle.solver.graph.graph_id.max(0),
                    )
                })
                .collect();
            for oracle in &mut self.state.oracles {
                oracle.nonlinear_rows.push((index, shared));
            }
            self.cuts.rows.push((index, shared));
            self.cuts.memories.push(memory);
            if kpath {
                self.cuts.kpath_indices.insert(index);
            }
        }
        let mut changed = false;
        for k in 0..self.cuts.rows.len() {
            let (index, shared) = self.cuts.rows[k];
            if shared >= rows.base_shared {
                continue;
            }
            let previous = &self.cuts.memories[k];
            if previous.len() == self.state.oracles.len()
                && previous
                    .iter()
                    .zip(&self.state.oracles)
                    .all(|(memory, oracle)| {
                        memory.matches(
                            &oracle.solver.cuts.cuts[index],
                            oracle.solver.graph.graph_id.max(0),
                        )
                    })
            {
                continue;
            }
            changed = true;
            self.cuts.memories[k] = self
                .state
                .oracles
                .iter()
                .map(|oracle| {
                    CutMemory::capture(
                        &oracle.solver.cuts.cuts[index],
                        oracle.solver.graph.graph_id.max(0),
                    )
                })
                .collect();
            let row = self.state.shared_offset + shared;
            for (&(column, _), (network, path, enumerated)) in self.tagged.iter().zip(&paths) {
                let c = self.network_coefficient(index, *network, path, *enumerated)?;
                master.set_coefficient(row, column, c)?;
            }
        }
        Ok(changed)
    }

    pub(super) fn separate_rank_one(
        &mut self,
        master: &mut ClpMaster,
        rows: &mut NewRows,
        fractional: &[FractionalColumn],
    ) -> Result<(usize, bool)> {
        let before = self.state.oracles[0].solver.cuts.cuts.len();
        if let Some(incidence) = &mut self.cuts.incidence_rank_one {
            use crate::cuts::separation::{Input, Solution};
            let solver = &mut self.state.oracles[0].solver;
            let default_graph = solver.graph.graph_id.max(0);
            let solutions: Vec<_> = fractional
                .iter()
                .map(|column| {
                    Ok(Solution {
                        graph_id: if column.graph_id < 0 {
                            default_graph
                        } else {
                            column.graph_id
                        },
                        enumerated: column.enumerated,
                        arc_ids: column
                            .arc_ids
                            .clone()
                            .ok_or_else(|| invalid("explicit rank-one column arcs"))?,
                    })
                })
                .collect::<Result<_>>()?;
            let mut active = vec![];
            if incidence.memory_type == 1 {
                for (index, descriptor) in &incidence.active {
                    if solver.cuts.retired.contains(index) {
                        continue;
                    }
                    let Some(cut) = solver.cuts.cuts.get(*index) else {
                        continue;
                    };
                    let mut descriptor = descriptor.clone();
                    descriptor.memory.clear();
                    for &graph in &incidence.graph_ids {
                        if let Some(memory) = cut.arc_memory_for_graph_ref(graph) {
                            descriptor.memory.insert(graph, memory.clone());
                        }
                    }
                    active.push(descriptor);
                }
            }
            let input = Input {
                solutions: solutions.iter().collect(),
                values: fractional.iter().map(|column| column.value).collect(),
                cut_memory_type: incidence.memory_type,
                solutions_are_set_sequences: false,
                separation_phase: solver.cuts.separation_phase.clamp(1, incidence.max_rank),
                active_cuts: active,
            };
            let added = incidence
                .separator
                .separate_and_register(&mut solver.cuts, &input)?;
            solver.cuts.separation_phase = incidence.separator.current_phase();
            incidence.active.extend(added);
        } else {
            let (first, rest) = self.state.oracles.split_at_mut(1);
            let solver = &mut first[0].solver;
            let mut graphs = vec![(&solver.graph, self.cuts.network_customers[0].as_slice())];
            for (oracle, customers) in rest.iter().zip(&self.cuts.network_customers[1..]) {
                graphs.push((&oracle.solver.graph, customers.as_slice()));
            }
            solver
                .cuts
                .separate_default_graphs(&graphs, &solver.options, fractional)?;
        }
        let added = self.state.oracles[0].solver.cuts.cuts.len() - before;
        let changed = self.install_registry_cuts(
            master,
            rows,
            before,
            |registry, index| {
                if registry.is_covering(index) {
                    RowSense::GreaterEqual
                } else {
                    RowSense::LessEqual
                }
            },
            false,
        )?;
        Ok((added, changed))
    }

    pub(super) fn separate_kpath(
        &mut self,
        master: &mut ClpMaster,
        rows: &mut NewRows,
        fractional: &[FractionalColumn],
    ) -> Result<(usize, bool)> {
        let mut solutions = vec![];
        let mut values = vec![];
        if matches!(
            self.cuts.kpath_separator,
            Some(KPathSeparation::General { .. })
        ) {
            for &(column, tag) in &self.tagged {
                if self.values[column] <= 1e-9 {
                    continue;
                }
                solutions.push(crate::cuts::separation::Solution {
                    graph_id: self
                        .oracle_of(self.state.routes[tag].network)?
                        .solver
                        .graph
                        .graph_id
                        .max(0),
                    enumerated: self
                        .oracle_of(self.state.routes[tag].network)?
                        .is_enumerated(self.route(tag)),
                    arc_ids: self.route(tag).arcs.clone(),
                });
                values.push(self.values[column]);
            }
            for fixed in &self.state.fixed_routes {
                solutions.push(crate::cuts::separation::Solution {
                    graph_id: self
                        .oracle_of(fixed.route.network)?
                        .solver
                        .graph
                        .graph_id
                        .max(0),
                    enumerated: true,
                    arc_ids: fixed.route.route.arcs.clone(),
                });
                values.push(fixed.quantity);
            }
        }
        let lead = self.lead_fractional(fractional)?;
        let before = self.state.oracles[0].solver.cuts.cuts.len();
        if let Some(KPathSeparation::Standalone(separator)) = self.cuts.kpath_separator.as_mut() {
            let found = separator.separate_fractional(&lead)?;
            // Each network registers the cut on its own vertices, so every
            // registry gains it at the same index.
            for cut in found {
                for k in 0..self.state.oracles.len() {
                    let mut own = cut.clone();
                    if k > 0 {
                        own.customers = self.map_lead_vertices(k, &cut.customers)?;
                        own.memory = self.map_lead_vertices(k, &cut.memory)?;
                    }
                    let solver = &mut self.state.oracles[k].solver;
                    let vertices = solver.graph.vertices.len();
                    let graph = solver.graph.graph_id.max(0);
                    solver
                        .cuts
                        .register_strong_k_path_cut(vertices, graph, &own, 0.)?;
                }
            }
            let added = self.state.oracles[0].solver.cuts.cuts.len() - before;
            let changed = self.install_registry_cuts(
                master,
                rows,
                before,
                |_, _| RowSense::GreaterEqual,
                true,
            )?;
            return Ok((added, changed));
        }
        let Some(separator) = self.cuts.kpath_separator.as_mut() else {
            return Ok((0, false));
        };
        let solver = &mut self.state.oracles[0].solver;
        match separator {
            KPathSeparation::Standalone(_) => unreachable!(),
            KPathSeparation::General { separator, graphs } => {
                for cut in separator.separate(&solutions, &values)? {
                    solver.cuts.register_general_k_path_cut(
                        graphs,
                        separator.preparation.use_packing_sets,
                        &cut,
                        0.,
                    )?;
                }
            }
        }
        let added = solver.cuts.cuts.len() - before;
        let changed =
            self.install_registry_cuts(master, rows, before, |_, _| RowSense::GreaterEqual, true)?;
        Ok((added, changed))
    }
}
