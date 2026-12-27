use super::*;

impl CutRegistry {
    #[cfg(feature = "clp")]
    pub(crate) fn inherit_rank_one_search(&mut self, source: &Self) {
        self.covering_search_rng
            .clone_from(&source.covering_search_rng);
    }

    /// Separates with the current parameters and registers every emitted cut.
    pub fn separate<const D: usize>(
        &mut self,
        g: &Graph<D>,
        customers: &[usize],
        columns: &[FractionalColumn],
    ) -> Result<usize> {
        self.separate_graphs(&[(g, customers)], columns)
    }

    /// Separate over several pricing graphs sharing one packing-set space.
    /// `graphs[k].1[row]` is graph k's vertex of packing set `row`; the first
    /// graph is the registry's own. Cuts of several graphs carry a support per
    /// graph, so each network prices them on its own vertices.
    pub fn separate_graphs<const D: usize>(
        &mut self,
        graphs_in: &[(&Graph<D>, &[usize])],
        columns: &[FractionalColumn],
    ) -> Result<usize> {
        let &[(g, customers), ..] = graphs_in else {
            return Err(invalid("rank-one separation requires a graph"));
        };
        let multi = graphs_in.len() > 1;
        let mut by_id: BTreeMap<i32, (&Graph<D>, Vec<i32>)> = BTreeMap::new();
        for &(graph, rows) in graphs_in {
            if rows.len() != customers.len() {
                return Err(invalid("rank-one graphs must share their packing sets"));
            }
            let mut map = vec![-1i32; graph.vertices.len()];
            for (row, &v) in rows.iter().enumerate() {
                if v >= map.len() || map[v] >= 0 {
                    return Err(invalid("native cut customer IDs"));
                }
                map[v] = row as i32;
            }
            if by_id.insert(graph.graph_id.max(0), (graph, map)).is_some() && multi {
                return Err(invalid("rank-one graphs need distinct nonnegative IDs"));
            }
        }
        let lookup = |id: i32| by_id.get(&id).map(|(graph, map)| (*graph, map));
        let mut parameters = self.parameters.clone();
        parameters.memory_type = parameters.memory_type.for_build();
        let p = &parameters;
        let vertices = g.vertices.len();
        if p.max_rank < 1
            || p.max_rank > 8
            || p.max_cuts < 1
            || customers.len() >= 1024
            || p.violation_epsilon.partial_cmp(&0.) != Some(std::cmp::Ordering::Greater)
        {
            return Err(invalid("native rank-one separation parameters"));
        }
        let mut row_of = vec![-1i32; vertices];
        for (row, &v) in customers.iter().enumerate() {
            if v >= vertices || row_of[v] >= 0 {
                return Err(invalid("native cut customer IDs"));
            }
            row_of[v] = row as i32;
        }
        let mut graph_ids = BTreeSet::from([p.graph_id]);
        for c in columns {
            graph_ids.insert(if c.graph_id < 0 {
                p.graph_id
            } else {
                c.graph_id
            });
        }
        let mut graphs = vec![];
        let mut incidences = vec![];
        for &id in &graph_ids {
            if id < 0 {
                return Err(invalid("negative cut graph ID"));
            }
            let rows = customers.len() as i32;
            let packing = if p.covering { 0 } else { rows };
            let covering =
                if p.covering || (p.use_covering_sets_for_one_row && p.covering_sets_present) {
                    rows
                } else {
                    0
                };
            let (gg, map) = lookup(id).unwrap_or((g, &row_of));
            let mut graph = GraphData {
                id,
                source: gg.source as i32,
                sink: gg.sink as i32,
                elem_set_count: rows,
                packing_set_count: packing,
                covering_set_count: covering,
                packing_neighbourhood: vec![vec![]; packing as usize],
                ..Default::default()
            };
            for (v, &row) in map.iter().enumerate() {
                let mut vertex = VertexData {
                    id: v as i32,
                    ..Default::default()
                };
                if row >= 0 {
                    vertex.elem_sets = vec![row];
                    if packing > 0 {
                        vertex.packing_sets = vec![row];
                    }
                    if covering > 0 {
                        vertex.covering_sets = vec![row];
                    }
                }
                graph.vertices.push(vertex);
            }
            for a in &gg.arcs {
                graph.arcs.push(ArcData {
                    id: a.id,
                    tail: a.tail as i32,
                    head: a.head as i32,
                    ..Default::default()
                });
            }
            let incidence: Incidence = separation::prepare_incidence(&graph)
                .ok_or_else(|| invalid("native cut graph incidence could not be prepared"))?;
            incidences.push((id, incidence));
            graphs.push(graph);
        }
        let route_indices: BTreeMap<_, _> = graph_ids
            .iter()
            .map(|&id| {
                let graph = lookup(id).map_or(g, |(graph, _)| graph);
                (id, super::routes::FractionalRouteIndex::new(graph))
            })
            .collect();
        let mut solutions = vec![];
        for c in columns {
            if !c.value.is_finite() || c.value < 0. {
                return Err(invalid("fractional column value"));
            }
            let column_graph = if c.graph_id < 0 {
                p.graph_id
            } else {
                c.graph_id
            };
            if multi && c.arc_ids.is_some() && lookup(column_graph).is_none() {
                return Err(invalid("unknown fractional column graph"));
            }
            let column_graph_data = lookup(column_graph).map_or(g, |(graph, _)| graph);
            let index = route_indices
                .get(&column_graph)
                .ok_or_else(|| invalid("unknown fractional column graph"))?;
            let arcs = self.fractional_route(column_graph_data, c, index)?;
            solutions.push(Solution {
                graph_id: if c.graph_id < 0 {
                    p.graph_id
                } else {
                    c.graph_id
                },
                enumerated: c.enumerated,
                arc_ids: arcs.iter().map(|a| a.2).collect(),
            });
        }
        let params = Parameters {
            max_num_rows: p.max_rank,
            max_per_vertex: p.max_per_vertex,
            max_num_per_round: p.max_cuts as i32,
            memory_type: p.memory_type as i32,
            arc_memory_type: p.arc_memory_type,
            sp_dependent_memory: p.sp_dependent_memory,
            ls_num_iterations: if p.mode == CandidateMode::LocalSearch {
                p.local_search_rounds
            } else {
                0
            },
            ls_iterations_negative: p.ls_iterations_negative,
            neighbourhood_size: p.neighbourhood_size.min(i32::MAX as usize) as i32,
            max_num_triplets: if p.mode == CandidateMode::CliqueEnumeration {
                0
            } else {
                p.max_triplets.min(i32::MAX as usize) as i32
            },
            violation_tolerance: p.violation_epsilon,
            verbosity: -1,
            type_to_separate: if p.covering { 2 } else { 1 },
            use_cov_sets_for_one_row_packing: p.use_covering_sets_for_one_row,
            ..Default::default()
        };
        let mut state = Separation::new(params);
        state
            .covering_search_rng
            .clone_from(&self.covering_search_rng);
        let refs: Vec<&GraphData> = graphs.iter().collect();
        if !state.prepare(&refs, incidences) {
            return Err(invalid("native rank-one separation preparation failed"));
        }
        if p.max_per_vertex > 0 {
            for (index, cut) in self.cuts.iter().enumerate() {
                if self.retired.contains(&index) {
                    continue;
                }
                for &graph in &graph_ids {
                    let gg = lookup(graph).map_or(g, |(gg, _)| gg);
                    let mut touched = BTreeSet::new();
                    for v in 0..gg.vertices.len() {
                        if cut.pricing_weight_for_graph(graph, v) != 0 {
                            touched.insert(v);
                        }
                    }
                    match cut.memory_kind {
                        MemoryKind::Vertex => {
                            for (v, &present) in cut
                                .memory_for_graph_ref(graph)
                                .unwrap_or(&[])
                                .iter()
                                .enumerate()
                            {
                                if present {
                                    touched.insert(v);
                                }
                            }
                        }
                        MemoryKind::Arc => {
                            if let Some(memory) = cut.arc_memory_for_graph_ref(graph) {
                                for arc in &gg.arcs {
                                    if memory.contains(&arc.id) {
                                        touched.insert(arc.tail);
                                        touched.insert(arc.head);
                                    }
                                }
                            }
                        }
                    }
                    for v in touched {
                        *state.vertex_cut_load.entry((graph, v as i32)).or_default() += 1;
                    }
                }
            }
        }
        // Matching arc-memory cuts inherit the memories of active cuts from
        // earlier rounds. Translate physical customer IDs back to separator
        // row IDs; k-path and custom graph/arc supports use other universes.
        let active_cuts = self
            .cuts
            .iter()
            .enumerate()
            .filter(|(index, cut)| {
                p.memory_type == MemoryType::Arc
                    && !self.retired.contains(index)
                    && cut.memory_kind == MemoryKind::Arc
                    && cut.general_kpath_support.is_none()
                    && cut.graph_support.is_empty()
                    && cut.graph_pricing_support.is_empty()
                    && cut.arc_weights.is_empty()
                    && cut.graph_arc_weights.is_empty()
                    && !cut.visit_once
                    && (cut.class == CutClass::Covering) == p.covering
            })
            .filter_map(|(_, cut)| {
                let support = cut.ordered_support.as_ref()?;
                let mut rows = Vec::with_capacity(support.len());
                let sign = if cut.class == CutClass::Covering {
                    -1
                } else {
                    1
                };
                for &(vertex, weight) in support {
                    let row = *row_of.get(vertex)?;
                    if row < 0 {
                        return None;
                    }
                    rows.push((row, sign * weight));
                }
                rows.sort();
                let (set_ids, numerators) = rows.into_iter().unzip();
                Some(separation::SeparatedCut {
                    id: cut.id,
                    rhs: cut.rhs as f64,
                    kind: if cut.type2 {
                        2
                    } else if sign < 0 {
                        1
                    } else {
                        0
                    },
                    num_rows: support.len() as i32,
                    class: cut.kind,
                    denominator: sign * cut.denominator,
                    numerators,
                    set_ids,
                    memory_type: 1,
                    memory: graph_ids
                        .iter()
                        .map(|&graph| (graph, cut.arc_memory_for_graph(graph)))
                        .collect(),
                })
            })
            .collect();
        let input = Input {
            solutions: solutions.iter().collect(),
            values: columns.iter().map(|c| c.value).collect(),
            cut_memory_type: match p.memory_type {
                MemoryType::Arc => 1,
                MemoryType::AllVertices => 2,
                MemoryType::Automatic | MemoryType::Vertex => 0,
            },
            solutions_are_set_sequences: false,
            separation_phase: if p.start_rank > 0 {
                p.start_rank
            } else {
                p.max_rank
            },
            active_cuts,
        };
        let generated = state
            .separate(&input)
            .ok_or_else(|| invalid("native rank-one separation failed"))?;
        self.separation_phase = state.current_max_rank;
        self.covering_search_rng = state.covering_search_rng;
        let added = generated.len();
        for native in generated {
            let mut cut = RankOneCut {
                weights: vec![0; vertices],
                graph_support: BTreeMap::new(),
                graph_pricing_support: BTreeMap::new(),
                general_kpath_support: None,
                memory: vec![false; vertices],
                graph_dependent_memory: true,
                graph_memories: BTreeMap::new(),
                memory_kind: if native.memory_type == 1 {
                    MemoryKind::Arc
                } else {
                    MemoryKind::Vertex
                },
                arc_memory: BTreeSet::new(),
                graph_arc_memories: BTreeMap::new(),
                arc_weights: BTreeMap::new(),
                graph_arc_weights: Default::default(),
                visit_once: false,
                type2: native.kind == 2,
                denominator: native.denominator.abs(),
                dual: 0.,
                class: if native.kind == 1 {
                    CutClass::Covering
                } else {
                    CutClass::Packing
                },
                rhs: native.rhs as i32,
                kind: native.class,
                id: self.cuts.len() as i32,
                ordered_support: None,
            };
            let mut ordered = vec![];
            for r in 0..native.num_rows as usize {
                let vertex = customers[native.set_ids[r] as usize];
                let weight = native.numerators[r].abs();
                cut.weights[vertex] = weight;
                ordered.push((vertex, weight));
            }
            cut.ordered_support = Some(ordered);
            if multi {
                for (&graph, (_, map)) in &by_id {
                    let mut support: Vec<(usize, i32)> = (0..native.num_rows as usize)
                        .filter_map(|r| {
                            let row = native.set_ids[r];
                            let vertex = map.iter().position(|&x| x == row)?;
                            Some((vertex, native.numerators[r].abs()))
                        })
                        .collect();
                    support.sort_unstable();
                    cut.graph_support.insert(graph, support);
                }
            }
            for (&graph, memory) in &native.memory {
                if native.memory_type == 1 {
                    cut.graph_arc_memories.insert(graph, memory.clone());
                    cut.arc_memory.extend(memory.iter().copied());
                } else {
                    let size = lookup(graph).map_or(vertices, |(gg, _)| gg.vertices.len());
                    let selected = cut
                        .graph_memories
                        .entry(graph)
                        .or_insert_with(|| vec![false; size]);
                    *selected = vec![false; size];
                    for &v in memory {
                        if let Some(slot) = selected.get_mut(v as usize) {
                            *slot = true;
                        }
                        if !multi || graph == p.graph_id {
                            if let Some(slot) = cut.memory.get_mut(v as usize) {
                                *slot = true;
                            }
                        }
                    }
                }
            }
            self.cuts.push(cut);
        }
        Ok(added)
    }

    /// or_rcsp_separate_cuts_default: the option-driven separator, packing
    /// then (with covering sets) covering, starting at the separation phase.
    pub fn separate_default<const D: usize>(
        &mut self,
        g: &Graph<D>,
        options: &Options,
        customers: &[usize],
        columns: &[FractionalColumn],
    ) -> Result<usize> {
        self.separate_default_graphs(&[(g, customers)], options, columns)
    }

    /// [`Self::separate_default`] over several graphs sharing packing sets.
    pub fn separate_default_graphs<const D: usize>(
        &mut self,
        graphs: &[(&Graph<D>, &[usize])],
        options: &Options,
        columns: &[FractionalColumn],
    ) -> Result<usize> {
        let &[(g, _), ..] = graphs else {
            return Err(invalid("rank-one separation requires a graph"));
        };
        let rows = options.get("BALDESrankOneCutsMaxNumRows")?;
        let triplets = options.get("BALDESrankOneCutsMaxNumTriplets")?;
        if rows > 3. && triplets < 1. {
            return Err(invalid(
                "lm-1Rank cuts separator: separation of 4 and 5-rows cuts needs tuple based separation",
            ));
        }
        if rows > 5. {
            return Err(invalid(
                "lm-1Rank cuts separator: separation of 6-row and more cuts is not supported",
            ));
        }
        if rows < 1. {
            return Err(invalid(
                "lm-1Rank cuts separator: at least one row required",
            ));
        }
        let per_round = options.get("BALDESrankOneCutsMaxNumPerRound")?;
        if per_round < 1. {
            return Err(invalid(
                "lm-1Rank cuts separator: positive cuts per round required",
            ));
        }
        let raw_iterations = options.get("BALDESrankOneCutsLSnumIterations")?;
        let iterations = raw_iterations.abs();
        let kind = options.get("BALDESrankOneCutsTypeToSeparate")? as i32;
        if !(0..=2).contains(&kind) {
            return Err(invalid("BALDESrankOneCutsTypeToSeparate must be 0, 1 or 2"));
        }
        let max_per_vertex = options.get("BALDESrankOneCutsMaxPerVertex")?;
        if max_per_vertex < 0. {
            return Err(invalid("BALDESrankOneCutsMaxPerVertex must be nonnegative"));
        }
        let policy = memory_policy(options)?;
        let p = &mut self.parameters;
        p.violation_epsilon = 0.02;
        p.max_per_vertex = max_per_vertex as usize;
        p.max_triplets = triplets as usize;
        let neighbourhood = options.get("BALDESrankOneCutsNeighbourhoodSize")?;
        if neighbourhood < 1. {
            return Err(invalid(
                "BALDESrankOneCutsNeighbourhoodSize must be positive",
            ));
        }
        p.neighbourhood_size = neighbourhood as usize;
        p.local_search_rounds = iterations.min(1e9) as i32;
        p.ls_iterations_negative = raw_iterations < 0.;
        p.max_rank = rows as i32;
        if self.separation_phase > rows as i32 {
            self.separation_phase = rows as i32;
        }
        let phase = self.separation_phase;
        let mut found = 0;
        for covering in [false, true] {
            if (!covering && kind == 2) || (covering && (kind == 1 || !self.covering_sets_present))
            {
                continue;
            }
            let p = &mut self.parameters;
            p.max_cuts = per_round as usize;
            p.mode = if iterations > 0. {
                CandidateMode::LocalSearch
            } else {
                CandidateMode::Tuple
            };
            p.covering = covering;
            p.start_rank = phase;
            p.arc_memory_type = policy.arc_memory_type;
            p.covering_sets_present = covering || self.covering_sets_present;
            p.use_covering_sets_for_one_row =
                options.get("BALDESuseCovSetsForSepOneRowPackingCuts")? != 0.;
            p.sp_dependent_memory = policy.sp_dependent;
            p.graph_id = g.graph_id.max(0);
            p.memory_type = policy.memory_type;
            found += self.separate_graphs(graphs, columns)?;
        }
        Ok(found)
    }
}
