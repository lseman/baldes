use super::join::{coupled_canonical_join, crossing_arc_path, crossing_cost, terminal_arc_path};
use super::*;

impl<const D: usize> Enumeration<D> {
    /// Directional elementary enumeration with a shared path-equivalence store.
    /// Completion is supplied by the complete pricing stores at these same costs.
    /// The caller must return `true` whenever the supplied label may have a
    /// qualifying completion; returning `false` removes that label. This
    /// contract also applies to labels with coupled-resource fronts.
    pub fn run_directional<F: Fn(bool, &Label<D>) -> bool>(
        g: &Graph<D>,
        grid: &BucketGraph,
        controls: &Controls,
        completion: F,
    ) -> Result<Self> {
        Self::run_with_symmetry(g, grid, controls, &[], None, completion)
    }

    pub fn run_with_symmetry<F: Fn(bool, &Label<D>) -> bool>(
        g: &Graph<D>,
        grid: &BucketGraph,
        controls: &Controls,
        reverse: &[usize],
        cuts: Option<CutTables>,
        completion: F,
    ) -> Result<Self> {
        Self::run_with_concatenation_limit(g, grid, controls, reverse, cuts, None, completion, None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Keep the completion filter and concatenation limit local to this search"
    )]
    pub(crate) fn run_with_concatenation_limit<F: Fn(bool, &Label<D>) -> bool>(
        g: &Graph<D>,
        grid: &BucketGraph,
        controls: &Controls,
        reverse: &[usize],
        cuts: Option<CutTables>,
        branching: Option<&crate::pricing::restrictions::RyanFosterResources>,
        completion: F,
        concatenation_limit: Option<std::time::Duration>,
    ) -> Result<Self> {
        let effective = controls.for_graph(g)?;
        let controls = &effective;
        if let Some(walk) = g.walk_memory_relaxation() {
            return Self::run_with_concatenation_limit(
                &walk,
                grid,
                controls,
                reverse,
                cuts,
                branching,
                completion,
                concatenation_limit,
            );
        }

        let consumption = !reverse.is_empty();
        if consumption && g.max_route_arcs().is_some() {
            return Err(invalid(
                "bounded walks require ordinary directional enumeration",
            ));
        }
        let union_reversal = consumption
            && g.coupled_kernel()
                .is_some_and(|k| k.reversal_union_required());
        if consumption
            && g.coupled_kernel()
                .is_some_and(|k| !k.reversal_eligible(reverse))
        {
            return Err(invalid(
                "this coupled resource contract requires ordinary directional enumeration",
            ));
        }
        if consumption && g.has_time_windows() {
            return Err(invalid(
                "multi-time-window enumeration requires ordinary directional buckets",
            ));
        }
        if consumption && cuts.and_then(|c| c.presence).is_some_and(|p| p.active()) {
            return Err(invalid(
                "presence enumeration requires ordinary directional buckets",
            ));
        }
        if consumption && !crate::graph::symmetry::reduced_costs_symmetric(g, reverse) {
            let costs = crate::graph::symmetry::reversal_costs(g, reverse).ok_or_else(|| {
                invalid("nonconservative reduced costs cannot use symmetric enumeration")
            })?;
            let mut transformed = g.clone();
            for (arc, cost) in transformed.edit().arcs.iter_mut().zip(costs) {
                arc.reduced_cost = cost;
            }
            let mut result = Self::run_with_concatenation_limit(
                &transformed,
                grid,
                controls,
                reverse,
                cuts,
                branching,
                completion,
                concatenation_limit,
            )?;
            result.pruning.symmetry_transformed = true;
            return Ok(result);
        }
        let depot_mask = crate::graph::symmetry::depot_mask(g);
        if !consumption && (grid.backward.buckets.is_empty() || g.has_ranged_equality_sink()) {
            return Self::run_forward_with_completion(
                g, grid, controls, cuts, branching, completion,
            );
        }
        if grid.resource_slots.is_empty() && grid.paired_vertices.is_none() {
            if union_reversal {
                return Self::run_forward_with_completion(
                    g,
                    grid,
                    controls,
                    cuts,
                    branching,
                    |_, _| true,
                );
            }
            return Self::run_forward_with_completion(
                g, grid, controls, cuts, branching, completion,
            );
        }
        g.validate()?;
        if controls.label_limit == 0 || controls.path_limit == 0 || !controls.cutoff.is_finite() {
            return Err(invalid("invalid enumeration controls"));
        }
        if let Some(presence) = cuts.and_then(|c| c.presence) {
            presence.validate_engine(g.arcs.len())?;
        }
        let preserve = controls.preserve_arc_paths
            || g.has_coupled_resources()
            || cuts.and_then(|c| c.presence).is_some_and(|p| p.active());
        let preserve_paths = controls.preserve_arc_paths
            || cuts.and_then(|c| c.presence).is_some_and(|p| p.active())
            || (g.has_coupled_resources()
                && !g
                    .coupled_kernel()
                    .is_some_and(|kernel| kernel.machine_paired_join_complete()));
        let started = Instant::now();
        let mut forward = Storage::new(controls.partitions)?;
        let mut backward = Storage::new(controls.partitions)?;
        forward.preserve_arc_paths = preserve;
        backward.preserve_arc_paths = preserve;
        if let Some(cuts) = cuts {
            let protected = cuts.knapsack.dominance_protected_resources();
            forward.protected_resources.clone_from(&protected);
            backward.protected_resources = protected;
        }
        let mut pruning = PruningFrontier::for_run(preserve && preserve_paths);
        let mut paths = PathStorage::new(controls.partitions)?;
        let mut extensions = 0usize;
        paths.preserve_arc_paths = preserve_paths;
        let mut crossing = vec![vec![]; g.vertices.len()];
        let mut roots = vec![];
        for direction in [true, false] {
            let vertex = if direction { g.source } else { g.sink };
            let mut root = Label {
                id: 0,
                vertex,
                resources: crate::graph::ResourceValues::filled(g.resources.len(), 0.),
                reduced_cost: 0.,
                original_cost: 0.,
                visited: [0; 16],
                element_hash: 0,
                parent: None,
                arc: None,
                hops: 0,
                cut_words: [0; FULL_WORDS],
                cut_cost: 0.,
                presence_state: cuts.and_then(|c| c.presence).and_then(|p| p.empty_state()),
                branch_state: branching.filter(|b| b.resources != 0).map(|_| None),
                coupled_state: g.coupled_kernel().map(|k| {
                    if consumption {
                        k.reversal_root(direction)
                    } else {
                        k.root(direction)
                    }
                }),
            };
            for r in 0..g.resources.len() {
                root.resources[r] = g
                    .root_resource(r, direction)
                    .ok_or_else(|| invalid("enumeration root outside vertex windows"))?;
            }
            if !direction {
                grid.restrict_backward_arrival(g, vertex, &mut root.resources)
                    .ok_or_else(|| invalid("enumeration root outside effective windows"))?;
            }
            if !root.add_elements(&g.vertices[vertex].elements) {
                return Err(invalid("invalid enumeration root elements"));
            }
            if let Some(c) = &cuts {
                c.apply_vertex(&mut root)?;
            }
            roots.push(root);
        }
        for direction in [true, false] {
            if consumption && !direction {
                continue;
            }
            let storage = if direction {
                &mut forward
            } else {
                &mut backward
            };
            let root = &roots[if direction { 0 } else { 1 }];
            let opposite_root = &roots[if direction && !consumption { 1 } else { 0 }];
            storage.insert(g, root.clone(), direction);
            let step = controls.label_limit / 50;
            let mut checkpoint = 0;
            let mut coupled_workspace = crate::graph::coupled::CoupledWorkspace::default();
            while let Some(from_id) = storage.pop_id() {
                if started.elapsed() > controls.time_limit {
                    return Err(incomplete("enumeration time limit exceeded"));
                }
                let generated = storage.arena.len();
                if generated > controls.label_limit {
                    return Err(incomplete("enumeration label budget exceeded"));
                }
                if generated - checkpoint >= step {
                    let ratio = generated as f64 / controls.label_limit as f64;
                    if 1. - ratio / 1.5 < storage.pending as f64 / generated as f64 {
                        return Err(incomplete("enumeration pending-label budget exceeded"));
                    }
                    checkpoint += step;
                }
                let from = &storage.arena[from_id];
                if controls
                    .max_route_arcs
                    .is_some_and(|limit| from.hops >= limit)
                {
                    continue;
                }
                let v = grid.internal[from.vertex];
                let Some(bucket) = grid
                    .bucket_id_checked(
                        direction,
                        v,
                        grid.coordinates_with_paired(
                            g,
                            direction,
                            &from.resources,
                            from.coupled_state.as_deref(),
                        )
                        .ok_or_else(|| {
                            incomplete("paired enumeration coordinate is unavailable")
                        })?,
                    )
                    .map_err(|()| incomplete("enumeration bucket index overflow"))?
                else {
                    continue;
                };
                for arc in &grid.direction(direction).buckets[v][bucket].arcs {
                    extensions = extensions.wrapping_add(1);
                    if extensions & 255 == 0 && started.elapsed() > controls.time_limit {
                        return Err(incomplete("enumeration time limit exceeded"));
                    }
                    let from = &storage.arena[from_id];
                    let physical = &g.arcs[arc.physical];
                    if g.max_route_arcs().is_some()
                        && (physical.head == g.source || physical.tail == g.sink)
                    {
                        continue;
                    }
                    let mut next = from.clone_without_coupled();
                    next.parent = Some(from.id);
                    next.arc = Some(arc.physical);
                    next.vertex = if direction {
                        physical.head
                    } else {
                        physical.tail
                    };
                    next.hops += 1;
                    if let (Some(branching), Some(state)) = (branching, &mut next.branch_state) {
                        if !branching.traverse_arc(state, arc.physical)
                            || !branching.can_visit(state, next.vertex)
                        {
                            continue;
                        }
                    }
                    if let Some(kernel) = g.coupled_kernel() {
                        let state = from
                            .coupled_state
                            .as_deref()
                            .ok_or_else(|| invalid("missing coupled enumeration state"))?;
                        let Some((mut next_state, _)) = (if consumption {
                            kernel.extend_reversal_with_workspace(
                                state,
                                arc.physical,
                                direction,
                                &mut coupled_workspace,
                            )
                        } else {
                            kernel.extend_with_workspace(
                                state,
                                arc.physical,
                                direction,
                                &mut coupled_workspace,
                            )
                        })?
                        else {
                            continue;
                        };
                        (next.reduced_cost, next.original_cost) = next_state.account_extension(
                            state,
                            physical.reduced_cost,
                            physical.cost,
                        )?;
                        next.coupled_state = Some(next_state);
                    } else {
                        next.reduced_cost = physical.reduced_cost + from.reduced_cost;
                        next.original_cost = from.original_cost + physical.cost;
                    }
                    if !next.reduced_cost.is_finite() || !next.original_cost.is_finite() {
                        return Err(incomplete("enumeration cost overflow"));
                    }
                    if !next.add_elements(&physical.elements) {
                        continue;
                    }
                    let mut q = next.resources;
                    if let Some(jump) = arc.jump {
                        for (r, &slot) in grid.resource_slots.iter().enumerate() {
                            if g.resources[slot] == ResourceKind::Equality {
                                continue;
                            }
                            let value = grid.direction(direction).corners[v][jump][r];
                            q[slot] = if direction {
                                q[slot].max(value)
                            } else {
                                q[slot].min(value)
                            };
                        }
                    }
                    let Some(q) = extend_resources(g, physical, q, direction) else {
                        continue;
                    };
                    next.resources = q;
                    if !direction
                        && grid
                            .restrict_backward_arrival(g, next.vertex, &mut next.resources)
                            .is_none()
                    {
                        continue;
                    }
                    if let Some(c) = &cuts {
                        c.along_arc(&mut next, direction, arc.physical)?;
                    }
                    let terminal = next.vertex == if direction { g.sink } else { g.source };
                    if !terminal {
                        // Do not project an already non-elementary prefix into
                        // completion. Keep the candidate vertex out of the NG
                        // projection until the callback has accepted it.
                        if !next.can_add_elements(&g.vertices[next.vertex].elements) {
                            continue;
                        }
                        let before = grid
                            .coordinates_with_paired(
                                g,
                                direction,
                                &next.resources,
                                next.coupled_state.as_deref(),
                            )
                            .ok_or_else(|| {
                                incomplete("paired enumeration coordinate is unavailable")
                            })?[0]
                            <= grid.middle + EPSILON;
                        if !direction && before {
                            continue;
                        }
                        // Existing completion callbacks prove one directional role.
                        // A union prefix also stands for its reversed suffix role.
                        if !union_reversal && !completion(direction, &next) {
                            pruning.completion_rejections += 1;
                            continue;
                        }
                        if direction && !before {
                            crossing[next.vertex].push(next);
                            continue;
                        }
                    }
                    if terminal {
                        if let (Some(branching), Some(state)) = (branching, &next.branch_state) {
                            if !branching.accepts(state) {
                                continue;
                            }
                        }
                        let mut machine_contribution = None;
                        if let Some(kernel) = g.coupled_kernel() {
                            let state = next
                                .coupled_state
                                .as_deref()
                                .ok_or_else(|| invalid("missing coupled terminal state"))?;
                            let root = kernel.root(!direction);
                            let contribution = if direction {
                                kernel.machine_join_contribution(state, &root)
                            } else {
                                kernel.machine_join_contribution(&root, state)
                            };
                            let paired_resource = kernel.retained_paired_machine_resource();
                            if paired_resource.is_some() || kernel.has_custom_machine_resource() {
                                let (forward, backward) = if direction {
                                    (Box::new(state.clone()), root.clone())
                                } else {
                                    (root.clone(), Box::new(state.clone()))
                                };
                                machine_contribution = Some((
                                    kernel.machine_identity().clone(),
                                    contribution,
                                    paired_resource,
                                    forward,
                                    backward,
                                ));
                            }
                            if kernel.has_costs() {
                                let value = if direction {
                                    coupled_canonical_join(g, state, &root)?
                                } else {
                                    coupled_canonical_join(g, &root, state)?
                                };
                                let Some((reduced, original)) = value else {
                                    continue;
                                };
                                next.reduced_cost = reduced;
                                next.original_cost = original;
                            } else {
                                let correction = if direction {
                                    kernel.join(state, &root)?
                                } else {
                                    kernel.join(&root, state)?
                                };
                                let Some(correction) = correction else {
                                    continue;
                                };
                                next.reduced_cost += correction;
                                next.original_cost += correction;
                            }
                        }
                        // Reaching the source window is insufficient for an
                        // equality resource: the suffix must reach the actual
                        // initial value, not another value in that window.
                        if !direction
                            && g.resources.iter().enumerate().any(|(r, kind)| {
                                *kind == ResourceKind::Equality
                                    && next.resources[r] != roots[0].resources[r]
                            })
                        {
                            continue;
                        }
                        if let Some(c) = &cuts {
                            // The opposite root owns the terminal's cut state.
                            next.reduced_cost = if direction {
                                c.join(
                                    g,
                                    consumption,
                                    &next,
                                    opposite_root,
                                    ((next.reduced_cost + 0.0) + 0.0) + 0.0,
                                )?
                            } else {
                                c.join(
                                    g,
                                    consumption,
                                    opposite_root,
                                    &next,
                                    ((0.0 + next.reduced_cost) + 0.0) + 0.0,
                                )?
                            };
                        }
                        // Symmetric cost joins use the forward source seed,
                        // but elementarity still checks the physical terminal.
                        // Comparing with that source seed would reject every
                        // forward terminal because the path already owns it.
                        let terminal_root = &roots[if direction { 1 } else { 0 }];
                        if next
                            .visited
                            .iter()
                            .zip(&terminal_root.visited)
                            .any(|(a, b)| a & b != 0)
                        {
                            continue;
                        }
                        if !next.reduced_cost.is_finite() || !next.original_cost.is_finite() {
                            return Err(incomplete("enumeration terminal cost overflow"));
                        }
                        if next.reduced_cost > controls.cutoff - EPSILON {
                            pruning.terminal(next.reduced_cost);
                            continue;
                        }
                        if !next.add_elements(&g.vertices[terminal_root.vertex].elements) {
                            continue;
                        }
                        let arcs = terminal_arc_path(&next, &storage.arena, direction);
                        paths.insert_with_machine_contribution(
                            Path {
                                reduced_cost: next.reduced_cost,
                                original_cost: next.original_cost,
                                visited: next.visited,
                                element_hash: next.element_hash,
                                arcs,
                            },
                            machine_contribution,
                        );
                        if paths.len > controls.path_limit {
                            return Err(incomplete("enumeration path budget exceeded"));
                        }
                    } else {
                        if !next.add_elements(&g.vertices[next.vertex].elements) {
                            continue;
                        }
                        if let (Some(branching), Some(state)) = (branching, &mut next.branch_state)
                        {
                            if !branching.visit(state, next.vertex) {
                                continue;
                            }
                        }
                        if let Some(state) = &mut next.coupled_state {
                            state.custom_machine_enter_vertex();
                        }
                        if let Some(c) = &cuts {
                            c.apply_vertex(&mut next)?;
                        }
                        storage.insert(g, next, direction);
                    }
                }
            }
        }
        // Bucket, partition and original-cost order determine which equivalent
        // elementary route survives. Preserve that order across crossing joins.
        let concatenation_started = Instant::now();
        let expired = || {
            started.elapsed() > controls.time_limit
                || concatenation_limit.is_some_and(|limit| concatenation_started.elapsed() > limit)
        };
        // Keep independent counters for indexing, bound preparation and scans.
        let tick = |count: &mut usize| -> Result<()> {
            *count = count.wrapping_add(1);
            if *count & 255 == 0 && expired() {
                return Err(incomplete("enumeration concatenation time limit exceeded"));
            }
            Ok(())
        };
        let opposite = if consumption { &forward } else { &backward };
        let mut buckets: Vec<Vec<Vec<usize>>> = grid
            .direction(consumption)
            .buckets
            .iter()
            .map(|row| vec![vec![]; row.len()])
            .collect();
        let mut indexed = 0usize;
        for row in &opposite.partitions {
            for &id in row {
                tick(&mut indexed)?;
                let label = &opposite.arena[id];
                let vertex = grid.internal[label.vertex];
                if let Some(k) = grid
                    .bucket_id_checked(
                        consumption,
                        vertex,
                        grid.coordinates_with_paired(
                            g,
                            consumption,
                            &label.resources,
                            label.coupled_state.as_deref(),
                        )
                        .ok_or_else(|| {
                            incomplete("paired enumeration coordinate is unavailable")
                        })?,
                    )
                    .map_err(|()| incomplete("enumeration bucket index overflow"))?
                {
                    buckets[vertex][k].push(id);
                }
            }
        }
        let label_key = |l: &Label<D>| {
            l.key_with(
                cuts.and_then(|c| c.info.vertex_cut_potential.get(l.vertex))
                    .copied()
                    .unwrap_or(0.0),
            )
        };
        // A full-memory join can reduce the sum of the label keys. Include
        // every possible negative field correction before pruning the sorted
        // opposite labels; otherwise improving cut contributions lose routes.
        let minimum_cut_join = cuts.map_or(0., |c| {
            c.full.fields.iter().fold(0., |lower, field| {
                let correction = (if field.covering {
                    -field.cost
                } else {
                    field.cost
                })
                .min(0.);
                crate::core::rounding::add_down(lower, correction).unwrap_or(f64::NEG_INFINITY)
            })
        });
        let minimum_knapsack_join = cuts.map_or(0., |c| {
            c.knapsack
                .global_cost_lower_bound()
                .unwrap_or(f64::NEG_INFINITY)
        });
        for row in &mut buckets {
            if expired() {
                return Err(incomplete("enumeration concatenation time limit exceeded"));
            }
            for bucket in row {
                bucket.sort_by(|&a, &b| {
                    label_key(&opposite.arena[a])
                        .total_cmp(&label_key(&opposite.arena[b]))
                        .then(a.cmp(&b))
                });
            }
        }
        // Each bucket's bound includes all of its predecessor buckets. A
        // worklist computes that transitive minimum even if bucket order is
        // not topological; ignoring the query's minimum-index gate can only
        // make the resulting bound more conservative.
        let mut bucket_bounds = Vec::with_capacity(buckets.len());
        let mut preparation_work = 0usize;
        for (vertex, row) in buckets.iter().enumerate() {
            if expired() {
                return Err(incomplete("enumeration concatenation time limit exceeded"));
            }
            let mut bounds: Vec<f64> = row
                .iter()
                .map(|bucket| {
                    bucket.iter().fold(f64::INFINITY, |lower, &id| {
                        let key = label_key(&opposite.arena[id]);
                        lower.min(if key.is_finite() {
                            key
                        } else {
                            f64::NEG_INFINITY
                        })
                    })
                })
                .collect();
            let mut successors = vec![Vec::new(); row.len()];
            for (bucket, graph_bucket) in grid.direction(consumption).buckets[vertex]
                .iter()
                .enumerate()
            {
                for predecessor in &graph_bucket.predecessors {
                    tick(&mut preparation_work)?;
                    if let Some(dependents) = successors.get_mut(predecessor.bucket.bucket) {
                        dependents.push(bucket);
                    }
                }
            }
            let mut work: Vec<usize> = (0..row.len())
                .filter(|&bucket| bounds[bucket] != f64::INFINITY)
                .collect();
            while let Some(bucket) = work.pop() {
                for &dependent in &successors[bucket] {
                    tick(&mut preparation_work)?;
                    if bounds[bucket] < bounds[dependent] {
                        bounds[dependent] = bounds[bucket];
                        work.push(dependent);
                    }
                }
            }
            bucket_bounds.push(bounds);
        }
        let mut coupled_completion = crate::graph::coupled::CoupledStateBounds::default();
        if g.coupled_kernel().is_some_and(|k| k.has_costs()) {
            for row in &opposite.partitions {
                for &id in row {
                    tick(&mut preparation_work)?;
                    coupled_completion.include(opposite.arena[id].coupled_state.as_deref());
                }
            }
        }
        // These hulls describe only each bucket's own opposite labels, not
        // its predecessor buckets. A failed resource check may skip that row
        // but must still traverse the predecessor staircase below.
        let coupled_rows = if g.coupled_kernel().is_some() && !consumption {
            let mut rows = Vec::with_capacity(buckets.len());
            for vertex in &buckets {
                let mut row = Vec::with_capacity(vertex.len());
                for bucket in vertex {
                    tick(&mut preparation_work)?;
                    if bucket.is_empty() {
                        row.push(None);
                        continue;
                    }
                    let mut bounds = crate::graph::coupled::CoupledStateBounds::default();
                    for &id in bucket {
                        tick(&mut preparation_work)?;
                        bounds.include(opposite.arena[id].coupled_state.as_deref());
                    }
                    row.push(Some(Box::new(bounds)));
                }
                rows.push(row);
            }
            Some(rows)
        } else {
            None
        };
        let mut examined = 0usize;
        for vertex in 0..grid.order.len() {
            let v = grid.order[vertex];
            for f in &crossing[v] {
                tick(&mut examined)?;
                let resource_lower = g.coupled_kernel().map_or(0., |kernel| {
                    kernel.completion_correction_lower(
                        true,
                        f.coupled_state.as_deref(),
                        &coupled_completion,
                    )
                });
                let mut q = grid
                    .coordinates_with_paired(g, true, &f.resources, f.coupled_state.as_deref())
                    .ok_or_else(|| incomplete("paired enumeration coordinate is unavailable"))?;
                if consumption {
                    for (r, resource) in q[..grid.dimensions].iter_mut().enumerate() {
                        *resource = grid.upper[vertex][r] + grid.lower[vertex][r] - *resource;
                    }
                }
                let Some(k) = grid
                    .bucket_id_checked(consumption, vertex, q)
                    .map_err(|()| incomplete("enumeration bucket index overflow"))?
                else {
                    continue;
                };
                let key = label_key(f);
                let presence = cuts.and_then(|c| c.presence).filter(|p| p.active());
                let presence_lower = match presence {
                    Some(presence) => presence.join_correction_lower_bound(&f.presence_state)?,
                    None => Some(0.),
                };
                let coupled_costs = g.coupled_kernel().is_some_and(|kernel| kernel.has_costs());
                let paired_sum = resource_lower == 0.
                    && presence.is_none()
                    && minimum_cut_join == 0.
                    && minimum_knapsack_join == 0.
                    && f.coupled_state
                        .as_deref()
                        .and_then(|state| state.paired_completion_key(0., 0.))
                        .is_some();
                let ordered_bound = |other: f64| {
                    if paired_sum {
                        key + other
                    } else if coupled_costs
                        || presence.is_some()
                        || minimum_cut_join != 0.
                        || minimum_knapsack_join != 0.
                    {
                        crate::core::rounding::add_down(key, other)
                            .and_then(|v| crate::core::rounding::add_down(v, minimum_cut_join))
                            .and_then(|v| crate::core::rounding::add_down(v, minimum_knapsack_join))
                            .and_then(|v| {
                                presence_lower.and_then(|p| crate::core::rounding::add_down(v, p))
                            })
                            .and_then(|v| {
                                if coupled_costs {
                                    crate::core::rounding::add_down(v, resource_lower)
                                } else {
                                    Some(v)
                                }
                            })
                            .unwrap_or(f64::NEG_INFINITY)
                    } else {
                        key + other + minimum_cut_join
                    }
                };
                let mut pending = vec![(k, 0usize)];
                while let Some((bucket, min)) = pending.pop() {
                    tick(&mut examined)?;
                    let lower = bucket_bounds[vertex][bucket];
                    if lower == f64::INFINITY {
                        continue;
                    }
                    let bucket_bound = ordered_bound(lower);
                    if bucket_bound >= controls.cutoff {
                        pruning.ordered(bucket_bound);
                        continue;
                    }
                    let row_possible = match (&coupled_rows, g.coupled_kernel()) {
                        (Some(rows), Some(kernel)) => {
                            rows[vertex][bucket].as_deref().is_some_and(|bounds| {
                                kernel.completion_feasible(true, f.coupled_state.as_deref(), bounds)
                            })
                        }
                        _ => true,
                    };
                    for (position, &id) in (if row_possible {
                        &buckets[vertex][bucket][..]
                    } else {
                        &[]
                    })
                    .iter()
                    .enumerate()
                    {
                        tick(&mut examined)?;
                        let b = &opposite.arena[id];
                        let candidate_key = if position == 0 {
                            label_key(b)
                        } else {
                            let half_potential = cuts
                                .and_then(|c| c.info.vertex_cut_potential.get(b.vertex))
                                .map_or(0., |&value| 0.5 * value);
                            b.coupled_state
                                .as_deref()
                                .and_then(|state| {
                                    state.paired_completion_scan_key(half_potential, b.cut_cost)
                                })
                                .unwrap_or_else(|| label_key(b))
                        };
                        let bound = ordered_bound(candidate_key);
                        if if paired_sum {
                            bound.partial_cmp(&controls.cutoff) != Some(std::cmp::Ordering::Less)
                        } else {
                            bound >= controls.cutoff
                        } {
                            pruning.ordered(bound);
                            break;
                        }
                        if let (Some(branching), Some(forward), Some(backward)) =
                            (branching, &f.branch_state, &b.branch_state)
                        {
                            if !branching.joins(forward, backward) {
                                continue;
                            }
                        }
                        if controls.max_route_arcs.is_some_and(|limit| {
                            f.hops.checked_add(b.hops).is_none_or(|hops| hops > limit)
                        }) || f.visited.iter().zip(&b.visited).zip(&depot_mask).any(
                            |((x, y), depot)| {
                                x & y & if consumption { !depot } else { u64::MAX } != 0
                            },
                        ) {
                            continue;
                        }
                        let Some((cost, original_cost)) =
                            crossing_cost(g, cuts, consumption, f, b)?
                        else {
                            continue;
                        };
                        if cost >= controls.cutoff {
                            pruning.joined(cost);
                            continue;
                        }
                        if !crate::labeling::standard_resources_join(
                            g,
                            &f.resources,
                            &b.resources,
                            consumption,
                        ) {
                            continue;
                        }
                        let arcs = crossing_arc_path(
                            f,
                            b,
                            &forward.arena,
                            &opposite.arena,
                            consumption,
                            reverse,
                        );
                        let mut visited = f.visited;
                        for (x, y) in visited.iter_mut().zip(&b.visited) {
                            *x |= *y;
                        }
                        let mut element_hash = f.element_hash.wrapping_add(b.element_hash);
                        if consumption {
                            for &e in &g.vertices[g.source].elements {
                                let e = e as u32;
                                element_hash =
                                    element_hash.wrapping_sub(e.wrapping_mul(e).wrapping_mul(e));
                            }
                            for &e in &g.vertices[g.sink].elements {
                                visited[e / 64] |= 1 << (e % 64);
                                let e = e as u32;
                                element_hash =
                                    element_hash.wrapping_add(e.wrapping_mul(e).wrapping_mul(e));
                            }
                        }
                        let machine_contribution = g.coupled_kernel().and_then(|kernel| {
                            let forward = f.coupled_state.as_deref()?;
                            let backward = b.coupled_state.as_deref()?;
                            let contribution = kernel.machine_join_contribution(forward, backward);
                            let paired_resource = kernel.retained_paired_machine_resource();
                            (paired_resource.is_some() || kernel.has_custom_machine_resource())
                                .then(|| {
                                    (
                                        kernel.machine_identity().clone(),
                                        contribution,
                                        paired_resource,
                                        Box::new(forward.clone()),
                                        Box::new(backward.clone()),
                                    )
                                })
                        });
                        paths.insert_with_machine_contribution(
                            Path {
                                reduced_cost: cost,
                                original_cost,
                                visited,
                                element_hash,
                                arcs,
                            },
                            machine_contribution,
                        );
                        if paths.len > controls.path_limit {
                            return Err(incomplete("enumeration path budget exceeded"));
                        }
                    }
                    let predecessors =
                        &grid.direction(consumption).buckets[vertex][bucket].predecessors;
                    let mut end = 0;
                    while end < predecessors.len() && predecessors[end].bucket.bucket >= min {
                        tick(&mut examined)?;
                        end += 1;
                    }
                    for p in predecessors[..end].iter().rev() {
                        tick(&mut examined)?;
                        pending.push((p.bucket.bucket, min.max(p.minimum)));
                    }
                }
            }
            if expired() {
                return Err(incomplete("enumeration concatenation time limit exceeded"));
            }
        }
        let generated = forward.arena.len() + backward.arena.len();
        Ok(Self {
            labels: forward,
            paths,
            completed: true,
            generated,
            pruning,
        })
    }
}
