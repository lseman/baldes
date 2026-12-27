use super::*;

impl<const D: usize> LabelingEngine<D> {
    /// Keep the best reconstructible cost even when output filtering drops the route.
    pub(in crate::labeling::engine) fn collect_routes(
        &self,
        g: &Graph<D>,
        controls: &Controls,
        pool: RoutePool,
    ) -> Result<(f64, Vec<Route>)> {
        // The minimum is the first candidate that can be recorded.
        let mut minimum = None;
        let mut columns = vec![];
        for c in pool.into_sorted() {
            let Some(route) = self.reconstruct(g, c.value, c.cost)? else {
                continue;
            };
            minimum.get_or_insert(c.cost);
            if !controls.negative_only || c.cost < controls.zero_threshold - EPSILON {
                columns.push(route);
            }
        }
        Ok((minimum.unwrap_or(NO_ROUTE_COST), columns))
    }

    // Trace each half once. Forward labels carry the actual waiting schedule,
    // while suffix arcs already appear in travel order as we follow parents.
    fn trace_route(
        &self,
        pair: (Option<usize>, Option<usize>),
    ) -> Option<(Vec<usize>, Vec<&[f64]>)> {
        let mut arcs = Vec::new();
        let mut prefix = Vec::new();
        for (is_prefix, start) in [(true, pair.0), (false, pair.1)] {
            let Some(id) = start else { continue };
            let storage = self.storage(is_prefix || self.consumption_joins);
            let mut label = storage.labels.view(id);
            arcs.reserve(label.hops());
            if is_prefix {
                prefix.reserve(label.hops() + 1);
            }
            loop {
                if is_prefix {
                    prefix.push(label.resources());
                }
                if let Some(arc) = label.arc() {
                    arcs.push(if !is_prefix && self.consumption_joins {
                        self.reverse[arc]
                    } else {
                        arc
                    });
                }
                let Some(parent) = label.parent() else { break };
                label = storage.labels.view(parent);
                let id = label.bucket();
                let bucket = &storage.buckets[id.vertex][id.bucket];
                // Expanded labels must still be active or archived to record the path.
                if !bucket.active.contains(&parent) && !bucket.archived.contains(&parent) {
                    return None;
                }
            }
            if is_prefix {
                arcs.reverse();
                prefix.reverse();
            }
        }
        Some((arcs, prefix))
    }

    /// recordSolution; `None` when a predecessor is missing.
    pub(in crate::labeling::engine) fn reconstruct(
        &self,
        g: &Graph<D>,
        pair: (Option<usize>, Option<usize>),
        cost: f64,
    ) -> Result<Option<Route>> {
        let Some((arcs, prefix_states)) = self.trace_route(pair) else {
            return Ok(None);
        };
        let mut nodes = Vec::with_capacity(arcs.len() + 1);
        nodes.push(g.source as i32);
        let mut q = g.source_resources()?;
        let mut resource_profile = Vec::with_capacity(arcs.len() + 1);
        resource_profile.push(q[..g.resources.len()].to_vec());
        let mut original_cost = 0.;
        for (position, &index) in arcs.iter().enumerate() {
            let a = &g.arcs[index];
            if nodes.last().copied() != Some(a.tail as i32) {
                return Err(invalid("broken labeling predecessor chain"));
            }
            let extended = extend_resources(g, a, &q, true)
                .ok_or_else(|| incomplete(RESOURCE_REPLAY_MISMATCH))?;
            // Forward labels retain waiting imposed by jump arcs. Replaying
            // their arcs at earliest arrival would collapse distinct schedules.
            // Continue the backward suffix from the actual forward state.
            q = prefix_states.get(position + 1).map_or(extended, |state| {
                crate::graph::ResourceValues::from_slice(state)
            });
            resource_profile.push(q[..g.resources.len()].to_vec());
            nodes.push(a.head as i32);
            original_cost += a.cost;
        }
        if nodes.last().copied() != Some(g.sink as i32) {
            return Err(invalid("labeling predecessor chain does not reach sink"));
        }
        let retained = if !self.consumption_joins {
            if let Some(kernel) = g
                .coupled_kernel()
                .filter(|kernel| kernel.machine_paired_join_complete())
            {
                use crate::graph::coupled::descriptor::{FrontierBudget, FrontierOutcome};
                let forward_label = pair.0.map(|id| self.forward.labels.view(id));
                let backward_label = pair.1.map(|id| self.backward.labels.view(id));
                let forward_root = pair.0.is_none().then(|| kernel.root(true));
                let backward_root = pair.1.is_none().then(|| kernel.root(false));
                let forward = forward_label
                    .as_ref()
                    .and_then(|label| label.coupled_state())
                    .or(forward_root.as_deref())
                    .ok_or_else(|| incomplete(RESOURCE_REPLAY_MISMATCH))?;
                let backward = backward_label
                    .as_ref()
                    .and_then(|label| label.coupled_state())
                    .or(backward_root.as_deref())
                    .ok_or_else(|| incomplete(RESOURCE_REPLAY_MISMATCH))?;
                let resource = kernel
                    .retained_paired_machine_resource()
                    .ok_or_else(|| incomplete(RESOURCE_REPLAY_MISMATCH))?;
                let selection = match kernel.paired_machine_resource_join(
                    resource,
                    forward,
                    backward,
                    FrontierBudget::default(),
                ) {
                    FrontierOutcome::Complete(value) => value,
                    FrontierOutcome::Empty => return Err(incomplete(RESOURCE_REPLAY_MISMATCH)),
                    FrontierOutcome::Unknown(reason) => {
                        return Err(incomplete(format!(
                            "paired retained join unavailable: {reason:?}"
                        )))
                    }
                };
                let recorded = if selection.dependent.is_some() {
                    match g.reconstruct_paired_machine_join_for_path(
                        resource,
                        forward,
                        backward,
                        &arcs,
                        0,
                        FrontierBudget::default(),
                    ) {
                        FrontierOutcome::Complete(value) => Some(value),
                        FrontierOutcome::Empty => return Err(incomplete(RESOURCE_REPLAY_MISMATCH)),
                        FrontierOutcome::Unknown(reason) => {
                            return Err(incomplete(format!(
                                "paired retained recorder unavailable: {reason:?}"
                            )))
                        }
                    }
                } else {
                    None
                };
                let dependent = recorded
                    .as_ref()
                    .map(|recorded| {
                        recorded.path.dependent.last().copied().ok_or_else(|| {
                            incomplete("paired retained recorder has no terminal value")
                        })
                    })
                    .transpose()?;
                let coupled = dependent
                    .map(|value| kernel.recorded_paired_original_objective(value))
                    .transpose()?
                    .unwrap_or(0.);
                let left = forward
                    .scalar_original_cost()
                    .ok_or_else(|| incomplete(RESOURCE_REPLAY_MISMATCH))?;
                let right = backward
                    .scalar_original_cost()
                    .ok_or_else(|| incomplete(RESOURCE_REPLAY_MISMATCH))?;
                if let (Some(slot), Some(recorded)) =
                    (kernel.bound_paired_base_resource(g), recorded.as_ref())
                {
                    if recorded.path.base.len() != resource_profile.len() {
                        return Err(incomplete(
                            "paired retained recorder profile length mismatch",
                        ));
                    }
                    for (profile, &base) in resource_profile.iter_mut().zip(&recorded.path.base) {
                        profile[slot] = base;
                    }
                    q[slot] = *recorded.path.base.last().unwrap();
                }
                Some((
                    (left + right) + coupled,
                    dependent
                        .map(|value| vec![(resource, value)])
                        .unwrap_or_default(),
                ))
            } else {
                None
            }
        } else {
            None
        };
        let paired_values = if let Some((retained_cost, values)) = retained {
            original_cost = retained_cost;
            values
        } else {
            original_cost += g
                .coupled_route_cost(&arcs)?
                .ok_or_else(|| incomplete(RESOURCE_REPLAY_MISMATCH))?;
            if g.coupled_kernel()
                .is_some_and(|kernel| kernel.uses_zero_paired_inspection_cost())
            {
                Vec::new()
            } else {
                g.coupled_paired_values(&arcs)?
            }
        };
        if !original_cost.is_finite() {
            return Err(incomplete("reconstructed route objective is nonfinite"));
        }
        Ok(Some(Route {
            coupled_values: paired_values,
            nodes,
            arcs: arcs.into_iter().map(|i| g.arcs[i].id).collect(),
            cost,
            original_cost,
            resources: q[..g.resources.len()].to_vec(),
            resource_profile,
        }))
    }
}
