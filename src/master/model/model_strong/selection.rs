//! Commit the chosen children with independent numerical and certified proof bounds.
use super::*;

impl<const D: usize> Selection<D> {
    pub fn fresh(children: Vec<NodeSnapshot<D>>) -> Self {
        let order = children
            .first()
            .and_then(|child| child.state.component_local_rows.first())
            .is_some_and(|row| row.lower && !row.sequence.bounds.is_empty())
            .then(|| (0..children.len()).collect());
        let evaluated = std::iter::repeat_with(|| None)
            .take(children.len())
            .collect();
        Self {
            children,
            evaluated,
            direction: None,
            order,
        }
    }

    pub fn reverse(&mut self) {
        self.children.reverse();
        self.evaluated.reverse();
    }

    pub fn admit(&mut self, default: NetworkBranchDirection) {
        if let Some(order) = self.order.take() {
            let mut children: Vec<_> = std::mem::take(&mut self.children)
                .into_iter()
                .map(Some)
                .collect();
            let mut evaluated = std::mem::take(&mut self.evaluated);
            for side in order {
                self.children
                    .push(children[side].take().expect("unique child order"));
                self.evaluated.push(evaluated[side].take());
            }
        } else if self.direction.unwrap_or(default) == NetworkBranchDirection::UpperFirst {
            self.reverse();
        }
    }
}

pub(super) fn commit<const D: usize>(
    candidates: Vec<Candidate<D>>,
    output: &Output<D>,
    options: &ModelTreeOptions,
    config: &strong::StrongBranchingOptions,
    parent: f64,
    priority_cutoff: f64,
) -> Result<Option<Selection<D>>> {
    for mut candidate in candidates.into_iter().filter(|c| c.usable) {
        if candidate.children.is_none() {
            match candidate.proposal.children(&output.snapshot) {
                Ok(children) => candidate.initialize_children(children, &output.snapshot),
                Err(_) if candidate.proposal.unsupported_resource() => continue,
                Err(error) => return Err(error),
            }
        }
        let mut children = candidate.children.take().unwrap();
        for (side, child) in children.iter_mut().enumerate() {
            let mut proofs = candidate.proof_bounds[side];
            if let Some(evaluated) = &mut candidate.evaluated[side] {
                evaluated.snapshot.state.mapped_subtree_size = candidate.subtree_size;
                evaluated.snapshot.state.mapped_subtree_priority = priority_cutoff;
                proofs.0 = proofs.0.max(evaluated.master.numerical_bound);
                proofs.1 = proofs.1.max(evaluated.master.certified_bound);
                *child = evaluated.snapshot.fork()?;
            } else {
                // Carry the setup and independently published proof channels,
                // without treating an unfinished output as a completed solve.
                // A heuristic/RMP objective can rank but cannot replace these.
                child.state.phase_one_infeasible = false;
                for oracle in &mut child.state.oracles {
                    oracle.solver.phases = output
                        .snapshot
                        .state
                        .oracles
                        .iter()
                        .find(|parent| parent.network.id == oracle.network.id)
                        .ok_or_else(|| invalid("missing parent trial pricing schedule"))?
                        .solver
                        .phases
                        .clone();
                }
            }
            // Forking an objective-fixed trial correctly restores the original
            // pricing domain and clears its domain-dependent warm state. The
            // independently published channels (including the inherited tree
            // floor) remain valid bounds for this original child disjunction.
            // Restore those channels after either completed or partial setup;
            // restricted/heuristic ranking estimates never enter this path.
            child.warm.bound_mode = output.snapshot.warm.bound_mode;
            child.warm.numerical_bound = proofs.0;
            child.warm.certified_bound = proofs.1;
            child.warm.bound = match child.warm.bound_mode {
                cg::BoundMode::Numerical => proofs.0,
                cg::BoundMode::Certified => proofs.1,
            };
            child.state.mapped_subtree_size = candidate.subtree_size;
            child.state.mapped_subtree_priority = priority_cutoff;
            // Completed exact trials are reused without another treatment.
            // Nonexact groups are committed at the stage after all configured
            // screens, even when earlier screens did not need to run.
            child.state.branch_history_origin =
                if candidate.proposal.history_eligible && candidate.evaluated[side].is_none() {
                    Some(BranchHistoryOrigin {
                        key: candidate.proposal.history_key.clone(),
                        name: candidate.proposal.name.clone(),
                        depth: output.snapshot.state.node_depth,
                        side,
                        stage: if candidate.last_exact == Some(false) {
                            config.phases.len() + 1
                        } else {
                            candidate.stages[side].max(1)
                        },
                        parent,
                        distance: candidate.proposal.distance(side),
                    })
                } else {
                    None
                };
        }
        let order = (children.len() > 2 || candidate.generator_order).then(|| {
            candidate
                .trial_order
                .take()
                .unwrap_or_else(|| (0..children.len()).collect())
        });
        return Ok(Some(Selection {
            children,
            evaluated: candidate.evaluated,
            order,
            // The committed group keeps the last phase's sorted vector.
            // Selection::admit applies this order to both canonical arrays.
            direction: candidate
                .trial_order
                .filter(|sides| sides.len() == 2)
                .map(|sides| {
                    if sides[0] == 1 {
                        NetworkBranchDirection::UpperFirst
                    } else {
                        NetworkBranchDirection::LowerFirst
                    }
                })
                .or_else(|| proposal_direction(&candidate.proposal, options)),
        }));
    }
    Ok(None)
}
