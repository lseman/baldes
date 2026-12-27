//! Retain trial observations and predict branch quality from prior treatments.
use super::*;

impl History {
    pub(super) fn remember_proposal(&mut self, proposal: &Proposal, options: &ModelTreeOptions) {
        if !proposal.history_eligible || self.templates.contains_key(&proposal.history_key) {
            return;
        }
        let template = match &proposal.restriction {
            Restriction::Resource(template) => Some(HistoryTemplate::Resource(template.clone())),
            Restriction::Mapped(_)
                if proposal.origin == Some(ProducerFamily::PackingAssignment)
                    && options
                        .branching_registry()
                        .packing
                        .as_ref()
                        .is_some_and(|packing| packing.tie_key(&proposal.name).0 == 0) =>
            {
                Some(HistoryTemplate::PackingAssignment(proposal.name.clone()))
            }
            _ => None,
        };
        if let Some(template) = template {
            self.templates
                .insert(proposal.history_key.clone(), template);
        }
    }

    pub(in crate::master::model) fn record_committed<const D: usize>(
        &mut self,
        output: &mut Output<D>,
        incumbent: f64,
        reused: bool,
        tolerance: f64,
    ) -> Result<()> {
        let Some(origin) = output.snapshot.state.branch_history_origin.take() else {
            return Ok(());
        };
        let timed_out = output.master.status == cg::Status::TimeLimit;
        if reused || (output.master.iterations == 0 && !timed_out) || proven_infeasible(output) {
            return Ok(());
        }
        let artificial_zero = output.master.artificials.iter().all(|&column| {
            output
                .snapshot
                .master
                .values
                .get(column)
                .copied()
                .unwrap_or(0.)
                .abs()
                <= 1e-6
        });
        // Ordinary iteration-limited treatment records its finite penalized LP
        // in native history even while artificials remain. This is ranking
        // data only; completed infeasibility above still supplies no observation.
        let iteration_limited = output.master.status == cg::Status::IterationLimit;
        if !timed_out
            && !iteration_limited
            && (!artificial_zero || output.master.status != cg::Status::Optimal)
        {
            return Ok(());
        }
        let local_incumbent = if timed_out {
            incumbent
        } else {
            output
                .snapshot
                .integer_witness(tolerance)?
                .map_or(incumbent, |witness| incumbent.min(witness.0))
        };
        // Interrupted native treatment keeps its unavailable-LP sentinel even
        // after a partial LP iteration. CG's placeholder or partial penalty
        // objective remains unchanged and never becomes a history proof bound.
        let estimate = if timed_out {
            1e12
        } else {
            output.master.lp.min(1e12)
        };
        self.record_with_key(
            &origin.key,
            MappedBranchEvaluation {
                name: origin.name,
                depth: origin.depth,
                side: origin.side,
                stage: origin.stage,
                kind: MappedEvaluationKind::ExactPricing,
                parent: origin.parent,
                estimate,
                distance: origin.distance,
            },
            local_incumbent,
        );
        Ok(())
    }

    pub(super) fn retain_witness<const D: usize>(
        &mut self,
        node: &NodeSnapshot<D>,
        tolerance: f64,
        incumbent: f64,
    ) -> Result<()> {
        if let Some(witness) = node.integer_witness(tolerance)? {
            if witness.0 < incumbent
                && self
                    .incumbent
                    .as_ref()
                    .map_or(true, |best| witness.0 < best.0)
            {
                self.incumbent = Some(witness);
            }
        }
        Ok(())
    }

    pub(super) fn record_with_key(
        &mut self,
        key: &str,
        evaluation: MappedBranchEvaluation,
        incumbent: f64,
    ) {
        // A trial's original LP may already exceed its local incumbent. Its
        // pseudocost records only the improvement needed to close that gap,
        // with the usual numerical comparison band. Keep the raw LP estimate
        // in the diagnostic trace; neither value is a proof bound.
        let estimate = if exceeds(evaluation.estimate, incumbent) {
            incumbent
        } else {
            evaluation.estimate
        };
        let cost = (estimate - evaluation.parent) / evaluation.distance;
        if evaluation.parent.is_finite()
            && evaluation.estimate.is_finite()
            && !incumbent.is_nan()
            && incumbent != f64::NEG_INFINITY
            // Tolerant aggregate endpoints can put the stored fractional
            // scalar outside [0, 1]. Its signed finite cost still participates
            // in history; distance is not a feasibility or pruning test.
            && evaluation.distance.is_finite()
            && evaluation.distance != 0.
            && cost.is_finite()
        {
            let stat = &mut self
                .costs
                .entry(key.to_owned())
                .or_default()
                .entry(evaluation.stage)
                .or_default()[evaluation.side];
            stat.count += 1;
            stat.mean = ((stat.count - 1) as f64 * stat.mean + cost) / stat.count as f64;
            self.evaluations.push(evaluation);
        }
    }

    pub(super) fn prediction(&self, name: &str, value: f64, gap: f64) -> Option<(usize, f64)> {
        self.prediction_from_fraction(name, value - value.floor(), gap)
    }

    pub(super) fn prediction_from_fraction(
        &self,
        name: &str,
        fraction: f64,
        gap: f64,
    ) -> Option<(usize, f64)> {
        let (&stage, stats) = self
            .costs
            .get(name)?
            .iter()
            .rev()
            .find(|(_, s)| s.iter().any(|v| v.count > 0))?;
        let score =
            (stats[0].mean * fraction).min(gap) * (stats[1].mean * (1. - fraction)).min(gap);
        score.is_finite().then_some((stage, score))
    }
}

impl History {
    pub(super) fn refresh_proposals<const D: usize>(
        &self,
        output: &Output<D>,
        options: &ModelTreeOptions,
        proposals: &mut Vec<Proposal>,
    ) {
        if options.branching_registry().branching == NetworkBranchingPolicy::Phased
            && options.branching_registry().use_branching_history
            && options.branching_registry().strong_branching.is_some()
            && output.snapshot.state.node_depth > 0
        {
            let present: HashSet<_> = proposals.iter().map(|p| p.history_key.clone()).collect();
            for (key, template) in &self.templates {
                if present.contains(key) {
                    continue;
                }
                let refreshed = match template {
                    HistoryTemplate::Resource(template) => {
                        crate::master::model::tree_adapter::proposals::refresh_resource(
                            output,
                            template,
                            options.branching_registry().branch_priorities.resource,
                            options.tolerance,
                        )
                    }
                    HistoryTemplate::PackingAssignment(name) => options
                        .branching_registry()
                        .packing
                        .as_ref()
                        .and_then(|packing| packing.refresh(output, name, options.tolerance)),
                };
                if let Some(proposal) = refreshed {
                    // Unobserved retained generators are refreshed, but do not
                    // enter history admission until a treatment records a cost.
                    if self.costs.get(key).is_some_and(|stages| {
                        stages
                            .values()
                            .any(|sides| sides.iter().any(|stat| stat.count > 0))
                    }) {
                        proposals.push(proposal);
                    }
                }
            }
        }
    }
}
