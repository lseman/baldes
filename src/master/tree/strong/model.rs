//! Isolated phased evaluation of registered original-variable generators.
//! Values and signed history predict candidate quality; none are proof bounds.
use super::*;
use crate::master::tree::strong;

#[path = "model/admission.rs"]
mod admission;
#[path = "model/history.rs"]
mod history;
#[path = "model/ordering.rs"]
mod ordering;
#[path = "model/proposal.rs"]
mod proposal;
#[path = "model/selection.rs"]
mod selection;

use admission::*;
use ordering::*;
#[cfg(test)]
use proposal::family_direction;
pub(super) use proposal::mapped_proposals;
use proposal::proposal_direction;

/// Original-domain phase-one proof, also required by ordinary tree closure.
pub(super) fn proven_infeasible<const D: usize>(output: &Output<D>) -> bool {
    output.master.status == cg::Status::Infeasible
        && (output.snapshot.state.phase_one_infeasible
            || output.master.feasibility.iter().any(|r| {
                r.certified_infeasible
                    || (output.master.bound_mode == cg::BoundMode::Numerical
                        && r.status == cg::FeasibilityStatus::Infeasible)
            }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MappedEvaluationKind {
    RestrictedMaster,
    HeuristicPricing,
    ExactPricing,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct MappedBranchEvaluation {
    pub name: String,
    pub depth: usize,
    pub side: usize,
    /// Treatment stage, including ordinary treatment after screening.
    pub stage: usize,
    /// Treatment kind; this does not imply convergence or a reusable result.
    pub kind: MappedEvaluationKind,
    pub parent: f64,
    /// Raw trial LP ranking value. Pseudocost means separately cap this value
    /// at the child's incumbent with numerical slack; neither is a proof bound.
    pub estimate: f64,
    pub distance: f64,
}

#[derive(Clone, Copy, Default)]
struct RunningCost {
    count: usize,
    mean: f64,
}

type IntegerWitness = (f64, Vec<FixedRoute>, Vec<(i32, f64)>);

/// Original branch identity carried to an ordinary child treatment.
#[derive(Clone, Debug)]
pub(super) struct BranchHistoryOrigin {
    key: String,
    name: String,
    depth: usize,
    side: usize,
    stage: usize,
    parent: f64,
    distance: f64,
}

#[derive(Default)]
pub(super) struct History {
    pub column_pool: column_pool::Pool,
    pub incidence_history: Option<crate::cuts::IncidenceCutSeparator>,
    pub evaluations: Vec<MappedBranchEvaluation>,
    pub trials: usize,
    /// Native processed-node work excludes restricted/heuristic screens.
    pub processed_trials: usize,
    pub ranked: usize,
    pub pricing_calls: usize,
    pub iterations: usize,
    pub oracle_calls: BTreeMap<i32, usize>,
    pub completed_estimate: Option<f64>,
    // Original-domain feasible solutions survive trial isolation; numerical
    // trial objectives and warm bounds remain ranking data only.
    pub incumbent: Option<IntegerWitness>,
    templates: BTreeMap<String, HistoryTemplate>,
    costs: BTreeMap<String, BTreeMap<usize, [RunningCost; 2]>>,
}

enum HistoryTemplate {
    Resource(ResourceGroupCandidate),
    PackingAssignment(String),
}

/// Lightweight original-domain restriction; full masters are forked only after
/// native priority/quota admission, never for the entire physical-arc registry.
pub(super) enum Restriction {
    Component(ComponentClassBranching),
    GeneratedComponent {
        class: ComponentClassBranching,
        ordinal: usize,
    },
    Mapped(MappedBranchVariable),
    Aggregate {
        variable: MappedBranchVariable,
        fixed_activity: f64,
    },
    Resource(ResourceGroupCandidate),
    Assignment {
        shared_row: usize,
        network: i32,
    },
    Master {
        id: i32,
    },
    Multiplicity {
        network: i32,
    },
    PathCount {
        network: i32,
    },
    Activity {
        network: i32,
        arcs: Vec<(i32, f64)>,
    },
    /// Apart (lower) and together (upper) packing-set children.
    RyanFoster {
        members: Vec<super::RyanFosterMember>,
    },
    ArcSetRyanFoster {
        members: Vec<super::ryan_foster::ArcSetMember>,
    },
}

pub(super) struct Proposal {
    pub name: String,
    pub history_key: String,
    pub priority: f64,
    pub value: f64,
    pub restriction: Restriction,
    pub history_eligible: bool,
    pub fresh: bool,
    pub origin: Option<ProducerFamily>,
    pub component_admission: Option<Box<ComponentAdmission>>,
}
struct Candidate<const D: usize> {
    proposal: Proposal,
    children: Option<Vec<NodeSnapshot<D>>>,
    usable: bool,
    score: f64,
    stages: Vec<usize>,
    last_exact: Option<bool>,
    order: usize,
    first_child_order: Option<usize>,
    trial_order: Option<Vec<usize>>,
    generator_order: bool,
    subtree_size: f64,
    evaluated: Vec<Option<Output<D>>>,
    estimates: Vec<f64>,
    // Bounds published by the exact-pricing driver, independently of whether
    // that trial completed. Restricted/heuristic LP estimates never enter.
    proof_bounds: Vec<(f64, f64)>,
}

impl<const D: usize> Candidate<D> {
    fn initialize_children(&mut self, children: Vec<NodeSnapshot<D>>, parent: &NodeSnapshot<D>) {
        let count = children.len();
        self.generator_order = children
            .first()
            .and_then(|child| child.state.component_local_rows.first())
            .is_some_and(|row| row.lower && !row.sequence.bounds.is_empty());
        self.stages = vec![0; count];
        self.evaluated = std::iter::repeat_with(|| None).take(count).collect();
        self.estimates = vec![1e12; count];
        self.proof_bounds = vec![(parent.warm.numerical_bound, parent.warm.certified_bound); count];
        self.children = Some(children);
    }
}

pub(super) struct Selection<const D: usize> {
    pub children: Vec<NodeSnapshot<D>>,
    pub evaluated: Vec<Option<Output<D>>>,
    pub direction: Option<NetworkBranchDirection>,
    order: Option<Vec<usize>>,
}

pub(super) fn validate(options: &crate::master::tree::StrongBranchingOptions) -> Result<()> {
    if options.phases.is_empty()
        || !options.partial_score_conservativeness.is_finite()
        || options.partial_score_conservativeness <= 0.
        || options.phases.iter().any(|phase| {
            !phase.subtree_ratio.is_finite()
                || phase.subtree_ratio < 0.
                || (!phase.restricted_master_only && phase.max_iterations == 0)
                || phase.min_cut_rounds > phase.max_cut_rounds
                || (phase.is_exact()
                    && (phase.restricted_master_only || phase.pricing_phase_floor != 0))
        })
    {
        return Err(invalid(
            "mapped strong branching requires valid nonempty phases",
        ));
    }
    Ok(())
}

#[cfg(test)]
use super::family_registration::registered_proposals;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProducerFamily {
    PackingAssignment,
    PackingResource,
    PackingRyanFoster,
    ComponentGenerator(usize),
    Cluster(usize),
    ComponentClass(usize),
    PathsPerNetwork(usize),
}

pub(super) struct ComponentAdmission {
    pub publication: std::sync::Arc<component::ComponentPublication>,
    pub raw_index: usize,
    pub native_order: Option<usize>,
    pub legacy_order: Option<usize>,
}

pub(super) fn choose_proposals<const D: usize>(
    output: &Output<D>,
    options: &ModelTreeOptions,
    history: &mut History,
    incumbent: f64,
    deadline: Instant,
    mut proposals: Vec<Proposal>,
) -> Result<Option<Selection<D>>> {
    if options.threads == 1 && history.incidence_history.is_none() {
        history.incidence_history = output.snapshot.incidence_separator_history();
    }
    let declaration = super::family_registration::registration_order(options)?;
    let resolved_families = if let Some(config) = &options.branching_registry().strong_branching {
        let mut scope_budget = fresh_budget(output, config, history);
        let priorities = fresh_priorities(&proposals, options);
        let mut resolved = true;
        let mut interrupted = false;
        strong::fresh_family_batches(
            scope_budget.quota,
            &priorities,
            Some(&mut scope_budget),
            |priority, quota| {
                if prepare_component_priority(&mut proposals, priority, quota, deadline).is_none() {
                    interrupted = true;
                    return vec![];
                }
                match registered_family_batches(&proposals, options, &declaration, priority) {
                    Some(families) => families,
                    None => {
                        resolved = false;
                        vec![]
                    }
                }
            },
        );
        if interrupted {
            return Ok(None);
        }
        resolved
    } else {
        false
    };
    select_component_view(&mut proposals, resolved_families, &declaration, options);
    history.refresh_proposals(output, options, &mut proposals);
    if proposals
        .iter()
        .any(|p| !p.priority.is_finite() || !p.value.is_finite())
    {
        return Err(invalid("invalid network branch proposal"));
    }
    let proposals = ranked_proposals(proposals, options, output);
    let Some(config) = &options.branching_registry().strong_branching else {
        for proposal in proposals {
            match proposal.children(&output.snapshot) {
                Ok(children) => {
                    let mut selection = Selection::fresh(children);
                    selection.direction = proposal_direction(&proposal, options);
                    return Ok(Some(selection));
                }
                Err(_) if proposal.unsupported_resource() => continue,
                Err(error) => return Err(error),
            }
        }
        return Ok(None);
    };
    if config
        .phases
        .iter()
        .any(|phase| phase.is_exact() && options.node.cg.min_cut_rounds > phase.max_cut_rounds)
    {
        return Err(invalid("exact strong phase cut-round limits"));
    }
    // Native scoring receives the ordinary LP dual channel, independently
    // of the selected certificate used for pruning and publication.
    let parent = super::tree_adapter::queue_bound(output.master.numerical_bound);
    if !options.scoring_gap_tolerance.is_finite() || options.scoring_gap_tolerance < 0. {
        return Err(invalid("scoring gap tolerance"));
    }
    // Generic MP objectives use native's continuous minimization tag. Its
    // scoring cutoff is half an absolute-gap tolerance below the incumbent.
    let cutoff = (incumbent - options.scoring_gap_tolerance * 0.5).min(1e12);
    let gap = cutoff - parent;
    let inherited_size = history
        .completed_estimate
        .unwrap_or(output.snapshot.state.mapped_subtree_size);
    let Admission {
        mut candidates,
        budget,
        priority_cutoff,
    } = admit(
        proposals,
        output,
        options,
        history,
        config,
        resolved_families.then_some(declaration.as_ref()),
        gap,
    );
    let end = deadline.min(
        Instant::now()
            .checked_add(config.time_limit)
            .unwrap_or(deadline),
    );
    let mut best_size: f64 = 1e12;
    let mut best_score = -1e12;
    let mut parent_columns_absorbed = false;
    let mut next_child_order = 0;
    // A partial group's score is optimistic only under the no-cut-family
    // policy. Feasibility/recourse separators also keep this optimization off.
    let partial_scores_comparable = !options.node.separation.is_active();
    for (phase_index, phase) in config.phases.iter().enumerate() {
        candidates.truncate(phase.candidates);
        if candidates.is_empty() || Instant::now() >= end {
            break;
        }
        let exact = phase.is_exact();
        let next_quota = config
            .phases
            .get(phase_index + 1)
            .filter(|next| next.candidates > 0)
            .map_or(1, |next| next.candidates);
        if !exact && candidates.len() <= next_quota {
            continue;
        }
        let mut evaluated = 0;
        let mut processed_prefix = 0;
        let mut phase_best_score = None;
        let mut stop_phase = false;
        for (candidate_index, candidate) in candidates.iter_mut().enumerate() {
            if stop_phase {
                break;
            }
            if !budget.permits(evaluated, phase.subtree_ratio, best_size) {
                break;
            }
            if Instant::now() >= end {
                break;
            }
            if candidate.children.is_none() {
                match candidate.proposal.children(&output.snapshot) {
                    Ok(children) => {
                        candidate.first_child_order = Some(next_child_order);
                        next_child_order += children.len();
                        candidate.initialize_children(children, &output.snapshot);
                    }
                    Err(_) if candidate.proposal.unsupported_resource() => {
                        candidate.usable = false;
                        candidate.score = f64::NEG_INFINITY;
                        continue;
                    }
                    Err(error) => return Err(error),
                }
            }
            processed_prefix = candidate_index + 1;
            candidate.last_exact = Some(exact);
            evaluated += 1;
            let mut estimates = std::mem::take(&mut candidate.estimates);
            // Native generator direction applies to trial construction too,
            // not just final frontier insertion. Canonical side indices stay
            // tied to lower/upper history distances and proof bounds.
            let direction = proposal_direction(&candidate.proposal, options).unwrap_or_else(|| {
                if options.branching_registry().branching == NetworkBranchingPolicy::Phased
                    || matches!(
                        candidate.proposal.restriction,
                        Restriction::Multiplicity { .. }
                    )
                {
                    NetworkBranchDirection::UpperFirst
                } else {
                    NetworkBranchDirection::LowerFirst
                }
            });
            let sides = trial_sides(
                candidate.trial_order.take().unwrap_or_else(|| {
                    if estimates.len() == 2 && !candidate.generator_order {
                        direction.sides().into()
                    } else {
                        (0..estimates.len()).collect()
                    }
                }),
                &estimates,
                !phase.restricted_master_only,
            );
            candidate.trial_order = Some(sides.clone());
            // Pricing phases revisit the strongest preceding LP estimate
            // first; ties preserve the group's generator order. Canonical
            // indices still identify lower/upper proof and history channels.
            // Native admits a candidate's whole child group. An elapsed
            // deadline leaves the sibling a zero-budget attempt, rather than
            // removing it from trial accounting or branch evaluation.
            let mut abandoned = false;
            for (processed, side) in sides.iter().copied().enumerate() {
                // Completed exact trials keep their proofs and observations.
                // Later phases must not treat an already conquered child again;
                // a solved but still open relaxation remains eligible.
                let current_incumbent = history
                    .incumbent
                    .as_ref()
                    .map_or(incumbent, |witness| incumbent.min(witness.0));
                if candidate.evaluated[side].as_ref().is_some_and(|result| {
                    proven_infeasible(result)
                        || current_incumbent.is_finite()
                            && options.closes(
                                result.master.bound.max(result.snapshot.tree_bound()),
                                current_incumbent,
                            )
                }) {
                    continue;
                }
                if exact && phase.tree_depth_score && partial_scores_comparable {
                    if let Some(best) = phase_best_score {
                        let binary;
                        let multiway;
                        let ordered: &[f64] = if sides.len() == 2 {
                            binary = [estimates[sides[0]], estimates[sides[1]]];
                            &binary
                        } else {
                            multiway = sides
                                .iter()
                                .map(|&side| estimates[side])
                                .collect::<Vec<_>>();
                            &multiway
                        };
                        if partial_group_cannot_improve(
                            parent,
                            cutoff,
                            ordered,
                            processed,
                            config.partial_score_conservativeness,
                            best,
                        ) {
                            abandoned = true;
                            break;
                        }
                    }
                }
                let mut child = candidate.children.as_ref().unwrap()[side].fork()?;
                if options.share_inactive_columns {
                    // The parent is unchanged throughout candidate evaluation;
                    // the shared pool only grows as trial columns are added.
                    if !parent_columns_absorbed {
                        history.column_pool.absorb(&output.snapshot);
                        parent_columns_absorbed = true;
                    }
                    history.column_pool.seed(&mut child, end)?;
                }
                child.state.node_depth = output.snapshot.state.node_depth.saturating_add(1);
                child.prepare_evaluation()?;
                candidate.stages[side] += 1;
                history.trials += 1;
                history.processed_trials += usize::from(exact);
                let remaining = end
                    .saturating_duration_since(Instant::now())
                    .min(config.trial_time_limit);
                let observation = if phase.restricted_master_only {
                    // This model includes original/artificial columns but no
                    // private proximal auxiliaries. Its objective ranks only.
                    let (solved, objective) = child
                        .master
                        .solve_limited_with_objective(i32::MAX as usize, remaining)?;
                    let observation = if let Some(objective) = objective {
                        if solved == crate::master::clp::ClpSolveOutcome::Optimal {
                            history.retain_witness(&child, options.tolerance, incumbent)?;
                        }
                        estimates[side] = objective.min(1e12);
                        Some(MappedEvaluationKind::RestrictedMaster)
                    } else if solved == crate::master::clp::ClpSolveOutcome::Stopped {
                        // No fresh optimal LP value: preserve the unavailable-LP
                        // sentinel, including a zero-budget sibling attempt.
                        estimates[side] = 1e12;
                        Some(MappedEvaluationKind::RestrictedMaster)
                    } else {
                        None
                    };
                    candidate.children.as_mut().unwrap()[side] = child;
                    observation
                } else {
                    let mut node = options.node.clone();
                    let current_incumbent = history
                        .incumbent
                        .as_ref()
                        .map_or(incumbent, |witness| incumbent.min(witness.0));
                    configure_trial_options(&mut node, phase, current_incumbent);
                    node.search_inactive_columns |= options.share_inactive_columns;
                    node.cg.time_limit = remaining;
                    // Install all caller controls before trimming the private
                    // schedule; no solve-time selector may restore phase zero.
                    for oracle in &mut child.state.oracles {
                        // A surviving workspace may retain the preceding
                        // heuristic slice. Restore its original full schedule
                        // before applying this phase's private floor.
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
                        for (name, value) in &node.pricing_options {
                            oracle.solver.set_option(name, *value)?;
                        }
                        let last = oracle.solver.phases.len().checked_sub(1).ok_or_else(|| {
                            invalid("mapped strong branching requires a pricing schedule")
                        })?;
                        // A restriction beyond the available stages keeps the
                        // last stage, matching native phase preparation.
                        let floor = phase.pricing_phase_floor.min(last);
                        oracle.solver.phases = oracle.solver.phases[floor..].to_vec();
                    }
                    node.pricing_options.clear();
                    // The deadline inside the node bounds each labeling call.
                    child.state.deadline = Instant::now()
                        .checked_add(remaining)
                        .unwrap_or(end)
                        .min(end);
                    if options.threads == 1 {
                        if let Some(incidence) = &history.incidence_history {
                            child.set_incidence_separator_history(incidence);
                        }
                    }
                    match child.solve_forked_until(node, end) {
                        Ok(result) => {
                            if options.threads == 1 {
                                if let Some(incidence) =
                                    result.snapshot.incidence_separator_history()
                                {
                                    history.incidence_history = Some(incidence);
                                }
                            }
                            if options.share_inactive_columns {
                                history.column_pool.absorb(&result.snapshot);
                            }
                            let timed_out = result.master.status == cg::Status::TimeLimit;
                            if !timed_out {
                                history.retain_witness(
                                    &result.snapshot,
                                    options.tolerance,
                                    incumbent,
                                )?;
                            }
                            history.pricing_calls += result.master.pricing_calls;
                            history.iterations += result.master.iterations;
                            for &(id, calls) in &result.oracle_calls {
                                *history.oracle_calls.entry(id).or_default() += calls;
                            }
                            // As in the recovered routing policy, an incomplete
                            // original LP value can rank a trial; it is never a
                            // child bound. Treatment history is independent of
                            // whether the completed output can be reused.
                            // No LP was attempted in a zero-budget sibling;
                            // CG's default zero objective is not an estimate.
                            let artificial_zero = result.master.artificials.iter().all(|&c| {
                                result
                                    .snapshot
                                    .master
                                    .values
                                    .get(c)
                                    .copied()
                                    .unwrap_or(0.)
                                    .abs()
                                    <= 1e-6
                            });
                            if timed_out {
                                // Native leaves its unavailable-LP sentinel on
                                // timeout, even after a partial LP or before
                                // a zero-budget sibling enters the backend.
                                estimates[side] = 1e12;
                            } else if result.master.iterations > 0 {
                                // An unresolved artificial solution uses the
                                // reference's ranking sentinel, except that an
                                // iteration-limited evaluation retains its
                                // finite penalized LP as native history does.
                                estimates[side] = if artificial_zero
                                    || result.master.status == cg::Status::IterationLimit
                                {
                                    result.master.lp.min(1e12)
                                } else {
                                    1e12
                                };
                            }
                            // Native history retains the finite ranking sentinel
                            // for completed infeasible trials and attempted
                            // heuristic screens with unresolved artificials.
                            // It remains ranking data, never a child proof bound.
                            let completed_exact = exact
                                && artificial_zero
                                && result.master.status == cg::Status::Optimal;
                            let observation = if exact && proven_infeasible(&result) {
                                estimates[side] = 1e12;
                                Some(MappedEvaluationKind::ExactPricing)
                            } else if (timed_out || result.master.iterations > 0)
                                && estimates[side].is_finite()
                                && (!exact
                                    || timed_out
                                    || result.master.status == cg::Status::IterationLimit)
                            {
                                Some(if exact {
                                    MappedEvaluationKind::ExactPricing
                                } else {
                                    MappedEvaluationKind::HeuristicPricing
                                })
                            } else if artificial_zero
                                && estimates[side].is_finite()
                                && exact
                                && result.master.status == cg::Status::Optimal
                            {
                                Some(MappedEvaluationKind::ExactPricing)
                            } else {
                                None
                            };
                            if exact && !proven_infeasible(&result) {
                                // CG publishes each channel only from its own
                                // completed pricing/proof passes. An iteration
                                // limit does not invalidate those earlier bounds.
                                let bounds = &mut candidate.proof_bounds[side];
                                bounds.0 = bounds.0.max(result.master.numerical_bound);
                                bounds.1 = bounds.1.max(result.master.certified_bound);
                            }
                            if (completed_exact
                                && observation == Some(MappedEvaluationKind::ExactPricing))
                                || exact && proven_infeasible(&result)
                                || exact
                                    && result.master.status == cg::Status::Optimal
                                    && result.master.pruned_by_bound
                                    && result.master.bound.is_finite()
                            {
                                if phase_index + 1 < config.phases.len() {
                                    candidate.children.as_mut().unwrap()[side] =
                                        result.snapshot.fork()?;
                                }
                                // Reuse the solved original model and its selected
                                // bound channel, never the ranking estimate above.
                                candidate.evaluated[side] = Some(result);
                            } else {
                                // Selected children retain their setup even if
                                // the last phase stops before exact completion.
                                candidate.children.as_mut().unwrap()[side] = result.snapshot;
                            }
                            observation
                        }
                        Err(error)
                            if error.message.contains("time limit")
                                || error.message.contains("label limit") =>
                        {
                            None
                        }
                        Err(error) => return Err(error),
                    }
                };
                if let Some(kind) = observation {
                    let evaluation = MappedBranchEvaluation {
                        name: candidate.proposal.name.clone(),
                        depth: output.snapshot.state.node_depth,
                        side,
                        stage: candidate.stages[side],
                        kind,
                        parent,
                        estimate: estimates[side],
                        distance: candidate.proposal.distance(side),
                    };
                    if candidate.proposal.history_eligible {
                        // A witness discovered in this child tightens its
                        // history cap immediately. The pass's scoring cutoff
                        // remains the separate fixed entry value above.
                        let history_incumbent = history
                            .incumbent
                            .as_ref()
                            .map_or(incumbent, |witness| incumbent.min(witness.0));
                        history.record_with_key(
                            &candidate.proposal.history_key,
                            evaluation,
                            history_incumbent,
                        );
                    } else {
                        // History-ineligible trials are traced but, as in native,
                        // never enter the pseudocost statistics.
                        history.evaluations.push(evaluation);
                    }
                }
            }
            if abandoned {
                candidate.estimates = estimates;
                // This discards a ranking candidate, never one of the committed
                // search nodes or any proof bound from its disjunction.
                candidate.usable = false;
                candidate.score = f64::NEG_INFINITY;
                continue;
            }
            // Trial witnesses are published only after this pass returns,
            // as in native; a child's local primal value is not the parent's
            // shared cutoff for this pass.
            let (score, subtree_size) = if phase.tree_depth_score {
                strong::tree_depth_metrics(parent, cutoff, &estimates, 1.)
            } else {
                (strong::product_score(parent, cutoff, &estimates), 1e12)
            };
            candidate.estimates = estimates;
            candidate.score = score;
            if phase.tree_depth_score && exact {
                candidate.subtree_size = if subtree_size.is_finite() && subtree_size >= 0. {
                    subtree_size.min(1e12)
                } else {
                    1e12
                };
                if exceeds(candidate.score, best_score) {
                    best_score = candidate.score;
                    best_size = candidate.subtree_size;
                }
            }
            if exact && phase.tree_depth_score {
                if phase_best_score.is_none_or(|best| exceeds(candidate.score, best)) {
                    phase_best_score = Some(candidate.score);
                }
                if config.stop_after_improved_subtree
                    && exceeds(1e12, inherited_size)
                    && exceeds(inherited_size, candidate.subtree_size)
                {
                    stop_phase = true;
                }
            }
        }
        retain_trial_prefix(&mut candidates, processed_prefix, |c| c.usable);
        if phase.tree_depth_score {
            let mut indices: Vec<_> = (0..candidates.len()).collect();
            crate::cuts::shared::stdsort::stable_sort(&mut indices, |&a, &b| {
                strong::tree_depth_score_less(
                    (
                        candidates[a].score,
                        candidates[a].first_child_order.unwrap_or(usize::MAX),
                    ),
                    (
                        candidates[b].score,
                        candidates[b].first_child_order.unwrap_or(usize::MAX),
                    ),
                )
            });
            let mut slots: Vec<_> = candidates.into_iter().map(Some).collect();
            candidates = indices
                .into_iter()
                .map(|index| slots[index].take().unwrap())
                .collect();
        } else {
            candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.order.cmp(&b.order)));
        }
        if evaluated > 0 && !phase.tree_depth_score {
            strong::retain_distinct_trials(&mut candidates, |c| (c.score, c.estimates.clone()));
        }
    }
    selection::commit(candidates, output, options, config, parent, priority_cutoff)
}

fn exceeds(a: f64, b: f64) -> bool {
    a - (1e-6 + a.abs().max(b.abs()) * 1e-10) > b
}

/// Preserve group order at the numerical tie band. Only pricing phases
/// reorder children; the restricted-master screen follows generator order.
fn trial_sides<S: AsMut<[usize]>>(mut sides: S, estimates: impl AsRef<[f64]>, pricing: bool) -> S {
    if pricing {
        let estimates = estimates.as_ref();
        let order = sides.as_mut();
        if order.len() == 2 {
            if exceeds(estimates[order[1]], estimates[order[0]]) {
                order.swap(0, 1);
            }
        } else {
            crate::cuts::shared::stdsort::stable_sort(order, |a, b| {
                exceeds(estimates[*a], estimates[*b])
            });
        }
    }
    sides
}

fn configure_trial_options(node: &mut Options, phase: &strong::StrongPhase, incumbent: f64) {
    node.integer_primal_termination = phase.is_exact();
    node.objective_cutoff = incumbent.is_finite().then_some(incumbent);
    node.fixing_upper_bound = incumbent.is_finite().then_some(incumbent);
    node.reduced_cost_fixing &= phase.reduced_cost_fixing;
    if !node.reduced_cost_fixing {
        node.fixing_upper_bound = None;
        node.gap_enumeration = false;
        node.gap_mip = None;
    }
    if !phase.reduced_cost_fixing {
        node.enumeration = None;
    }
    // Exact treatment retains the ordinary node's minimum cut-round policy;
    // nonexact screens use the phase-specific minimum instead.
    if !phase.is_exact() {
        node.cg.min_cut_rounds = phase.min_cut_rounds;
        node.separation.rank_one.min_rounds_before_stop_by_sp = phase.min_cut_rounds;
    }
    node.cg.max_cut_rounds = phase.max_cut_rounds;
    node.cg.max_iterations = phase.max_iterations;
}

fn partial_group_cannot_improve(
    parent: f64,
    cutoff: f64,
    estimates: impl AsRef<[f64]>,
    processed: usize,
    conservativeness: f64,
    best: f64,
) -> bool {
    exceeds(best, -1e12)
        && !exceeds(
            strong::partial_tree_depth_score(
                parent,
                cutoff,
                estimates,
                processed,
                conservativeness,
            ),
            best,
        )
}

fn retain_trial_prefix<T>(
    candidates: &mut Vec<T>,
    processed_prefix: usize,
    usable: impl FnMut(&T) -> bool,
) {
    if processed_prefix > 0 {
        // Truncate before removing rejected groups: a discarded trial must
        // never move an unvisited successor inside the evaluated prefix.
        candidates.truncate(processed_prefix);
    }
    candidates.retain(usable);
}

#[cfg(test)]
#[path = "../../../../tests/unit/master/tree/strong/model_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../../tests/unit/master/tree/strong/count_ordering_tests.rs"]
mod count_ordering_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/master/tree/strong/family_allocation_model_tests.rs"]
mod family_allocation_model_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/master/tree/strong/proposal_provenance_tests.rs"]
mod proposal_provenance_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/master/tree/strong/component_history_tests.rs"]
mod component_history_tests;
