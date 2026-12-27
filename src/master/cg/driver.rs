use super::bounds::publish_retained_objective;
use super::controller::apply_column_cap;
use super::*;

mod accuracy;
mod checkpoint;
mod cut_round;
mod initialization;
mod insertion;
mod phase_walk;
mod recovery;
mod remap;

use accuracy::{Convergence, IpmAccuracy};
use initialization::{InheritedBounds, MasterState};
use phase_walk::PhaseWalk;

/// Search progress can restart independently of the columns retained in the LP.
struct PricingState {
    inherited: InheritedBounds,
    convergence: Convergence,
    smoothing: DualPriceSmoothing,
    proximal_state: crate::master::stabilization::proximal::ProximalState,
    phase_walk: PhaseWalk,
    feasibility_attempted: bool,
}

/// Generic column generation loop that works with any `LpMaster` backend.
pub fn optimize<M: LpMaster, P: FnMut(usize, &[f64]) -> Result<Answer>, C: Controller<M>>(
    master: &mut M,
    supplied: &[Phase],
    price: P,
    controller: &mut C,
    options: Options,
) -> Result<Output> {
    optimize_with_log_context(master, supplied, price, controller, options, None)
}

pub(crate) fn optimize_with_log_context<
    M: LpMaster,
    P: FnMut(usize, &[f64]) -> Result<Answer>,
    C: Controller<M>,
>(
    master: &mut M,
    supplied: &[Phase],
    price: P,
    controller: &mut C,
    options: Options,
    log_context: Option<&str>,
) -> Result<Output> {
    if options.log_interval == Some(0) {
        return Err(invalid("CG log interval must be positive"));
    }
    let logging = options.log_interval.is_some();
    let counts = if logging {
        controller.cut_counts()
    } else {
        vec![]
    };
    let mut progress =
        crate::master::progress::ProgressLog::new(options.log_interval, counts, log_context);
    let result = optimize_inner(master, supplied, price, controller, options, &mut progress);
    if logging {
        progress.finish(
            &result,
            controller.incumbent(),
            controller.cut_counts(),
            controller.bucket_steps(),
        );
    }
    result
}

fn optimize_inner<M: LpMaster, P: FnMut(usize, &[f64]) -> Result<Answer>, C: Controller<M>>(
    master: &mut M,
    supplied: &[Phase],
    mut price: P,
    controller: &mut C,
    mut options: Options,
    progress: &mut crate::master::progress::ProgressLog,
) -> Result<Output> {
    let schedule = phases::initialize(0, supplied)?;
    setup::validate_options(&options)?;
    let started = Instant::now();
    // A zero alpha factor disables the reference's smoothing workflow, not
    // only publication of smoothed duals.
    let mut smoothing = DualPriceSmoothing::new(options.smoothing.clone());
    let configured_proximal = options.proximal.as_ref().filter(|_| options.stabilize);
    let depth_active = options.stabilization_active_at_depth();
    let proximal = configured_proximal.filter(|_| depth_active);
    let mut proximal_state = crate::master::stabilization::proximal::ProximalState::default();
    let retain_smoothing = options.stabilize
        && configured_proximal.is_none()
        && smoothing.parameters.alpha_factor > 0.;
    let stabilize = retain_smoothing && depth_active;
    let mut warm = options.warm_start.take();
    let inherited_center = warm.as_ref().and_then(|warm| warm.stabilization.as_ref());
    if let Some(previous) = inherited_center {
        smoothing.inherit_center(previous, (schedule.len() - 1) as i32);
    }
    let has_inherited_center = inherited_center.is_some();
    if !depth_active {
        smoothing.deactivate();
    }
    smoothing.exclude_rows(controller.unstabilized_rows());
    setup::validate_warm_start(master, warm.as_ref())?;
    if let (Some(parameters), Some(previous)) = (
        configured_proximal,
        warm.as_ref().and_then(|w| w.proximal.as_ref()),
    ) {
        if let Some(snapshot) =
            previous.restore(master, controller, parameters, options.node_depth)?
        {
            proximal_state.inherit_for_solve(&snapshot, schedule.len() - 1)?;
        }
    }
    let inherited_numerical = warm
        .as_ref()
        .map_or(f64::NEG_INFINITY, |w| w.numerical_bound);
    let inherited_certified = warm
        .as_ref()
        .map_or(f64::NEG_INFINITY, |w| w.certified_bound);
    let inherited_bound = match options.bound_mode {
        BoundMode::Numerical => inherited_numerical,
        BoundMode::Certified => inherited_certified,
    };
    let inherited = InheritedBounds {
        active: inherited_bound,
        numerical: inherited_numerical,
        certified: inherited_certified,
    };
    let mut state = initialization::initialize(
        master,
        controller,
        &mut options.known,
        options.bound_mode,
        options.artificial_cost,
        &mut warm,
        inherited,
    )?;
    let mut pricing = PricingState {
        inherited,
        convergence: Convergence::new(inherited_bound),
        smoothing,
        proximal_state,
        phase_walk: PhaseWalk::new(schedule.len()),
        feasibility_attempted: false,
    };
    let mut pass_bound: f64;
    let initial_rows = warm.as_ref().map_or(master.rhs().len(), |w| w.initial_rows);
    let mut cuts = cut_round::CutRounds::new(initial_rows);
    drop(warm);
    let checkpoint = checkpoint::Checkpoint::new(retain_smoothing, initial_rows);
    let finish = |state: MasterState, pricing: PricingState| {
        checkpoint.finish(
            state.out,
            state.loaded,
            state.cut_artificials,
            state.pool,
            pricing.smoothing,
        )
    };
    if controller.proven_infeasible() {
        state.out.status = Status::Infeasible;
        state.out.lp = f64::INFINITY;
        state.out.bound = f64::INFINITY;
        state.out.numerical_bound = f64::INFINITY;
        state.out.certified_bound = f64::INFINITY;
        return finish(state, pricing);
    }
    if let Some(parameters) = configured_proximal {
        state.out.warm_start.proximal = ProximalWarmStart::capture(
            &pricing.proximal_state,
            master,
            controller,
            parameters,
            &state.out.artificials,
            &state.cut_artificials,
            options.node_depth,
        )?;
    }
    let mut proximal_retry = false;
    for _ in 0..options.max_iterations {
        if state.out.iterations >= options.max_iterations {
            state.out.status = Status::IterationLimit;
            break;
        }
        let iteration = state.out.iterations + 1;
        if started.elapsed() >= options.time_limit {
            state.out.status = Status::TimeLimit;
            return finish(state, pricing);
        }
        if controller.refresh_master_columns(master, &mut state.loaded)? {
            controller.synchronize_generated_columns(&mut state.pool, &state.loaded)?;
            state.seen = state
                .loaded
                .iter()
                .flatten()
                .map(Column::signature)
                .collect();
            state.pool_seen = state.pool.iter().map(Column::signature).collect();
            // Integer-domain bounds survive, but the new coefficient contract
            // needs its own LP convergence estimate.
            pricing.convergence.invalidate_pricing();
            pricing
                .smoothing
                .restart_schedule((schedule.len() - 1) as i32);
            pricing.proximal_state.reset();
            state.out.warm_start.proximal = None;
            pricing.phase_walk.restart();
        }
        let requested_gap = (!pricing.convergence.accurate_next)
            .then(|| pricing.convergence.ipm_accuracy.tolerance());
        let outcome = master.solve_for_column_generation(
            options.time_limit.saturating_sub(started.elapsed()),
            requested_gap,
        )?;
        let accurate = outcome == LpSolveOutcome::Optimal;
        if !accurate && outcome != LpSolveOutcome::Suboptimal {
            state.out.iterations = iteration;
            if outcome == LpSolveOutcome::PrimalInfeasible && !pricing.feasibility_attempted {
                match recovery::recover(
                    master,
                    controller,
                    &checkpoint,
                    &options,
                    started,
                    &mut state,
                    &mut pricing,
                )? {
                    recovery::Action::Restart => continue,
                    recovery::Action::Finish => return finish(state, pricing),
                    recovery::Action::Unavailable => {}
                }
            }
            state.out.status = match outcome {
                LpSolveOutcome::PrimalInfeasible => Status::Infeasible,
                LpSolveOutcome::DualInfeasible => Status::Unbounded,
                LpSolveOutcome::TimeLimit => Status::TimeLimit,
                LpSolveOutcome::IterationLimit => Status::IterationLimit,
                _ => Status::Stalled,
            };
            if state.out.status == Status::Infeasible {
                state.out.lp = 1e12;
            }
            if state.out.status == Status::Unbounded {
                state.out.lp = f64::NEG_INFINITY;
            }
            state.out.iterations = iteration;
            return finish(state, pricing);
        }
        state.out.lp = master.objective();
        state.out.iterations = iteration;
        let mut raw = master.duals().to_vec();
        controller.prepare_pricing_duals(&mut raw);
        let positive = state
            .out
            .artificials
            .iter()
            .any(|&i| master.values()[i] > 1e-6);
        if !positive {
            pricing.convergence.ipm_accuracy.upper =
                pricing.convergence.ipm_accuracy.upper.min(state.out.lp);
        }
        controller.master_solved(master, &state.out.column_tags, &state.out.artificials)?;
        if !positive {
            publish_retained_objective(&mut state.out, controller.retained_objective_bound())?;
        }
        if accurate
            && !positive
            && controller.original_witness_available()
            && state.out.bound.is_finite()
            && controller.incumbent().is_finite()
            && gap_smaller_than_tolerance(
                state.out.bound,
                controller.incumbent(),
                options.gap_absolute,
                options.gap_relative,
            )
        {
            // Original integer-domain closure is separate from LP pricing
            // exhaustion. Publish the retained primal and inherited proof.
            state.out.status = Status::Optimal;
            state.out.pruned_by_bound = true;
            state.out.bound = state.out.bound.min(controller.incumbent());
            match state.out.bound_mode {
                BoundMode::Numerical => state.out.numerical_bound = state.out.bound,
                BoundMode::Certified => state.out.certified_bound = state.out.bound,
            }
            return finish(state, pricing);
        }

        // Stabilization compares this round's inherited lower bound with
        // its preceding artificial-free restricted-LP objective. The global
        // integer incumbent is a separate stopping/enumeration control.
        let gap = optimality_gap(
            pricing.convergence.round_lower_bound,
            pricing.convergence.round_primal_bound,
        );
        let primal_slack = pricing
            .convergence
            .round_primal_bound
            .abs()
            .max(state.out.lp.abs())
            * 1e-10
            + options.tolerance;
        if !positive && pricing.convergence.round_primal_bound - primal_slack > state.out.lp {
            pricing.convergence.round_primal_bound = state.out.lp;
        }
        if stabilize {
            pricing.smoothing.after_master(
                &raw,
                master.senses(),
                gap,
                pricing.phase_walk.stage as i32,
                iteration == 1 && !has_inherited_center,
            );
        }
        // earlyCGtermType1 uses the phase value for heuristic phases
        // and the LP pricing estimate for the exact phase, before another call.
        let stopping_bound = if pricing.phase_walk.stage > 0 {
            pricing.phase_walk.bound
        } else {
            pricing.convergence.pricing_estimate
        };
        let converged = !proximal_retry
            && accurate
            && !positive
            && stopping_bound.is_finite()
            && gap_smaller_than_tolerance(
                stopping_bound,
                state.out.lp,
                options.gap_absolute,
                options.gap_relative,
            );
        let mut minimum = 0.;
        let mut fresh = 0;
        let mut exact = pricing.phase_walk.stage == 0;
        let mut answer_phase = pricing.phase_walk.stage;
        let mut inserted = 0;
        let mut first_angle = 0.;
        let mut advanced = false;
        let mut penalties = false;
        if converged && pricing.phase_walk.stage > 0 {
            pricing.phase_walk.advance();
            advanced = true;
            if stabilize {
                pricing.smoothing.after_iteration();
            }
        }
        if !converged {
            if options.column_cleanup_threshold > 0. {
                let removed = cleanup_columns(master, &state.out.column_tags, &options);
                if !removed.is_empty() {
                    for &i in &removed {
                        if let Some(column) = &state.loaded[i] {
                            state.seen.remove(&column.signature());
                        }
                    }
                    remap::remove(
                        master,
                        controller,
                        &removed,
                        &mut state.loaded,
                        &mut state.out,
                        &mut state.cut_artificials,
                    )?;
                }
            }
            if accurate {
                let first = state.loaded.len();
                if let Some(minimum) = super::pool::restore(
                    master,
                    controller,
                    &raw,
                    &state.pool,
                    &mut state.loaded,
                    &mut state.seen,
                    &mut state.out,
                    options.tolerance,
                    started.checked_add(options.time_limit),
                )? {
                    // Only the restricted master improved. No pricing minimum,
                    // phase completion or new global bound follows from reuse.
                    if stabilize {
                        pricing.smoothing.after_iteration();
                    }
                    state.out.history.push(Iteration {
                        iteration,
                        lp: state.out.lp,
                        minimum,
                        new_columns: state.loaded.len() - first,
                        columns: state.out.columns,
                        exact: false,
                        alpha: pricing.smoothing.alpha,
                        effective_alpha: pricing.smoothing.effective_alpha,
                        angle: 0.,
                        misprices: pricing.smoothing.misprices,
                        phase: pricing.phase_walk.stage,
                        pricing_calls: state.out.pricing_calls,
                        stabilization_gap: gap,
                        master_gap_tolerance: None,
                    });
                    if options.log_interval.is_some() {
                        progress.iteration(
                            state.out.history.last().unwrap(),
                            state.out.bound,
                            controller.incumbent(),
                            controller.cut_counts(),
                            controller.bucket_steps(),
                        );
                    }
                    continue;
                }
            }
            if started.elapsed() >= options.time_limit {
                state.out.status = Status::TimeLimit;
                return finish(state, pricing);
            }
            proximal_retry = false;
            let mut current = if let Some(parameters) = proximal {
                let row_roles = proximal::roles(controller, raw.len())?;
                let ordinary: Vec<_> = row_roles
                    .iter()
                    .enumerate()
                    .filter_map(|(r, role)| {
                        (role.active && role.class == CurvatureRowClass::Ordinary).then_some(r)
                    })
                    .collect();
                let mut excluded = controller.unstabilized_rows();
                if parameters.curvature.is_some()
                    || parameters.explicit.is_some()
                    || parameters.rhs_row_scaling
                {
                    excluded.extend(row_roles.iter().enumerate().filter_map(|(row, role)| {
                        (!role.active || role.class == CurvatureRowClass::Excluded).then_some(row)
                    }));
                    excluded.sort_unstable();
                    excluded.dedup();
                }
                if row_roles
                    .iter()
                    .any(|role| role.active && role.class != CurvatureRowClass::Excluded)
                {
                    pricing.proximal_state.begin_iteration(
                        &raw,
                        &ordinary,
                        pricing.phase_walk.stage,
                        parameters,
                    )?;
                }
                std::borrow::Cow::Owned(pricing.proximal_state.pricing_point(
                    master,
                    &raw,
                    pricing.phase_walk.stage,
                    parameters,
                    &excluded,
                    options.time_limit.saturating_sub(started.elapsed()),
                )?)
            } else if stabilize {
                std::borrow::Cow::Owned(pricing.smoothing.pricing.clone())
            } else {
                std::borrow::Cow::Borrowed(raw.as_slice())
            };
            let mut pending = vec![];
            loop {
                if started.elapsed() >= options.time_limit {
                    state.out.status = Status::TimeLimit;
                    return finish(state, pricing);
                }
                controller.prepare_pricing_duals(current.to_mut());
                if stabilize {
                    // Feedback centers on the point actually priced, including
                    // any static-variable dual feasibility repair.
                    pricing.smoothing.pricing.copy_from_slice(&current);
                }
                let mut answer = match price(pricing.phase_walk.stage, &current) {
                    Ok(answer) => answer,
                    Err(error)
                        if error.kind == crate::core::error::ErrorKind::Runtime
                            && error.message.contains("time limit")
                            && !controller.pricing_timeout_requires_rollback() =>
                    {
                        // The incomplete call supplies no pricing bound. Keep
                        // only earlier bounds and the current restricted master.
                        // Owners with a rollback point recover it outside CG.
                        if !positive {
                            publish_retained_objective(
                                &mut state.out,
                                controller.retained_objective_bound(),
                            )?;
                        }
                        state.out.pricing_calls += 1;
                        state.out.status = Status::TimeLimit;
                        return finish(state, pricing);
                    }
                    Err(error) => return Err(error),
                };
                // One exact key per returned column is reused for the pool,
                // improvement test and insertion instead of reformatting it.
                let keys: Vec<_> = answer.columns.iter().map(Column::signature).collect();
                let mut created = vec![];
                for (column, identity) in answer.columns.iter().zip(&keys) {
                    if column.acceptable && !state.pool_seen.contains(identity) {
                        state.pool.push(column.clone());
                        created.push(identity.clone());
                    }
                }
                // Preserve duplicates produced within one oracle batch, as
                // with restricted-master insertion below.
                state.pool_seen.extend(created);
                let columns_only = controller.pricing_columns_only();
                answer.exact = !columns_only
                    && controller.pricing_complete()
                    && (answer.exact || schedule[pricing.phase_walk.stage].exact());
                state.out.pricing_calls += 1;
                fresh = answer
                    .columns
                    .iter()
                    .zip(&keys)
                    .filter(|(c, identity)| {
                        c.acceptable
                            && master_reduced_cost(c, &raw) < -options.tolerance
                            && !state.seen.contains(*identity)
                    })
                    .count();
                if columns_only && fresh == 0 {
                    if controller.retry_exact_pricing() {
                        continue;
                    }
                    return Err(crate::incomplete(
                        "columns-only pricing requires exact retry",
                    ));
                }
                minimum = answer
                    .columns
                    .iter()
                    .filter(|c| c.acceptable)
                    .fold(answer.minimum, |best, c| best.min(c.reduced_cost));
                let corrected = answer.bound_minimum.unwrap_or(minimum);
                pass_bound = if columns_only {
                    f64::NEG_INFINITY
                } else {
                    controller
                        .pricing_bound(master, &current)?
                        .unwrap_or_else(|| {
                            lagrangian(master, &current, corrected, options.multiplicity)
                        })
                };
                if !pass_bound.is_finite() && pass_bound != f64::NEG_INFINITY {
                    return Err(invalid("invalid pricing lower bound"));
                }
                if !columns_only {
                    let slack = pricing.phase_walk.bound.abs().max(pass_bound.abs()) * 1e-10 + 1e-6;
                    if (pricing.phase_walk.bound - slack).partial_cmp(&pass_bound)
                        != Some(std::cmp::Ordering::Greater)
                    {
                        pricing.phase_walk.bound = pass_bound;
                    }
                }
                if !columns_only && !positive {
                    if let Some(bound) = controller.completed_stage_bound(master, &current)? {
                        if !bound.is_finite() && bound != f64::NEG_INFINITY {
                            return Err(invalid("invalid completed-stage pricing bound"));
                        }
                        state.out.numerical_bound = state.out.numerical_bound.max(bound);
                        state.out.bound = match options.bound_mode {
                            BoundMode::Numerical => state.out.numerical_bound,
                            BoundMode::Certified => state.out.certified_bound,
                        };
                    }
                }
                if answer.exact {
                    pricing.convergence.pricing_estimate =
                        pricing.convergence.pricing_estimate.max(pass_bound);
                    pricing.convergence.ipm_accuracy.lower =
                        pricing.convergence.ipm_accuracy.lower.max(pass_bound);
                    state.out.numerical_bound = state.out.numerical_bound.max(pass_bound);
                    if options.bound_mode == BoundMode::Certified {
                        let incumbent = controller.objective_cutoff();
                        // Certify a closing pricing pass, or when the current
                        // master point suggests the incumbent gap can close.
                        // A numerical bound only schedules this attempt; it
                        // never authorizes pruning in certified mode.
                        if fresh == 0
                            || (incumbent.is_finite()
                                && gap_smaller_than_tolerance(
                                    state.out.lp,
                                    incumbent,
                                    options.gap_absolute,
                                    options.gap_relative,
                                ))
                        {
                            publish_certificate(
                                &mut state.out,
                                controller.certified_pricing_bound(master, &current)?,
                            )?;
                        }
                    }
                    state.out.bound = match options.bound_mode {
                        BoundMode::Numerical => state.out.numerical_bound,
                        BoundMode::Certified => state.out.certified_bound,
                    };
                }
                exact = answer.exact;
                answer_phase = pricing.phase_walk.stage;
                if proximal.is_some() {
                    pricing.proximal_state.observe(&current, pass_bound, exact);
                    pending.push(keys.into_iter().zip(answer.columns).collect::<Vec<_>>());
                    // A proximal null step cannot finish a phase or raise
                    // penalties. Complete ordinary pricing at the original LP
                    // dual before consuming any no-column result.
                    if fresh == 0 && current != raw {
                        current = std::borrow::Cow::Borrowed(raw.as_slice());
                        continue;
                    }
                    break;
                }
                if !stabilize {
                    pending.push(keys.into_iter().zip(answer.columns).collect::<Vec<_>>());
                    break;
                }
                let best = answer
                    .columns
                    .iter()
                    .filter(|c| c.acceptable)
                    .min_by(|a, b| a.reduced_cost.total_cmp(&b.reduced_cost));
                let supplied_gradient = controller.take_pricing_subgradient(master.rhs());
                let controller_has_gradient = supplied_gradient.is_some();
                let subgradient_available = controller_has_gradient || best.is_some();
                let mut gradient = if let Some(supplied) = supplied_gradient {
                    if supplied.len() != master.rhs().len()
                        || supplied.iter().any(|g| !g.is_finite())
                    {
                        return Err(invalid("invalid pricing subgradient"));
                    }
                    supplied
                } else {
                    master.rhs().to_vec()
                };
                if let Some(best) = best.filter(|_| !controller_has_gradient) {
                    // A returned pricing route contributes to the subgradient
                    // even when its rounded reduced cost is zero. Filtering it
                    // by that cost changes the reference's angle inputs.
                    for &(r, a) in &best.entries {
                        if let Some(g) = gradient.get_mut(r) {
                            *g -= options.multiplicity * a;
                        }
                    }
                }
                pending.push(keys.into_iter().zip(answer.columns).collect::<Vec<_>>());
                let first = pricing.smoothing.misprices == 0;
                let again = pricing.smoothing.after_pricing(&Feedback {
                    negative_columns: fresh,
                    subgradient_available,
                    subgradient: gradient,
                    lagrangian: pass_bound,
                    phase: pricing.phase_walk.stage as i32,
                });
                if first {
                    first_angle = pricing.smoothing.angle;
                }
                if !again {
                    break;
                }
                current = std::borrow::Cow::Owned(pricing.smoothing.pricing.clone());
            }
            if stabilize {
                pricing.smoothing.after_iteration();
            }
            if let Some(parameters) = proximal {
                pricing.proximal_state.after_iteration(parameters)?;
                let active = pricing
                    .proximal_state
                    .take_artificial_values()
                    .is_some_and(|values| values.iter().any(|v| v.abs() > 1e-6));
                let activity_due = pricing
                    .phase_walk
                    .penalty_due(controller, pass_bound, &options);
                if fresh == 0 && activity_due {
                    proximal_retry = pricing
                        .proximal_state
                        .artificial_activity(active, parameters)?;
                    if proximal_retry {
                        pricing.phase_walk.penalty_updates += 1;
                        state.out.penalty_updates += 1;
                    }
                }
                state.out.warm_start.proximal = ProximalWarmStart::capture(
                    &pricing.proximal_state,
                    master,
                    controller,
                    parameters,
                    &state.out.artificials,
                    &state.cut_artificials,
                    options.node_depth,
                )?;
            }
            // A per-column reduced-cost tolerance can hide an aggregate LP
            // gap larger than the requested convergence tolerance. Retain small
            // negative columns from an exact pass when its bound still fails
            // that check, then re-solve instead of publishing a false optimum.
            let insertion_tolerance = if fresh == 0
                && exact
                && !positive
                && state.out.bound.is_finite()
                && !gap_smaller_than_tolerance(
                    state.out.bound,
                    state.out.lp,
                    options.gap_absolute,
                    options.gap_relative,
                ) {
                fresh = pending
                    .iter()
                    .flatten()
                    .filter(|(identity, column)| {
                        column.acceptable
                            && master_reduced_cost(column, &raw) < 0.
                            && !state.seen.contains(identity)
                    })
                    .count();
                0.
            } else {
                options.tolerance
            };
            penalties = fresh == 0
                && positive
                && pricing
                    .phase_walk
                    .penalty_due(controller, pass_bound, &options);
            advanced = fresh == 0
                && !exact
                && !penalties
                && !proximal_retry
                && pricing.phase_walk.stage > 0;
            if advanced {
                pricing.phase_walk.advance();
            }
            inserted = insertion::append(
                master,
                controller,
                &mut state,
                pending,
                &raw,
                options.insert_non_negative,
                insertion_tolerance,
            )?;
        }
        state.out.columns = master.costs().len();
        state.out.history.push(Iteration {
            iteration,
            lp: state.out.lp,
            minimum,
            new_columns: inserted,
            columns: state.out.columns,
            exact,
            alpha: pricing.smoothing.alpha,
            effective_alpha: pricing.smoothing.effective_alpha,
            angle: first_angle,
            misprices: pricing.smoothing.misprices,
            phase: answer_phase,
            pricing_calls: state.out.pricing_calls,
            stabilization_gap: gap,
            master_gap_tolerance: if accurate { None } else { requested_gap },
        });
        // A completed auxiliary-activity update is a null step of the
        // automatic controller, not termination of the original pricing loop.
        if proximal_retry {
            continue;
        }
        // A previous exact bound can close this LP without another oracle
        // call. Certified mode must validate this closing point as well.
        if converged && exact && options.bound_mode == BoundMode::Certified {
            publish_certificate(
                &mut state.out,
                controller.certified_pricing_bound(master, &raw)?,
            )?;
        }
        if options.log_interval.is_some() {
            progress.iteration(
                state.out.history.last().unwrap(),
                state.out.bound,
                controller.incumbent(),
                controller.cut_counts(),
                controller.bucket_steps(),
            );
        }
        // An exact bound can close the incumbent gap even without a fresh
        // column. Stop before strict-improvement enumeration discards every
        // real route and replaces this feasible master with artificials.
        // With positive artificials, the finite-penalty model is a relaxation
        // of the original zero-artificial subset. Its completed exact bound
        // may close that subset's gap after phase zero. Optimal here records
        // pruned_by_bound; it does not assert original LP primal convergence.
        if !converged
            && (!positive || (exact && pricing.phase_walk.stage == 0))
            && (state.out.bound_mode == BoundMode::Certified || fresh > 0 || exact)
            && controller.objective_cutoff().is_finite()
            && state.out.bound.is_finite()
            && gap_smaller_than_tolerance(
                state.out.bound,
                controller.objective_cutoff(),
                options.gap_absolute,
                options.gap_relative,
            )
        {
            if !accurate {
                // The integer certificate may close the node while this
                // interior point is still suboptimal. Finalize its LP point
                // before publishing a completed node or capturing its state.
                pricing.convergence.accurate_next = true;
                continue;
            }
            state.out.status = Status::Optimal;
            state.out.pruned_by_bound = true;
            // Fixing/enumeration can retain only routes capable of improving
            // the incumbent. A bound on that restricted problem may exceed
            // the incumbent; the original problem's global bound cannot.
            state.out.bound = state.out.bound.min(controller.objective_cutoff());
            match state.out.bound_mode {
                BoundMode::Numerical => state.out.numerical_bound = state.out.bound,
                BoundMode::Certified => state.out.certified_bound = state.out.bound,
            }
            return finish(state, pricing);
        }
        if penalties {
            pricing.proximal_state.restart_schedule();
            for &id in &state.out.artificials {
                master.set_cost(id, master.costs()[id] * options.penalty_factor)?;
            }
            state.out.penalty_updates += 1;
            pricing.phase_walk.penalty_updates += 1;
            pricing.convergence.ipm_accuracy = IpmAccuracy::new();
            continue;
        }
        if fresh == 0 && exact && !accurate {
            // No improving column at a suboptimal RMP point is not an LP
            // optimality proof. Re-solve accurately and repeat exact pricing
            // before separation, snapshots, enumeration, or termination.
            pricing.convergence.accurate_next = true;
            continue;
        }
        pricing.convergence.accurate_next = false;
        if fresh == 0 && exact {
            if positive && !pricing.feasibility_attempted {
                match recovery::recover(
                    master,
                    controller,
                    &checkpoint,
                    &options,
                    started,
                    &mut state,
                    &mut pricing,
                )? {
                    recovery::Action::Restart => continue,
                    recovery::Action::Finish => return finish(state, pricing),
                    recovery::Action::Unavailable => {}
                }
            }
            if !positive && !converged {
                controller.fix_pricing(master, &raw)?;
                // Publish independent domain proofs before an expensive oracle
                // call can time out. These do not assert pricing completion.
                publish_retained_objective(&mut state.out, controller.retained_objective_bound())?;
            }
            if !positive && controller.request_enumeration_checkpoint(master)? {
                state.out.enumeration_requested = true;
                return finish(state, pricing);
            }
            if !positive && !converged && !pricing.convergence.enumeration_transferred {
                let transferred = match super::enumeration::transfer(
                    master,
                    controller,
                    &raw,
                    &state.out,
                    &state.loaded,
                    &state.cut_artificials,
                    &state.pool,
                    &state.pool_seen,
                    options.enumerated_columns_added,
                ) {
                    Ok(transferred) => transferred,
                    Err(error) => {
                        // The optional handoff restored pricing state and left
                        // the live LP untouched. Continue ordinary CG/separation.
                        state.out.enumeration_failure = Some(error.to_string());
                        None
                    }
                };
                if let Some(next) = transferred {
                    pricing.convergence.enumeration_transferred = true;
                    *master = next.master;
                    state.out = next.output;
                    state.loaded = next.loaded;
                    state.cut_artificials = next.cut_artificials;
                    state.seen = next.seen;
                    state.pool = next.pool;
                    state.pool_seen = next.pool_seen;
                    controller.enumeration_installed(
                        master,
                        &state.loaded,
                        &state.out.artificials,
                    )?;
                    // eval restarts the phase walk whether or not the master changed.
                    pricing
                        .smoothing
                        .restart_schedule((schedule.len() - 1) as i32);
                    pricing.proximal_state.restart_schedule();
                    pricing
                        .convergence
                        .finish_round(state.out.lp, positive, &options);
                    pricing.phase_walk.restart();
                    continue;
                }
            }
            if !positive && controller.separates() && controller.needs_pricing_checkpoint(master) {
                let mut checkpoint = checkpoint.finish(
                    state.out.clone(),
                    state.loaded.clone(),
                    state.cut_artificials.clone(),
                    state.pool.clone(),
                    pricing.smoothing.clone(),
                )?;
                checkpoint.status = Status::Optimal;
                controller.store_pricing_checkpoint(master, checkpoint)?;
            }
            if cuts.separate(
                master,
                controller,
                &options,
                &mut state,
                &mut pricing,
                converged,
            )? {
                pricing.feasibility_attempted = false;
                state.out.cut_rounds += 1;
                pricing
                    .smoothing
                    .restart_schedule((schedule.len() - 1) as i32);
                pricing
                    .convergence
                    .finish_round(state.out.lp, positive, &options);
                pricing.phase_walk.restart();
                state.out.columns = master.costs().len();
                continue;
            }
            if positive {
                if insertion::restore(master, controller, &mut state, &raw)? {
                    // The original domain can contain feasible columns omitted
                    // by a restricted pricing cache. Re-solve before accepting
                    // an LP point or interpreting exhausted artificial penalties.
                    state.out.columns = master.costs().len();
                    pricing.convergence.pricing_estimate = f64::NEG_INFINITY;
                    state.out.numerical_bound = inherited_numerical;
                    if state.out.bound_mode == BoundMode::Numerical {
                        state.out.bound = state.out.numerical_bound;
                    }
                    pricing.convergence.ipm_accuracy = IpmAccuracy::new();
                    pricing
                        .smoothing
                        .restart_schedule((schedule.len() - 1) as i32);
                    pricing.proximal_state.reset();
                    state.out.warm_start.proximal = None;
                    pricing.phase_walk.restart();
                    continue;
                }
                if started.elapsed() >= options.time_limit {
                    state.out.status = Status::TimeLimit;
                    return finish(state, pricing);
                }
            }
            state.out.status = if positive {
                // Exact pricing proves optimality for these finite artificial
                // penalties, not infeasibility after removing the artificials.
                // A feasible real column can simply cost more than the last
                // allowed penalty. No phase-I/Farkas certificate exists here.
                Status::Stalled
            } else {
                Status::Optimal
            };
            if positive {
                state.out.lp = 1e12;
            }
            return finish(state, pricing);
        }
        if advanced {
            continue;
        }
        if fresh == 0 {
            state.out.status = Status::Stalled;
            return finish(state, pricing);
        }
    }
    finish(state, pricing)
}
