//! Recover original-objective columns and install them transactionally.
use super::*;

pub(super) enum Action {
    Unavailable,
    Finish,
    Restart,
}

/// Both infeasible LPs and positive artificial columns can trigger phase I.
/// Only a successful installation restarts pricing at the inherited bounds.
pub(super) fn recover<M: LpMaster, C: Controller<M>>(
    master: &mut M,
    controller: &mut C,
    checkpoint: &checkpoint::Checkpoint,
    options: &Options,
    started: Instant,
    state: &mut MasterState,
    pricing: &mut PricingState,
) -> Result<Action> {
    pricing.feasibility_attempted = true;
    let warm = checkpoint.recovery_start(
        &state.out,
        &state.loaded,
        &state.cut_artificials,
        &state.pool,
        &pricing.smoothing,
    );
    let Some(recovery) = controller.recover_feasibility(
        master,
        &warm,
        options.time_limit.saturating_sub(started.elapsed()),
        options.max_iterations.saturating_sub(state.out.iterations),
        options.tolerance,
        options.bound_mode,
    )?
    else {
        return Ok(Action::Unavailable);
    };
    let resume = super::super::feasibility::install(
        master,
        controller,
        recovery,
        &mut state.out,
        super::super::feasibility::Columns {
            loaded: &mut state.loaded,
            seen: &mut state.seen,
            pool: &mut state.pool,
            pool_seen: &mut state.pool_seen,
        },
    )?;
    if !resume {
        return Ok(Action::Finish);
    }
    // A feasibility minimum cannot refresh an objective bound.
    state.out.numerical_bound = pricing.inherited.numerical;
    state.out.certified_bound = pricing.inherited.certified;
    state.out.bound = pricing.inherited.active;
    pricing.convergence = Convergence::new(pricing.inherited.active);
    pricing.smoothing = DualPriceSmoothing::new(options.smoothing.clone());
    pricing.proximal_state.reset();
    state.out.warm_start.proximal = None;
    pricing
        .smoothing
        .exclude_rows(controller.unstabilized_rows());
    pricing.phase_walk.restart();
    Ok(Action::Restart)
}
