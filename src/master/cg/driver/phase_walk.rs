//! Phase-local progress, distinct from globally published bounds.
pub(super) struct PhaseWalk {
    pub stage: usize,
    pub bound: f64,
    pub penalty_updates: usize,
    last: usize,
}

impl PhaseWalk {
    pub fn new(phases: usize) -> Self {
        let last = phases - 1;
        Self {
            stage: last,
            bound: -1e12,
            penalty_updates: 0,
            last,
        }
    }

    pub fn restart(&mut self) {
        self.stage = self.last;
        self.bound = -1e12;
        self.penalty_updates = 0;
    }

    /// A heuristic phase that already closes the cutoff needs no further penalties.
    pub(super) fn penalty_due<M: super::LpMaster>(
        &self,
        controller: &impl super::Controller<M>,
        bound: f64,
        options: &super::Options,
    ) -> bool {
        self.penalty_updates < options.max_penalty_updates
            && !(self.stage > 0
                && controller.objective_cutoff().is_finite()
                && bound.is_finite()
                && super::gap_smaller_than_tolerance(
                    bound,
                    controller.objective_cutoff(),
                    options.gap_absolute,
                    options.gap_relative,
                ))
    }

    pub fn advance(&mut self) {
        self.stage -= 1;
        self.bound = -1e12;
        self.penalty_updates = 0;
    }
}
