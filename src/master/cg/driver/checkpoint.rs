//! Complete an output with resumable restricted-master state.
use super::*;

pub(super) struct Checkpoint {
    retain_smoothing: bool,
    initial_rows: usize,
}

impl Checkpoint {
    pub fn new(retain_smoothing: bool, initial_rows: usize) -> Self {
        Self {
            retain_smoothing,
            initial_rows,
        }
    }

    pub fn finish(
        &self,
        mut out: Output,
        loaded: Vec<Option<Column>>,
        cut_artificials: Vec<(usize, usize)>,
        pool: Vec<Column>,
        smoothing: DualPriceSmoothing,
    ) -> Result<Output> {
        let proximal = out.warm_start.proximal.take();
        out.warm_start = self.warm_start(
            &out,
            loaded,
            cut_artificials,
            pool,
            self.retain_smoothing.then_some(smoothing),
            proximal,
        );
        Ok(out)
    }

    /// Recovery only needs resumable state. Leave iteration history, reports
    /// and the live output's previous checkpoint in place.
    pub(super) fn recovery_start(
        &self,
        out: &Output,
        loaded: &[Option<Column>],
        cut_artificials: &[(usize, usize)],
        pool: &[Column],
        smoothing: &DualPriceSmoothing,
    ) -> WarmStart {
        self.warm_start(
            out,
            loaded.to_vec(),
            cut_artificials.to_vec(),
            pool.to_vec(),
            self.retain_smoothing.then(|| smoothing.clone()),
            out.warm_start.proximal.clone(),
        )
    }

    fn warm_start(
        &self,
        out: &Output,
        loaded: Vec<Option<Column>>,
        cut_artificials: Vec<(usize, usize)>,
        pool: Vec<Column>,
        stabilization: Option<DualPriceSmoothing>,
        proximal: Option<ProximalWarmStart>,
    ) -> WarmStart {
        WarmStart {
            bound: out.bound,
            bound_mode: out.bound_mode,
            numerical_bound: out.numerical_bound,
            certified_bound: out.certified_bound,
            stabilization,
            proximal,
            generated_pool: pool,
            columns: loaded,
            artificials: out.artificials.clone(),
            cut_artificials,
            initial_rows: self.initial_rows,
        }
    }
}
