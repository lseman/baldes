//! Cut-round stopping rules and synchronization of the LP and column pools.
use super::*;

#[derive(Default)]
pub(super) struct CutRounds {
    initial_rows: usize,
    tailing: usize,
    separated_once: bool,
    lp_at_separation: f64,
}
impl CutRounds {
    pub(super) fn new(initial_rows: usize) -> Self {
        Self {
            initial_rows,
            ..Self::default()
        }
    }

    /// Return true when separation requires another pricing round.
    pub(super) fn separate<M: LpMaster, C: Controller<M>>(
        &mut self,
        master: &mut M,
        controller: &mut C,
        options: &Options,
        state: &mut MasterState,
        pricing: &mut PricingState,
        converged: bool,
    ) -> Result<bool> {
        let mut stop_cuts =
            !controller.separates() || state.out.cut_rounds >= options.max_cut_rounds;
        let required = controller.requires_separation(master, &state.out.column_tags)?;
        if !stop_cuts && self.separated_once {
            let denominator = (0.1 * self.lp_at_separation.abs()).max(1e-9);
            let gain = (state.out.lp - self.lp_at_separation) / denominator;
            if gain < options.tailing_off_threshold - 1e-6 {
                self.tailing += 1;
            } else {
                self.tailing = 0;
            }
            if self.tailing >= options.tailing_off_counter
                && state.out.cut_rounds >= options.min_cut_rounds
            {
                stop_cuts = true;
            }
        }
        stop_cuts &= !required;
        self.lp_at_separation = state.out.lp;
        if stop_cuts {
            return Ok(false);
        }

        let mut rows_remapped = false;
        // A bound-closed pass did not run pricing. Keep the solved
        // relaxation intact rather than remove cuts and reprice it.
        if options.remove_basic_cuts && self.separated_once && !converged {
            let protected = controller.protected_rows();
            let rows: Vec<_> = master
                .cleanup_cut_rows(self.initial_rows)?
                .into_iter()
                .filter(|r| !protected.contains(r))
                .collect();
            let columns: Vec<usize> = state
                .cut_artificials
                .iter()
                .filter(|(r, _)| rows.binary_search(r).is_ok())
                .map(|&(_, c)| c)
                .collect();
            if !rows.is_empty() {
                rows_remapped = true;
                let (row_map, map) = master.remove_cuts(&rows, &columns)?;
                remap::columns(&mut state.loaded, &mut state.out, &map);
                for column in state.loaded.iter_mut().flatten().chain(&mut state.pool) {
                    column.entries = column
                        .entries
                        .iter()
                        .filter_map(|&(row, value)| row_map[row].map(|r| (r, value)))
                        .collect();
                }
                pricing.smoothing.remap_rows(&row_map);
                pricing.proximal_state.reset();
                state.out.warm_start.proximal = None;
                state.cut_artificials = state
                    .cut_artificials
                    .iter()
                    .filter_map(|&(r, c)| Some((row_map[r]?, map[c]?)))
                    .collect();
                controller.remap_columns(&map)?;
                controller.remap_rows(&row_map)?;
            }
        }
        if !master.solved() && !master.solve() {
            return Err(invalid(
                "master could not restore its solution before separation",
            ));
        }
        let previous_rows = master.rhs().len();
        let added = controller.separate(master, &state.out.column_tags)?;
        let coefficients_changed =
            added > 0 || master.rhs().len() != previous_rows || !master.solved();
        // Add the cut artificials in one call, then delete
        // the columns a strengthened relaxation forbids.
        if added > 0 && options.cut_artificial_cost > 0. {
            let rows = previous_rows..master.rhs().len();
            for (row, column) in append_artificials(master, rows, options.cut_artificial_cost)? {
                state.out.artificials.push(column);
                state.out.column_tags.push(-1);
                state.loaded.push(None);
                state.cut_artificials.push((row, column));
                controller.cut_artificial_added(row, column, options.cut_artificial_cost)?;
            }
        }
        let removed = controller.take_removed_columns();
        if !removed.is_empty() {
            remap::remove(
                master,
                controller,
                &removed,
                &mut state.loaded,
                &mut state.out,
                &mut state.cut_artificials,
            )?;
        }
        // Separation may add rows or change existing cut memories.
        // Keep warm metadata synchronized with the actual LP, and
        // let the controller rebuild coefficients for unloaded paths.
        for (index, column) in state.loaded.iter_mut().enumerate() {
            if let Some(column) = column {
                column.entries = master.column_entries(index)?;
            }
        }
        if coefficients_changed {
            controller.synchronize_generated_columns(&mut state.pool, &state.loaded)?;
        }
        let changed = coefficients_changed || rows_remapped || !removed.is_empty();
        if changed
            || state
                .loaded
                .iter()
                .flatten()
                .any(|column| column.identity.is_empty())
        {
            if changed {
                pricing.convergence.enumeration_transferred = false;
            }
            state.seen = state
                .loaded
                .iter()
                .flatten()
                .map(Column::signature)
                .collect();
        }
        if coefficients_changed || rows_remapped {
            state.pool_seen = state.pool.iter().map(Column::signature).collect();
        }
        if changed {
            pricing.proximal_state.reset();
            state.out.warm_start.proximal = None;
        }
        if added > 0 {
            self.separated_once = true;
            return Ok(true);
        }
        Ok(false)
    }
}
