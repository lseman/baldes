//! Sparse upper estimates of multiplier-swap gains.
//!
//! Scoring one swap exactly combines bitmaps over every column. Most swaps
//! cannot improve on the best one found so far, and for an entering row with a
//! zero multiplier the gain separates over the columns visiting that row. One
//! pass over the columns therefore estimates every entering row at once, and
//! only swaps whose estimate could win within a rounding margin are scored.
use super::*;

/// Column counts by column and by row, fixed for one separation round.
pub(super) struct SwapScreen {
    values: Vec<f64>,
    /// Largest row count of each column.
    largest_count: Vec<i32>,
    column_starts: Vec<usize>,
    column_rows: Vec<(u32, i32)>,
    row_columns: Vec<Vec<(u32, i32)>>,
    total_value: f64,
}

/// Task-local buffers of the screen.
#[derive(Default)]
pub(super) struct ScreenScratch {
    /// Weighted row count of each column for the current multipliers.
    states: Vec<i32>,
    /// Cut coefficient of each weighted row count.
    coefficients: Vec<f64>,
    estimates: Vec<f64>,
}

impl ScreenScratch {
    pub(super) fn set_coefficients(&mut self, coefficients: impl Iterator<Item = f64>) {
        self.coefficients.clear();
        self.coefficients.extend(coefficients);
    }
}

impl SwapScreen {
    pub(super) fn new<const COVERING: bool>(
        columns: &[ColumnInfo],
        column_indices: &[i32],
        rows: usize,
    ) -> Self {
        let mut screen = Self {
            values: Vec::with_capacity(column_indices.len()),
            largest_count: Vec::with_capacity(column_indices.len()),
            column_starts: vec![0],
            column_rows: vec![],
            row_columns: vec![vec![]; rows],
            total_value: 0.,
        };
        for (k, &index) in column_indices.iter().enumerate() {
            let column = &columns[index as usize];
            let counts = &LocalSearch::<COVERING>::counts(column)[..rows];
            let mut largest = 0;
            for (row, &count) in counts.iter().enumerate().filter(|(_, count)| **count > 0) {
                screen.column_rows.push((row as u32, count));
                screen.row_columns[row].push((k as u32, count));
                largest = largest.max(count);
            }
            screen.column_starts.push(screen.column_rows.len());
            screen.largest_count.push(largest);
            screen.values.push(column.value);
            screen.total_value += column.value.abs();
        }
        screen
    }

    /// Recompute the column states after the multipliers change.
    pub(super) fn set_multipliers(
        &self,
        multipliers: &[i32],
        in_cut: &[usize],
        scratch: &mut ScreenScratch,
    ) {
        scratch.states.clear();
        scratch.states.resize(self.values.len(), 0);
        for &row in in_cut {
            for &(k, count) in &self.row_columns[row] {
                scratch.states[k as usize] += multipliers[row] * count;
            }
        }
    }

    /// Bound on the combined rounding error of an estimate and of the exact
    /// score: a generous multiple of (terms * epsilon * sum of magnitudes).
    pub(super) fn margin(&self, max_rhs: i32) -> f64 {
        let levels = f64::from(max_rhs.max(1));
        let terms = (self.values.len() as f64 + 16.) * (1. + levels);
        8. * f64::EPSILON * terms * levels * self.total_value
    }

    /// Estimated gain of moving `row_out`'s multiplier to each row outside the
    /// cut. Entries of rows already in the cut are meaningless.
    pub(super) fn estimate<'s>(
        &self,
        row_out: usize,
        multiplier: i32,
        scratch: &'s mut ScreenScratch,
    ) -> &'s [f64] {
        let ScreenScratch {
            states,
            coefficients,
            estimates,
        } = scratch;
        let mut base = 0.;
        for &(k, count) in &self.row_columns[row_out] {
            let state = &mut states[k as usize];
            let before = coefficients[*state as usize];
            *state -= multiplier * count;
            base += self.values[k as usize] * (coefficients[*state as usize] - before);
        }
        estimates.clear();
        estimates.resize(self.row_columns.len(), base);
        for (k, &state) in states.iter().enumerate() {
            let before = coefficients[state as usize];
            // Coefficients are monotone, so no row of this column gains.
            if coefficients[(state + multiplier * self.largest_count[k]) as usize] == before {
                continue;
            }
            for &(row, count) in &self.column_rows[self.column_starts[k]..self.column_starts[k + 1]]
            {
                let after = coefficients[(state + multiplier * count) as usize];
                estimates[row as usize] += self.values[k] * (after - before);
            }
        }
        for &(k, count) in &self.row_columns[row_out] {
            states[k as usize] += multiplier * count;
        }
        estimates
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/cuts/rank_one/local_search/screen_tests.rs"]
mod tests;
