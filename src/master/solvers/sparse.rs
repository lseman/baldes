//! Checked sparse inputs for backends with 32-bit matrix indices.
use crate::{invalid, Result};
use std::collections::BTreeMap;

pub(super) fn count(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| invalid("master index/count exceeds i32"))
}

/// Append a validated row or column to a batch under construction.
pub(super) fn append_entries(
    entries: &[(usize, f64)],
    size: usize,
    indices: &mut Vec<i32>,
    values: &mut Vec<f64>,
) -> Result<()> {
    // Routing columns and cut rows usually already have sorted, unique indices.
    let sorted = entries.windows(2).all(|pair| pair[0].0 < pair[1].0);
    let mut merged = BTreeMap::new();
    for &(id, value) in entries {
        if id >= size || !value.is_finite() {
            return Err(invalid("sparse master entry"));
        }
        let id = count(id)?;
        if sorted {
            if value != 0. {
                indices.push(id);
                values.push(value);
            }
        } else {
            *merged.entry(id).or_insert(0.) += value;
        }
    }
    for (id, value) in merged {
        if !value.is_finite() {
            return Err(invalid("nonfinite accumulated coefficient"));
        }
        if value != 0. {
            indices.push(id);
            values.push(value);
        }
    }
    Ok(())
}

#[cfg(any(test, feature = "highs", feature = "gurobi"))]
pub(super) fn entries_of(entries: &[(usize, f64)], size: usize) -> Result<(Vec<i32>, Vec<f64>)> {
    let mut indices = Vec::with_capacity(entries.len());
    let mut values = Vec::with_capacity(entries.len());
    append_entries(entries, size, &mut indices, &mut values)?;
    Ok((indices, values))
}

pub(super) struct ColumnBatch {
    pub starts: Vec<i32>,
    pub indices: Vec<i32>,
    pub values: Vec<f64>,
    pub costs: Vec<f64>,
    /// Reduced costs of the leading columns that preserve the solved state.
    pub reduced: Vec<f64>,
}

impl ColumnBatch {
    pub(super) fn prepare(
        columns: &[(f64, &[(usize, f64)])],
        rows: usize,
        duals: &[f64],
        solved: bool,
        tolerance: f64,
    ) -> Result<Self> {
        count(columns.len())?;
        let mut batch = Self {
            starts: Vec::with_capacity(columns.len() + 1),
            indices: Vec::new(),
            values: Vec::new(),
            costs: Vec::with_capacity(columns.len()),
            reduced: Vec::new(),
        };
        let mut preserve = solved;
        for &(cost, entries) in columns {
            if !cost.is_finite() {
                return Err(invalid("finite column cost required"));
            }
            let start = batch.indices.len();
            batch.starts.push(count(start)?);
            batch.costs.push(cost);
            append_entries(entries, rows, &mut batch.indices, &mut batch.values)?;
            if preserve {
                let mut rc = cost;
                for (&row, &value) in batch.indices[start..].iter().zip(&batch.values[start..]) {
                    rc -= duals.get(row as usize).copied().unwrap_or(0.) * value;
                }
                preserve = rc >= -tolerance;
                if preserve {
                    batch.reduced.push(rc);
                }
            }
        }
        count(batch.indices.len())?;
        Ok(batch)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/master/solvers/sparse.rs"]
mod tests;
