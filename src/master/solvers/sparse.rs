//! Checked sparse inputs for backends with 32-bit matrix indices.
use crate::{invalid, Result};
use std::collections::BTreeMap;

fn count(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| invalid("master index/count exceeds i32"))
}

fn merged_entries(
    entries: &[(usize, f64)],
    size: usize,
) -> Result<impl Iterator<Item = (i32, f64)>> {
    let mut merged = BTreeMap::new();
    for &(id, value) in entries {
        if id >= size || !value.is_finite() {
            return Err(invalid("sparse master entry"));
        }
        *merged.entry(count(id)?).or_insert(0.) += value;
    }
    if merged.values().any(|x: &f64| !x.is_finite()) {
        return Err(invalid("nonfinite accumulated coefficient"));
    }
    Ok(merged.into_iter().filter(|&(_, v)| v != 0.))
}

pub(super) fn entries_of(entries: &[(usize, f64)], size: usize) -> Result<(Vec<i32>, Vec<f64>)> {
    Ok(merged_entries(entries, size)?.unzip())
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
            starts: Vec::with_capacity(columns.len()),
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
            batch.starts.push(count(batch.indices.len())?);
            batch.costs.push(cost);
            let mut rc = cost;
            for (row, value) in merged_entries(entries, rows)? {
                if preserve {
                    rc -= duals.get(row as usize).copied().unwrap_or(0.) * value;
                }
                batch.indices.push(row);
                batch.values.push(value);
            }
            preserve = preserve && rc >= -tolerance;
            if preserve {
                batch.reduced.push(rc);
            }
        }
        count(batch.indices.len())?;
        Ok(batch)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/master/solvers/sparse.rs"]
mod tests;
