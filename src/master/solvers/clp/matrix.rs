use super::super::sparse::{append_entries, count, ColumnBatch};
use super::*;

impl ClpMaster {
    /// Replace all current row bounds, preserving row identities and the basis.
    pub fn set_rhs(&mut self, rhs: &[f64]) -> Result<()> {
        if rhs.len() != self.rhs.len() || rhs.iter().any(|x| !x.is_finite()) {
            return Err(invalid("Clp RHS dimensions or values"));
        }
        self.ensure_backend()?;
        #[cfg(feature = "highs")]
        if let Some(backend) = self.highs_backend.as_mut() {
            backend.set_rhs(rhs)?;
            self.rhs.copy_from_slice(rhs);
            self.solved = false;
            return Ok(());
        }
        #[cfg(feature = "gurobi")]
        if let Some(backend) = self.gurobi_backend.as_mut() {
            backend.set_rhs(rhs)?;
            self.rhs.copy_from_slice(rhs);
            self.solved = false;
            return Ok(());
        }
        let lower: Vec<_> = rhs
            .iter()
            .zip(&self.senses)
            .map(|(&b, &s)| {
                if s == RowSense::LessEqual {
                    -f64::MAX
                } else {
                    b
                }
            })
            .collect();
        let upper: Vec<_> = rhs
            .iter()
            .zip(&self.senses)
            .map(|(&b, &s)| {
                if s == RowSense::GreaterEqual {
                    f64::MAX
                } else {
                    b
                }
            })
            .collect();
        // SAFETY: both buffers contain one bound for every live model row;
        // Clp copies them during these calls and the model is exclusively owned.
        if let Some(model) = self.model {
            unsafe {
                Clp_chgRowLower(model.as_ptr(), lower.as_ptr());
                Clp_chgRowUpper(model.as_ptr(), upper.as_ptr());
            }
        }
        self.rhs.copy_from_slice(rhs);
        self.solved = false;
        Ok(())
    }

    pub fn add_row(
        &mut self,
        sense: RowSense,
        rhs: f64,
        entries: &[(usize, f64)],
    ) -> Result<usize> {
        Ok(self.add_rows(&[(sense, rhs, entries)])?.start)
    }

    /// Adds the rows in order with one Clp call.
    pub fn add_rows(
        &mut self,
        rows: &[(RowSense, f64, &[(usize, f64)])],
    ) -> Result<std::ops::Range<usize>> {
        let first = self.rhs.len();
        if rows.is_empty() {
            return Ok(first..first);
        }
        self.ensure_backend()?;
        #[cfg(feature = "highs")]
        if let Some(backend) = self.highs_backend.as_mut() {
            let added = backend.add_rows(rows)?;
            self.rhs.extend(rows.iter().map(|&(_, rhs, _)| rhs));
            self.senses.extend(rows.iter().map(|&(sense, _, _)| sense));
            self.solved = false;
            return Ok(added);
        }
        #[cfg(feature = "gurobi")]
        if let Some(backend) = self.gurobi_backend.as_mut() {
            let added = backend.add_rows(rows)?;
            self.rhs.extend(rows.iter().map(|&(_, rhs, _)| rhs));
            self.senses.extend(rows.iter().map(|&(sense, _, _)| sense));
            self.solved = false;
            return Ok(added);
        }
        let row_count = count(rows.len())?;
        count(first + rows.len())?;
        let mut lower = Vec::with_capacity(rows.len());
        let mut upper = Vec::with_capacity(rows.len());
        let mut starts = Vec::with_capacity(rows.len() + 1);
        starts.push(0);
        let (mut indices, mut values) = (vec![], vec![]);
        for &(sense, rhs, entries) in rows {
            if !rhs.is_finite() {
                return Err(invalid("finite row RHS required"));
            }
            append_entries(entries, self.costs.len(), &mut indices, &mut values)?;
            lower.push(if sense == RowSense::LessEqual {
                -f64::MAX
            } else {
                rhs
            });
            upper.push(if sense == RowSense::GreaterEqual {
                f64::MAX
            } else {
                rhs
            });
            starts.push(count(indices.len())?);
        }
        // SAFETY: All arrays contain the declared row and nonzero counts; Clp copies them.
        unsafe {
            Clp_addRows(
                self.model.expect("Clp backend is active").as_ptr(),
                row_count,
                lower.as_ptr(),
                upper.as_ptr(),
                starts.as_ptr(),
                indices.as_ptr(),
                values.as_ptr(),
            );
        }
        for &(sense, rhs, _) in rows {
            self.rhs.push(rhs);
            self.senses.push(sense);
        }
        self.ipm.matrix_dirty = true;
        self.solved = false;
        Ok(first..self.rhs.len())
    }

    pub fn add_column(&mut self, cost: f64, entries: &[(usize, f64)]) -> Result<usize> {
        Ok(self.add_columns(&[(cost, entries)])?.start)
    }

    /// Adds the columns in order with one Clp call: Clp copies the whole
    /// matrix on every append, so adding them one by one was quadratic.
    /// The model and bookkeeping match adding each with `add_column`.
    pub fn add_columns(
        &mut self,
        columns: &[(f64, &[(usize, f64)])],
    ) -> Result<std::ops::Range<usize>> {
        let first = self.costs.len();
        if columns.is_empty() {
            return Ok(first..first);
        }
        self.ensure_backend()?;
        #[cfg(any(feature = "highs", feature = "gurobi"))]
        if matches!(self.solver, MasterSolver::Highs | MasterSolver::Gurobi) {
            // Cut cleanup can preserve the wrapper's optimum while invalidating
            // the backend solution. Use the wrapper's compacted duals here.
            let mut reduced = Vec::new();
            if self.solved {
                for &(cost, entries) in columns {
                    let (rows, values) = entries_of(entries, self.rhs.len())?;
                    let rc = rows.iter().zip(values).fold(cost, |rc, (&r, a)| {
                        rc - self.duals.get(r as usize).copied().unwrap_or(0.) * a
                    });
                    if rc >= -self.dual_tolerance {
                        reduced.push(rc);
                    } else {
                        break;
                    }
                }
            }
            let upper = self.column_default_upper;
            let added = match self.solver {
                #[cfg(feature = "highs")]
                MasterSolver::Highs => add_bounded_columns(
                    self.highs_backend
                        .as_mut()
                        .expect("HiGHS backend is active"),
                    columns,
                    upper,
                )?,
                #[cfg(feature = "gurobi")]
                MasterSolver::Gurobi => add_bounded_columns(
                    self.gurobi_backend
                        .as_mut()
                        .expect("Gurobi backend is active"),
                    columns,
                    upper,
                )?,
                _ => unreachable!("backend availability checked above"),
            };
            self.costs.extend(columns.iter().map(|&(cost, _)| cost));
            self.upper.resize(self.costs.len(), upper);
            self.solved = reduced.len() == columns.len();
            self.values.resize(self.values.len() + reduced.len(), 0.);
            self.reduced_costs.extend(reduced);
            return Ok(added);
        }
        count(first + columns.len())?;
        let ColumnBatch {
            mut starts,
            indices,
            values,
            costs,
            reduced,
        } = ColumnBatch::prepare(
            columns,
            self.rhs.len(),
            &self.duals,
            self.solved,
            self.dual_tolerance,
        )?;
        // Clp requires the end offset after the last column.
        starts.push(count(indices.len())?);
        let lower = vec![0.; columns.len()];
        let upper = vec![self.column_default_upper; columns.len()];
        // SAFETY: Model is exclusively borrowed, Clp copies the supplied arrays.
        unsafe {
            Clp_addColumns(
                self.model.expect("Clp backend is active").as_ptr(),
                columns.len() as i32,
                lower.as_ptr(),
                upper.as_ptr(),
                costs.as_ptr(),
                starts.as_ptr(),
                indices.as_ptr(),
                values.as_ptr(),
            );
        }
        self.costs.extend(&costs);
        self.upper.extend(&upper);
        self.solved = reduced.len() == columns.len();
        self.values.resize(self.values.len() + reduced.len(), 0.);
        self.reduced_costs.extend(reduced);
        Ok(first..self.costs.len())
    }

    pub fn set_coefficient(&mut self, row: usize, column: usize, value: f64) -> Result<()> {
        if row >= self.rhs.len() || column >= self.costs.len() || !value.is_finite() {
            return Err(invalid("master coefficient index/value"));
        }
        self.ensure_backend()?;
        if let Some(model) = self.model {
            let was_nonempty = value == 0. && unsafe { Clp_getNumElements(model.as_ptr()) != 0 };
            unsafe {
                // Retaining structural zeros can leave an all-zero matrix
                // on Clp's ordinary warm-basis path with stale primal values.
                // Removing them lets its empty-problem path reoptimize bounds.
                Clp_modifyCoefficient(
                    model.as_ptr(),
                    row as i32,
                    column as i32,
                    value,
                    value != 0.,
                );
            }
            if was_nonempty && unsafe { Clp_getNumElements(model.as_ptr()) == 0 } {
                // Clp's emptyProblem computes a fresh bound-only primal, but
                // retained simplex work arrays can overwrite it on finish.
                // Recreate only the owned native handle at this transition;
                // ordinary edits retain their basis and all Rust telemetry.
                self.solved = false;
                let mut rebuilt = self.export_for_worker()?.restore()?;
                self.model = rebuilt.model.take();
                unsafe { Clp_deleteModel(model.as_ptr()) };
            }
        }
        #[cfg(feature = "highs")]
        self.edit_highs(|backend| backend.set_coefficient(row, column, value))?;
        #[cfg(feature = "gurobi")]
        self.edit_gurobi(|backend| backend.set_coefficient(row, column, value))?;
        self.ipm.matrix_dirty = true;
        self.solved = false;
        Ok(())
    }

    pub fn set_cost(&mut self, column: usize, cost: f64) -> Result<()> {
        if column >= self.costs.len() || !cost.is_finite() {
            return Err(invalid("master cost index/value"));
        }
        self.ensure_backend()?;
        #[cfg(feature = "highs")]
        self.edit_highs(|backend| backend.set_cost(column, cost))?;
        #[cfg(feature = "gurobi")]
        self.edit_gurobi(|backend| backend.set_cost(column, cost))?;
        self.costs[column] = cost;
        if let Some(model) = self.model {
            unsafe {
                Clp_chgObjCoefficients(model.as_ptr(), self.costs.as_ptr());
            }
        }
        self.solved = false;
        Ok(())
    }

    pub fn set_upper(&mut self, column: usize, upper: f64) -> Result<()> {
        if column >= self.upper.len() || !upper.is_finite() || upper < 0. {
            return Err(invalid("master upper bound"));
        }
        self.ensure_backend()?;
        // Restricting an LP while retaining its optimum retains optimality.
        // This matters when a controller installs an implied route-count cap
        // after a CG solve. Widening, or cutting off the cached point, requires
        // reoptimization.
        let preserve = self.solved
            && upper <= self.upper[column]
            && self
                .values
                .get(column)
                .is_some_and(|v| v.is_finite() && *v <= upper);
        #[cfg(feature = "highs")]
        self.edit_highs(|backend| backend.set_upper(column, upper))?;
        #[cfg(feature = "gurobi")]
        self.edit_gurobi(|backend| backend.set_upper(column, upper))?;
        self.upper[column] = upper;
        if let Some(model) = self.model {
            unsafe {
                Clp_chgColumnUpper(model.as_ptr(), self.upper.as_ptr());
            }
        }
        self.solved = preserve;
        Ok(())
    }

    pub fn row_is_basic(&self, row: usize) -> Result<bool> {
        if row >= self.rhs.len() {
            return Err(invalid("master row index"));
        }
        if self.solver == MasterSolver::Ipm {
            return Ok(false);
        }
        if matches!(self.solver, MasterSolver::Highs | MasterSolver::Gurobi) {
            return self
                .native_row_basic
                .get(row)
                .copied()
                .ok_or_else(|| invalid("native LP basis requires a solved master"));
        }
        let model = self
            .model
            .ok_or_else(|| invalid("Clp basis requires a solved master"))?;
        Ok(unsafe { Clp_getRowStatus(model.as_ptr(), row as i32) } == 1)
    }

    pub(crate) fn row_cleanup_candidate(&self, row: usize) -> Result<bool> {
        if row >= self.rhs.len() {
            return Err(invalid("master row index"));
        }
        if self.solver != MasterSolver::Clp {
            return self.row_is_basic(row);
        }
        let model = self
            .model
            .ok_or_else(|| invalid("Clp basis requires a solved master"))?;
        // Clp row statuses are converted to slack statuses with upper and
        // lower exchanged. The cleanup record excludes only slack at lower.
        Ok(unsafe { Clp_getRowStatus(model.as_ptr(), row as i32) } != 2)
    }

    /// Cut cleanup with default threshold 1
    /// and retention ratio 0.66. The normalization divides by the SIGNED RHS
    /// when |rhs| > 1: a slack packing cut with rhs < -1 is retained.
    pub fn cleanup_cut_rows(&self, initial_rows: usize) -> Result<Vec<usize>> {
        crate::master::lp_master::cleanup_cut_rows(self, initial_rows)
    }

    /// Sparse column of the current matrix, sorted by row.
    pub fn column_entries(&self, column: usize) -> Result<Vec<(usize, f64)>> {
        if column >= self.costs.len() {
            return Err(invalid("master column index"));
        }
        #[cfg(feature = "highs")]
        if let Some(backend) = self.highs_backend.as_ref() {
            return backend.column_entries(column);
        }
        #[cfg(feature = "gurobi")]
        if let Some(backend) = self.gurobi_backend.as_ref() {
            return backend.column_entries(column);
        }
        let m = self.model.expect("Clp backend is active").as_ptr();
        let mut entries = unsafe {
            let length = *Clp_getVectorLengths(m).add(column) as usize;
            // Clp may return null element/index buffers for a zero-nonzero
            // matrix. Rust slices require non-null pointers even at length 0.
            if length == 0 {
                return Ok(Vec::new());
            }
            let start = *Clp_getVectorStarts(m).add(column) as usize;
            let indices = std::slice::from_raw_parts(Clp_getIndices(m).add(start), length);
            let values = std::slice::from_raw_parts(Clp_getElements(m).add(start), length);
            indices
                .iter()
                .zip(values)
                .map(|(&r, &v)| (r as usize, v))
                .collect::<Vec<_>>()
        };
        entries.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(entries)
    }

    /// ClpMaster::remove_cuts: basic cut rows and their nonbasic artificials.
    /// The current solution stays available, compacted to the kept indices.
    pub fn remove_cuts(
        &mut self,
        rows: &[usize],
        columns: &[usize],
    ) -> Result<(Vec<Option<usize>>, Vec<Option<usize>>)> {
        let solved = self.solved;
        let (rm, cm) = self.remove(rows, columns)?;
        if solved {
            compact(&mut self.duals, &rm);
            compact(&mut self.values, &cm);
            compact(&mut self.reduced_costs, &cm);
            self.solved = true;
        }
        Ok((rm, cm))
    }

    pub fn remove(
        &mut self,
        rows: &[usize],
        columns: &[usize],
    ) -> Result<(Vec<Option<usize>>, Vec<Option<usize>>)> {
        fn mapping(size: usize, removed: &[usize]) -> Result<(Vec<Option<usize>>, Vec<i32>)> {
            let mut ids = removed.to_vec();
            ids.sort_unstable();
            ids.dedup();
            if ids.iter().any(|&i| i >= size) {
                return Err(invalid("master deletion index"));
            }
            let mut next = 0;
            let map = (0..size)
                .map(|i| {
                    if ids.binary_search(&i).is_ok() {
                        None
                    } else {
                        let id = next;
                        next += 1;
                        Some(id)
                    }
                })
                .collect();
            Ok((map, ids.into_iter().map(|i| i as i32).collect()))
        }
        self.ensure_backend()?;
        let (rm, ri) = mapping(self.rhs.len(), rows)?;
        let (cm, ci) = mapping(self.costs.len(), columns)?;
        // Skip empty deletions: a Clp call
        // with no index still resets internal state.
        if let Some(model) = self.model {
            unsafe {
                if !ri.is_empty() {
                    Clp_deleteRows(model.as_ptr(), ri.len() as i32, ri.as_ptr());
                }
                if !ci.is_empty() {
                    Clp_deleteColumns(model.as_ptr(), ci.len() as i32, ci.as_ptr());
                }
            }
        }
        #[cfg(feature = "highs")]
        self.edit_highs(|backend| backend.remove(rows, columns).map(|_| ()))?;
        #[cfg(feature = "gurobi")]
        self.edit_gurobi(|backend| backend.remove(rows, columns).map(|_| ()))?;
        if !ri.is_empty() {
            compact(&mut self.native_row_basic, &rm);
            compact(&mut self.rhs, &rm);
            compact(&mut self.senses, &rm);
        }
        if !ci.is_empty() {
            compact(&mut self.costs, &cm);
            compact(&mut self.upper, &cm);
        }
        self.ipm.matrix_dirty = true;
        self.solved = false;
        Ok((rm, cm))
    }
}

fn compact<T>(items: &mut Vec<T>, mapping: &[Option<usize>]) {
    let mut positions = mapping.iter();
    items.retain(|_| positions.next().is_some_and(Option::is_some));
}

#[cfg(any(feature = "highs", feature = "gurobi"))]
fn add_bounded_columns(
    backend: &mut impl LpMaster,
    columns: &[(f64, &[(usize, f64)])],
    upper: f64,
) -> Result<std::ops::Range<usize>> {
    let added = backend.add_columns(columns)?;
    if upper != 1e12 {
        for column in added.clone() {
            backend.set_upper(column, upper)?;
        }
    }
    Ok(added)
}
