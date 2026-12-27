//! Backward substitution of arc-local numeric updates into suffix costs and windows.
use super::super::{finite, AffineBound, Result, StateValues};
use super::NumericOperation;

#[derive(Clone, Debug, PartialEq)]
pub(in super::super) struct BackwardAffineMap {
    /// Each dependent slot and its transformed window, in increasing slot order.
    dependencies: Vec<(usize, AffineBound)>,
    pub(in super::super) offsets: Vec<f64>,
    pub(in super::super) coefficients: Vec<f64>,
    pub(in super::super) constant: f64,
}
impl BackwardAffineMap {
    pub(in super::super) fn prepare(
        operations: &[NumericOperation],
        slots: usize,
        scale: f64,
        deferred: bool,
    ) -> Result<Self> {
        let mut dependencies: Vec<(usize, AffineBound)> = Vec::new();
        let mut offsets = vec![0.; slots];
        let mut coefficients = vec![0.; slots];
        let mut constant = 0.;
        for operation in operations {
            match *operation {
                NumericOperation::Cumulative {
                    slot,
                    increment,
                    weight,
                    cost_coefficient,
                } => {
                    offsets[slot] = finite(offsets[slot] + increment)?;
                    let scaled_weight = finite(finite(scale * cost_coefficient)? * weight)?;
                    // Each cumulative descriptor owns an independent additive slot.
                    coefficients[slot] = finite(coefficients[slot] + scaled_weight)?;
                    constant = finite(constant + finite(scaled_weight * offsets[slot])?)?;
                }
                NumericOperation::PiecewiseLinear { .. }
                | NumericOperation::BaseMap { .. }
                | NumericOperation::StateCost { .. } => {}
                NumericOperation::Dependent {
                    slot,
                    parent,
                    offset,
                    factor,
                    bounds,
                } => {
                    if deferred {
                        continue;
                    }
                    let mut row = StateValues::filled(slots, 0.);
                    row[slot] = 1.;
                    // The parent's row is either its earlier bound or a unit vector.
                    // Adding to +0 preserves the dense sum's signed-zero behavior.
                    match dependencies.binary_search_by_key(&parent, |(slot, _)| *slot) {
                        Ok(index) => {
                            let parent_row = &dependencies[index].1.coefficients;
                            for (value, &coefficient) in row[..=parent].iter_mut().zip(parent_row) {
                                *value = 0. + finite(factor * coefficient)?;
                            }
                        }
                        Err(_) => row[parent] = 0. + factor,
                    }
                    offsets[slot] = finite(
                        offsets[slot] + finite(offset + finite(factor * offsets[parent])?)?,
                    )?;
                    dependencies.push((
                        slot,
                        AffineBound {
                            coefficients: row,
                            offset: offsets[slot],
                            bounds,
                        },
                    ));
                }
            }
        }
        Ok(Self {
            dependencies,
            offsets,
            coefficients,
            constant,
        })
    }

    pub(in super::super) fn entry_bounds(&self) -> impl ExactSizeIterator<Item = &AffineBound> {
        self.dependencies.iter().map(|(_, bound)| bound)
    }

    /// Add the suffix coefficients after substituting this arc's linear map.
    pub(in super::super) fn add_suffix_coefficients(
        &self,
        target: &mut [f64],
        suffix: &[f64],
    ) -> Result<()> {
        // The diagonal is one. Each remaining contribution to column j comes
        // from a later slot, in the same order as a dense column product.
        for (value, &previous) in target.iter_mut().zip(suffix) {
            *value = finite(*value + previous)?;
        }
        for (slot, bound) in &self.dependencies {
            for (value, &factor) in target[..*slot].iter_mut().zip(&bound.coefficients) {
                *value = finite(*value + finite(suffix[*slot] * factor)?)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/graph/coupled/kernel/affine_tests.rs"]
mod tests;
