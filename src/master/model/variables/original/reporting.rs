//! Reconstruct original-variable activity from generated and fixed columns.
use super::*;
use crate::master::numerics::ExactSum;

struct IndexedColumns<'a, 'path> {
    columns: &'a [OriginalColumn<'path>],
    arc_slots: HashMap<i32, usize>,
    // Slots in column and path order, including every repeated occurrence.
    occurrences: Vec<usize>,
}

#[derive(Default)]
struct ActivitySum {
    upper: ExactSum,
    negative_lower: ExactSum,
}

impl ActivitySum {
    fn add(&mut self, quantity: f64, coefficient: f64) -> Option<()> {
        self.upper.product_upper(quantity, coefficient)?;
        self.negative_lower.product_upper(-quantity, coefficient)
    }

    fn bounds(&self) -> Result<Bounds> {
        let overflow = || invalid("original-variable activity overflow");
        Ok(Bounds {
            lower: -self.negative_lower.upper().ok_or_else(overflow)?,
            upper: self.upper.upper().ok_or_else(overflow)?,
        })
    }
}

// Registration sorts arc associations by physical ID and keeps the last setter.
fn arc_coefficient(associations: &[(i32, f64)], id: i32) -> Option<f64> {
    let index = associations
        .binary_search_by_key(&id, |&(arc, _)| arc)
        .ok()?;
    Some(associations[index].1)
}

impl<'a, 'path> IndexedColumns<'a, 'path> {
    // Invalid input uses scalar evaluation so errors follow registry and path order.
    fn new(columns: &'a [OriginalColumn<'path>], positions: &HashMap<i32, usize>) -> Option<Self> {
        let mut arc_slots = HashMap::new();
        let mut occurrences = Vec::new();
        for column in columns {
            if !column.quantity.is_finite() {
                return None;
            }
            for &arc in column.arcs {
                let next = arc_slots.len();
                let slot = arc_slots.entry(arc).or_insert(next);
                occurrences.push(*slot);
            }
        }
        if arc_slots.keys().any(|id| !positions.contains_key(id)) {
            return None;
        }
        Some(Self {
            columns,
            arc_slots,
            occurrences,
        })
    }

    fn arc_activity(
        &self,
        associations: &[(i32, f64)],
        coefficients: &mut Vec<f64>,
    ) -> Result<Bounds> {
        let mut sum = ActivitySum::default();
        if associations.len() < self.arc_slots.len()
            && !associations
                .iter()
                .any(|(arc, _)| self.arc_slots.contains_key(arc))
        {
            return sum.bounds();
        }
        coefficients.resize(self.arc_slots.len(), 0.);
        for (&arc, &slot) in &self.arc_slots {
            coefficients[slot] = arc_coefficient(associations, arc).unwrap_or(0.);
        }
        let mut occurrences = self.occurrences.iter();
        for column in self.columns {
            for &slot in occurrences.by_ref().take(column.arcs.len()) {
                sum.add(column.quantity, coefficients[slot])
                    .ok_or_else(|| invalid("original-variable activity overflow"))?;
            }
        }
        sum.bounds()
    }
}

impl PricingVariableRegistry {
    /// Enclose an original activity at the reported LP point, including fixed
    /// route copies. This is a primal expression, never a pricing certificate.
    /// Routes must use the compiled model's original physical arc IDs.
    pub fn activity<const D: usize>(
        &self,
        network: i32,
        id: i32,
        output: &Output<D>,
    ) -> Result<Bounds> {
        self.activity_from_columns(
            network,
            id,
            output
                .routes
                .iter()
                .zip(&output.values)
                .map(|(r, &q)| OriginalColumn {
                    network: r.network,
                    arcs: &r.route.arcs,
                    coupled_values: Some(&r.route.coupled_values),
                    quantity: q,
                })
                .chain(output.fixed_routes.iter().map(|f| OriginalColumn {
                    network: f.route.network,
                    arcs: &f.route.route.arcs,
                    coupled_values: Some(&f.route.route.coupled_values),
                    quantity: f.quantity,
                })),
        )
    }

    /// Reconstruct an activity from original physical paths, including restored
    /// tree or enumeration witnesses. Each tuple is (network, arc IDs, quantity).
    pub fn activity_from_paths<'a>(
        &self,
        network: i32,
        id: i32,
        paths: impl IntoIterator<Item = (i32, &'a [i32], f64)>,
    ) -> Result<Bounds> {
        self.activity_from_columns(
            network,
            id,
            paths
                .into_iter()
                .map(|(network, arcs, quantity)| OriginalColumn {
                    network,
                    arcs,
                    coupled_values: None,
                    quantity,
                }),
        )
    }

    /// Enclose a primal expression using selected column values where needed.
    pub fn activity_from_columns<'a>(
        &self,
        network: i32,
        id: i32,
        columns: impl IntoIterator<Item = OriginalColumn<'a>>,
    ) -> Result<Bounds> {
        let variable = self
            .variable(network, id)
            .ok_or_else(|| invalid("unknown original pricing variable"))?;
        self.variable_activity_from_columns(variable, columns)
    }

    /// Compute all registered activities in registry order. An arc expression
    /// disjoint from the witness has exactly zero activity when the network's
    /// physical IDs and quantities are valid.
    pub(in crate::master::model) fn for_each_activity<'a>(
        &self,
        columns: impl IntoIterator<Item = OriginalColumn<'a>>,
        mut report: impl FnMut(&OriginalPricingVariable, Bounds),
    ) -> Result<()> {
        match self.variables.as_slice() {
            [] => return Ok(()),
            [variable] => {
                report(
                    variable,
                    self.variable_activity_from_columns(variable, columns)?,
                );
                return Ok(());
            }
            _ => {}
        }
        let mut networks = HashMap::<i32, Vec<OriginalColumn>>::new();
        for column in columns.into_iter().filter(|column| column.quantity != 0.) {
            if self.arc_positions.contains_key(&column.network) {
                networks.entry(column.network).or_default().push(column);
            }
        }
        let mut coefficients = Vec::new();
        for variables in self.variables.chunk_by(|a, b| a.network == b.network) {
            let network = variables[0].network;
            let columns = networks.get(&network).map_or(&[][..], Vec::as_slice);
            let mut arc_variables = variables
                .iter()
                .filter(|v| v.accumulated_resource.is_none());
            let index = if !columns.is_empty() && arc_variables.nth(1).is_some() {
                IndexedColumns::new(columns, &self.arc_positions[&network])
            } else {
                None
            };
            for variable in variables {
                let bounds = match (&index, variable.accumulated_resource) {
                    (Some(index), None) => index.arc_activity(&variable.arcs, &mut coefficients)?,
                    _ => self.variable_activity_from_columns(variable, columns.iter().copied())?,
                };
                report(variable, bounds);
            }
        }
        Ok(())
    }

    fn variable_activity_from_columns<'a>(
        &self,
        variable: &OriginalPricingVariable,
        columns: impl IntoIterator<Item = OriginalColumn<'a>>,
    ) -> Result<Bounds> {
        let network = variable.network;
        let arc_positions = &self.arc_positions[&network];
        let mut sum = ActivitySum::default();
        for OriginalColumn {
            arcs,
            coupled_values,
            quantity,
            ..
        } in columns
            .into_iter()
            .filter(|column| column.network == network && column.quantity != 0.)
        {
            if let Some(resource) = variable.accumulated_resource {
                let source = &self.activity_sources[&network];
                let path = arcs
                    .iter()
                    .map(|id| {
                        arc_positions.get(id).copied().ok_or_else(|| {
                            invalid("original activity uses an unknown physical arc")
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let value = if matches!(
                    source.kernel.definitions().get(resource),
                    Some(crate::graph::coupled::CoupledResource::PairedFront { .. })
                ) {
                    let selected = coupled_values.ok_or_else(|| {
                        invalid("paired activity reporting requires selected column values")
                    })?;
                    let matches = if source.kernel.machine_paired_join_complete() {
                        match selected {
                            [(index, value)]
                                if source.kernel.retained_paired_machine_resource()
                                    == Some(*index) =>
                            {
                                (source.recorded_match)(&path, *value)?
                            }
                            _ => false,
                        }
                    } else {
                        source.kernel.selected_paired_values(&path)?.as_deref() == Some(selected)
                    };
                    if !matches {
                        return Err(invalid("paired activity column values do not match the compiled resource program"));
                    }
                    selected
                        .iter()
                        .find(|(index, _)| *index == resource)
                        .map(|(_, value)| *value)
                        .ok_or_else(|| invalid("missing selected paired value"))?
                } else {
                    source.kernel.accumulated_activity(resource, &path)?
                };
                sum.add(quantity, value)
                    .ok_or_else(|| invalid("original activity overflow"))?;
                continue;
            }
            for arc in arcs {
                let coefficient = match arc_coefficient(&variable.arcs, *arc) {
                    Some(value) => value,
                    None if arc_positions.contains_key(arc) => 0.,
                    None => {
                        return Err(invalid(
                            "original-variable activity uses an unknown physical arc",
                        ));
                    }
                };
                sum.add(quantity, coefficient)
                    .ok_or_else(|| invalid("original-variable activity overflow"))?;
            }
        }
        sum.bounds()
    }
}
