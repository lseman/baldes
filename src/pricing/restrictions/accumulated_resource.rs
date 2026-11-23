//! Arc-head accumulated-resource window restrictions.
use crate::{graph::Window, invalid, pricing::Solver, Graph, Result};

/// Restrict the resource at an arc's head, after consumption and waiting.
/// Both sides include `boundary()`, so their union covers every finite schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccumulatedResourceBranch {
    pub arc: i32,
    pub resource: usize,
    /// Stored threshold. The effective split is `threshold - THRESHOLD_OFFSET`.
    pub threshold: f64,
    /// Upper side: resource >= boundary(); otherwise resource <= boundary().
    pub upper: bool,
}
impl AccumulatedResourceBranch {
    /// Offset of a stored threshold from its effective resource boundary.
    pub const THRESHOLD_OFFSET: f64 = 1e-6;

    pub fn boundary(&self) -> f64 {
        self.threshold - Self::THRESHOLD_OFFSET
    }

    /// Membership at the arc head, after consumption and waiting.
    pub fn satisfied_by(&self, quantity: f64) -> bool {
        quantity.is_finite()
            && self.threshold.is_finite()
            && if self.upper {
                quantity >= self.boundary()
            } else {
                quantity <= self.boundary()
            }
    }

    pub(crate) fn window_at<const D: usize>(
        &self,
        graph: &Graph<D>,
        position: usize,
    ) -> Result<Option<crate::graph::Window>> {
        if self.resource >= graph.resources.len() || !self.threshold.is_finite() {
            return Err(invalid("accumulated-resource branch coordinate/threshold"));
        }
        let arc = graph
            .arcs
            .get(position)
            .filter(|a| a.id == self.arc)
            .ok_or_else(|| invalid("accumulated-resource branch arc ID"))?;
        let mut window = *graph
            .vertices
            .get(arc.head)
            .and_then(|v| v.bounds.get(self.resource))
            .ok_or_else(|| invalid("accumulated-resource branch head bounds"))?;
        if let Some(w) = arc
            .bounds
            .get(self.resource)
            .ok_or_else(|| invalid("accumulated-resource branch arc bounds"))?
        {
            window.lower = window.lower.max(w.lower);
            window.upper = window.upper.min(w.upper);
        }
        if self.upper {
            window.lower = window.lower.max(self.boundary());
        } else {
            window.upper = window.upper.min(self.boundary());
        }
        Ok((window.lower <= window.upper).then_some(window))
    }
}

#[derive(Clone, Copy, Debug)]
enum ResourceBranchUndo {
    Window(Option<Window>),
    Forbidden,
}

#[derive(Clone, Debug, Default)]
pub(in crate::pricing) struct ResourceBranches {
    rules: Vec<AccumulatedResourceBranch>,
    undo: Vec<(usize, ResourceBranchUndo)>,
    // Present only while an empty window overrides the explicit mask.
    explicit_mask: Option<Vec<bool>>,
}

impl ResourceBranches {
    // The graph can be edited between public calls. Verify the saved position
    // and recover by physical ID if the caller reordered its arcs.
    fn position<const D: usize>(&self, graph: &Graph<D>, index: usize) -> Result<usize> {
        let position = self.undo[index].0;
        let id = self.rules[index].arc;
        if graph.arcs.get(position).is_some_and(|arc| arc.id == id) {
            return Ok(position);
        }
        graph
            .arcs
            .iter()
            .position(|a| a.id == id)
            .ok_or_else(|| invalid("unknown accumulated-resource branch arc"))
    }

    pub(super) fn overlay<const D: usize>(
        &mut self,
        graph: &Graph<D>,
        next: &mut [bool],
    ) -> Result<()> {
        if self.explicit_mask.is_some() {
            let explicit = next.to_vec();
            for (i, (_, change)) in self.undo.iter().enumerate() {
                if matches!(change, ResourceBranchUndo::Forbidden) {
                    next[self.position(graph, i)?] = true;
                }
            }
            // Clearing the branches must reveal the latest explicit mask even
            // when the combined domain stays the same.
            self.explicit_mask = Some(explicit);
        }
        Ok(())
    }
}

impl<const D: usize> Solver<D> {
    pub fn accumulated_resource_branches(&self) -> &[AccumulatedResourceBranch] {
        &self.resource_branches.rules
    }
    /// Install a head-resource window in the physical graph. The existing
    /// forward/backward extension, joins, replay and enumeration enforce it.
    pub fn add_accumulated_resource_branch(
        &mut self,
        constraint: AccumulatedResourceBranch,
    ) -> Result<usize> {
        let position = self
            .graph
            .arcs
            .iter()
            .position(|a| a.id == constraint.arc)
            .ok_or_else(|| invalid("accumulated-resource branch arc ID"))?;
        self.add_accumulated_resource_branch_at(constraint, position)
    }

    pub(crate) fn add_accumulated_resource_branch_at(
        &mut self,
        constraint: AccumulatedResourceBranch,
        position: usize,
    ) -> Result<usize> {
        let change = if let Some(window) = constraint.window_at(&self.graph, position)? {
            let bounds = &mut self.graph.edit().arcs[position].bounds[constraint.resource];
            ResourceBranchUndo::Window(bounds.replace(window))
        } else {
            self.resource_branches
                .explicit_mask
                .get_or_insert_with(|| self.forbidden_arcs.clone());
            self.forbidden_arcs.resize(self.graph.arcs.len(), false);
            self.forbidden_arcs[position] = true;
            ResourceBranchUndo::Forbidden
        };
        let id = self.resource_branches.rules.len();
        self.resource_branches.rules.push(constraint);
        self.resource_branches.undo.push((position, change));
        self.restore_arcs();
        Ok(id)
    }

    /// Restore the preceding resource windows and the current explicit arc exclusions.
    pub fn clear_accumulated_resource_branches(&mut self) -> Result<()> {
        let branches = &mut self.resource_branches;
        // Resolve every edit first so a missing arc leaves the branch intact.
        let mut positions = Vec::with_capacity(branches.rules.len());
        for (i, rule) in branches.rules.iter().enumerate() {
            let p = branches.position(&self.graph, i)?;
            if rule.resource >= self.graph.arcs[p].bounds.len() {
                return Err(invalid("accumulated-resource branch arc bounds"));
            }
            positions.push(p);
        }
        for (i, p) in positions.into_iter().enumerate().rev() {
            if let ResourceBranchUndo::Window(original) = branches.undo[i].1 {
                self.graph.edit().arcs[p].bounds[branches.rules[i].resource] = original;
            }
        }
        branches.rules.clear();
        branches.undo.clear();
        if let Some(explicit) = branches.explicit_mask.take() {
            self.forbidden_arcs = explicit;
        }
        self.restore_arcs();
        Ok(())
    }
}
