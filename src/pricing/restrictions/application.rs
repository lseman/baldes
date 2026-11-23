//! Apply route restrictions to the graph and retained pricing state.
use super::super::*;

impl<const D: usize> Solver<D> {
    pub fn ryan_foster_constraints(&self) -> &[restrictions::RyanFosterConstraint] {
        &self.ryan_foster
    }
    /// Install original arcs fixed to zero at this node. Indices address
    /// `graph.arcs`, not physical IDs. Descendants inherit the restriction.
    /// Active resource branches also apply. Replacing the combined domain
    /// with a weaker one discards the restricted enumeration.
    pub fn set_forbidden_arcs(&mut self, arcs: Vec<usize>) -> Result<()> {
        let mut next = vec![false; self.graph.arcs.len()];
        for a in arcs {
            *next
                .get_mut(a)
                .ok_or_else(|| invalid("forbidden arc index"))? = true;
        }
        self.resource_branches.overlay(&self.graph, &mut next)?;
        if next == self.forbidden_arcs {
            return Ok(());
        }
        let weaker = self
            .forbidden_arcs
            .iter()
            .enumerate()
            .any(|(a, &b)| b && !next.get(a).copied().unwrap_or(false));
        if weaker {
            self.restore_arcs();
        } else {
            // New labels must be built in the restricted domain. Existing
            // reduced-cost bucket fixing remains valid for descendants.
            if let Some(engine) = &mut self.engine {
                if engine.consumption_joins {
                    self.engine = None;
                    self.prepared = None;
                } else {
                    engine.forbidden_arcs = next.clone();
                    *engine = engine.fork_for_node();
                }
            }
            if let Some(universe) = &mut self.enumeration {
                universe.paths.retain(|p| p.arcs.iter().all(|&a| !next[a]));
            }
        }
        self.forbidden_arcs = next;
        Ok(())
    }
    /// Install the current node's complete branch list. Fixed bucket arcs are
    /// valid for descendants; dual-dependent labels and enumeration filters refresh.
    pub fn set_ryan_foster(
        &mut self,
        constraints: Vec<restrictions::RyanFosterConstraint>,
    ) -> Result<()> {
        let prepared = restrictions::RyanFosterResources::prepare_arc_sets(
            &self.graph,
            &constraints,
            &self.arc_set_branches,
        )?;
        if constraints != self.ryan_foster {
            if !self.ryan_foster.iter().all(|c| constraints.contains(c)) {
                self.restore_arcs();
            }
            if let Some(engine) = &mut self.engine {
                engine.branching = prepared;
                engine.half_ready = false;
                engine.full_ready = false;
            }
            self.ryan_foster = constraints;
            if let Some(e) = &mut self.enumeration {
                let g = &self.graph;
                let rules = &self.ryan_foster;
                e.paths.retain(|p| {
                    rules.iter().all(|c| {
                        c.satisfied_by(
                            std::iter::once(g.source).chain(p.arcs.iter().map(|&a| g.arcs[a].head)),
                        )
                    })
                });
            }
        }
        Ok(())
    }

    /// Install branch restrictions expressed as packing-set arc membership.
    /// Changing them rebuilds labels and any retained route universe because
    /// prior path coalescing may have discarded distinct arc sequences.
    pub fn set_arc_set_branches(
        &mut self,
        constraints: Vec<restrictions::ArcSetConstraint>,
    ) -> Result<()> {
        restrictions::RyanFosterResources::prepare_arc_sets(
            &self.graph,
            &self.ryan_foster,
            &constraints,
        )?;
        if constraints != self.arc_set_branches {
            self.restore_arcs();
            self.arc_set_branches = constraints;
        }
        Ok(())
    }
}
