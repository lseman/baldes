//! Resource-constrained routing graph construction.
use super::*;
impl Instance {
    pub fn graph(&self, ng_size: usize, rounding: Rounding) -> Result<Graph> {
        if !self.has_time_windows() {
            return Err(invalid(
                "the instance has no time windows (CVRPLIB input); solve it as CVRP",
            ));
        }
        self.build_graph(ng_size, rounding, true)
    }
    /// Capacity-only routing: time windows and service times impose no constraints.
    pub fn capacity_graph(&self, ng_size: usize, rounding: Rounding) -> Result<Graph> {
        self.build_graph(ng_size, rounding, false)
    }
    /// Distance in graph time units: `distance * rounding.scale()`, with
    /// `Tenth` computed as HGS does, from the scaled coordinates.
    pub fn graph_distance(&self, i: usize, j: usize, rounding: Rounding) -> f64 {
        let scale = rounding.scale();
        if rounding != Rounding::Tenth || self.distances.is_some() {
            return self.distance(i, j, rounding) * scale;
        }
        let (a, b) = (&self.customers[i], &self.customers[j]);
        let (dx, dy) = (a.x * scale - b.x * scale, a.y * scale - b.y * scale);
        (dx * dx + dy * dy).sqrt().floor()
    }
    fn build_graph(&self, ng_size: usize, rounding: Rounding, time_windows: bool) -> Result<Graph> {
        let scale = rounding.scale();
        let n = self.customers.len() - 1;
        let sink = n + 1;
        let mut graph = Graph::new(n + 2, 2)?;
        // Packing/elementarity IDs belong to customers, not physical vertices.
        // The depots do not occupy an elementarity set.
        for customer in 1..=n {
            graph.add_elementarity_set(&[customer])?;
        }
        self.add_routing_arcs(&mut graph, rounding, time_windows)?;
        for v in 0..=sink {
            let i = if v == sink { 0 } else { v };
            let (ready, due) = if time_windows {
                (
                    self.customers[i].ready * scale,
                    self.customers[i].due * scale,
                )
            } else {
                (0., 1.)
            };
            graph.set_bounds(v, 0, ready, due)?;
            graph.set_bounds(v, 1, 0., self.capacity)?;
            // Only customers have element IDs. Equal distances use customer order.
            if v == 0 || v == sink {
                continue;
            }
            let elements = crate::graph::ng::nearest_elements(n, ng_size, None, |element| {
                self.distance(i, element + 1, rounding)
            });
            graph.set_ng(v, &elements)?;
        }
        graph.edit().initial[0] = Some(if time_windows {
            self.customers[0].ready * scale
        } else {
            0.
        });
        Ok(graph)
    }

    fn add_routing_arcs(
        &self,
        graph: &mut Graph,
        rounding: Rounding,
        time_windows: bool,
    ) -> Result<()> {
        let scale = rounding.scale();
        let n = self.customers.len() - 1;
        let sink = n + 1;
        let mut append = graph.arc_appender();
        let mut add = |u: usize, v: usize| -> Result<()> {
            let j = if v == sink { 0 } else { v };
            let from = &self.customers[u];
            let to = &self.customers[j];
            let d = self.graph_distance(u, j, rounding);
            let travel = if time_windows {
                from.service * scale + d
            } else {
                0.
            };
            if (time_windows && from.ready * scale + travel > to.due * scale + 1e-6)
                || (u != 0 && v != sink && from.demand + to.demand > self.capacity + 1e-6)
            {
                return Ok(());
            }
            append.push(
                u,
                v,
                d / scale,
                d / scale,
                [travel, if v == sink { 0. } else { to.demand }].into(),
            )?;
            Ok(())
        };
        for j in 1..=n {
            add(0, j)?;
            add(j, sink)?;
            for k in 1..=n {
                if j != k {
                    add(j, k)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/inputs/graph/elementarity_tests.rs"]
mod elementarity_tests;
