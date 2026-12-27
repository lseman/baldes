use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct RowLayout {
    stride: [usize; 2],
    count: usize,
}

impl BucketGraph {
    pub(super) fn bucket_layout(&self, steps: [f64; 2]) -> Result<Vec<RowLayout>> {
        if steps[..self.dimensions]
            .iter()
            .any(|s| !s.is_finite() || *s <= 0.)
        {
            return Err(invalid("positive finite bucket step required"));
        }
        let mut layout = vec![RowLayout::default(); self.order.len()];
        for (v, row) in layout.iter_mut().enumerate() {
            if self.paired_vertices.as_ref().is_some_and(|known| !known[v]) {
                continue;
            }
            let mut total = 1usize;
            for (r, &step) in steps.iter().enumerate().take(self.dimensions) {
                if self.lower[v][r] > self.upper[v][r] + 1e-6 {
                    return Err(invalid("bucket lower exceeds upper bound"));
                }
                let cells = (((self.upper[v][r] + 1e-6) - self.lower[v][r]) / step).floor() + 1.;
                if !cells.is_finite() || cells < 1. || cells > i32::MAX as f64 {
                    return Err(invalid("bucket count overflow"));
                }
                row.stride[r] = total;
                total = total
                    .checked_mul(cells as usize)
                    .ok_or_else(|| invalid("bucket count overflow"))?;
            }
            if total > i32::MAX as usize {
                return Err(invalid("bucket count overflow"));
            }
            row.count = total;
        }
        Ok(layout)
    }

    pub fn propagate<const D: usize>(
        &self,
        g: &Graph<D>,
        forward: bool,
        physical: usize,
        q: [f64; 2],
    ) -> Option<[f64; 2]> {
        self.propagate_with_axis(g, forward, physical, q, None)
    }

    /// Project the bound paired axis with its prepared function, leaving any
    /// independent scalar axes to ordinary resource propagation.
    pub(crate) fn project<const D: usize>(
        &self,
        g: &Graph<D>,
        forward: bool,
        physical: usize,
        q: [f64; 2],
    ) -> Result<Option<[f64; 2]>> {
        let Some(kernel) = g.coupled_kernel().filter(|kernel| {
            self.paired_vertices.is_some() && kernel.machine_paired_join_complete()
        }) else {
            return Ok(self.propagate(g, forward, physical, q));
        };
        let tail = self.internal[g.arcs[physical].tail];
        let Some(value) = kernel.paired_bucket_arrival(
            physical,
            forward,
            q[0],
            [self.lower[tail][0], self.upper[tail][0]],
            [self.arc_lower[physical][0], self.arc_upper[physical][0]],
        )?
        else {
            return Ok(None);
        };
        Ok(self.propagate_with_axis(g, forward, physical, q, Some((0, value))))
    }

    /// Propagate scalar axes while an owning coupled resource supplies one
    /// already-propagated coordinate. The replaced axis is not tested against
    /// an unrelated scalar increment before that replacement.
    pub(crate) fn propagate_with_axis<const D: usize>(
        &self,
        g: &Graph<D>,
        forward: bool,
        physical: usize,
        mut q: [f64; 2],
        replacement: Option<(usize, f64)>,
    ) -> Option<[f64; 2]> {
        let a = &g.arcs[physical];
        let tail = self.internal[a.tail];
        for (r, resource) in q[..self.dimensions].iter_mut().enumerate() {
            if let Some((axis, value)) = replacement {
                if axis == r {
                    if !value.is_finite() {
                        return None;
                    }
                    *resource = value;
                    continue;
                }
            }
            if self
                .resource_slots
                .get(r)
                .is_some_and(|&slot| g.resource_has_time_windows(slot))
            {
                let slot = self.resource_slots[r];
                *resource = crate::labeling::extend_resource(g, a, slot, *resource, forward)?;
                if !forward && self.tightened_arrival_upper && a.tail != g.source {
                    *resource = resource.min(self.upper[tail][r]);
                }
                continue;
            }
            if forward {
                *resource += self.consumption[physical][r];
                if *resource < self.arc_lower[physical][r] {
                    *resource = self.arc_lower[physical][r];
                }
                if *resource > self.arc_upper[physical][r] {
                    return None;
                }
            } else {
                if *resource > self.arc_upper[physical][r] {
                    *resource = self.arc_upper[physical][r];
                }
                if *resource < self.arc_lower[physical][r] {
                    return None;
                }
                *resource -= self.consumption[physical][r];
                if *resource > self.upper[tail][r] {
                    *resource = self.upper[tail][r];
                }
                if *resource < self.lower[tail][r] {
                    return None;
                }
            }
        }
        Some(q)
    }

    pub fn flags<const D: usize>(&self, g: &Graph<D>, forward: bool, a: &BucketArc) -> u8 {
        let d = self.direction(forward);
        let physical = &g.arcs[a.physical];
        let target = self.internal[if forward {
            physical.head
        } else {
            physical.tail
        }];
        if self
            .paired_vertices
            .as_ref()
            .is_some_and(|known| !known[target])
        {
            return 0;
        }
        let mut q = d.corners[a.from.vertex][a.from.bucket];
        if let Some(jump) = a.jump {
            for (r, resource) in q[..self.dimensions].iter_mut().enumerate() {
                let x = d.corners[a.from.vertex][jump][r];
                if forward {
                    *resource = resource.max(x);
                } else {
                    *resource = resource.min(x);
                }
            }
        }
        let Ok(Some(q)) = self.project(g, forward, a.physical, q) else {
            return 0;
        };
        // A backward projection can cross an arbitrarily large window gap
        // inside one input cell. `q - step` is not a lower image bound;
        // retain both phase flags and let actual label resources choose.
        if !forward && g.has_time_windows() && self.paired_vertices.is_none() {
            return 3;
        }
        let border = self.middle + 1e-6;
        if forward {
            let c = d.corners[a.from.vertex][a.from.bucket][0];
            u8::from(c <= border) | if self.step[0] + c > border { 2 } else { 0 }
        } else {
            u8::from(q[0] > border) | if q[0] - self.step[0] <= border { 2 } else { 0 }
        }
    }

    pub fn move_middle<const D: usize>(&mut self, g: &Graph<D>, forward: bool) {
        let m = if forward {
            self.middle + (self.upper[self.order.len() - 1][0] - self.middle) * 0.05
        } else {
            self.middle - (self.middle - self.lower[0][0]) * 0.05
        };
        self.middle = (m * 10. + 0.5).floor() / 10.;
        for direction in [true, false] {
            if !direction && !self.bidirectional {
                continue;
            }
            let flags: Vec<_> = self
                .direction(direction)
                .buckets
                .iter()
                .flat_map(|row| row.iter().flat_map(|b| b.arcs.iter()))
                .map(|a| self.flags(g, direction, a))
                .collect();
            // No arcs are inserted or removed while flags are computed, so
            // the same traversal can assign them without per-bucket ID scans.
            for (arc, flags) in self
                .direction_mut(direction)
                .buckets
                .iter_mut()
                .flat_map(|row| row.iter_mut().flat_map(|b| b.arcs.iter_mut()))
                .zip(flags)
            {
                arc.flags = flags;
            }
        }
    }

    // Both directions share the validated layout. Return the replaced rows
    // so refinement can transfer reduced-cost fixings.
    pub(super) fn regenerate_retaining_buckets(
        &mut self,
        forward: bool,
        layout: &[RowLayout],
    ) -> Vec<Vec<Bucket>> {
        let mut rows = Vec::with_capacity(layout.len());
        let mut corners = Vec::with_capacity(layout.len());
        for (v, row_layout) in layout.iter().enumerate() {
            if forward {
                self.stride[v] = row_layout.stride;
            }
            let lo = self.lower[v];
            let up = self.upper[v];
            let total = row_layout.count;
            let mut row = Vec::with_capacity(total);
            let mut points = Vec::with_capacity(total);
            let mut q = if forward { lo } else { up };
            for k in 0..total {
                row.push(Bucket {
                    id: BucketId {
                        vertex: v,
                        bucket: k,
                    },
                    component: None,
                    reachable: true,
                    predecessors: vec![],
                    arcs: vec![],
                });
                q[0] = round8(q[0]);
                if self.dimensions == 2 {
                    q[1] = round8(q[1]);
                }
                points.push(q);
                if forward {
                    q[0] += self.step[0];
                    if (up[0] + 1e-6).partial_cmp(&q[0]) != Some(std::cmp::Ordering::Greater) {
                        q[0] = lo[0];
                        if self.dimensions == 2 {
                            q[1] += self.step[1];
                            if (up[1] + 1e-6).partial_cmp(&q[1])
                                != Some(std::cmp::Ordering::Greater)
                            {
                                q[1] = lo[1];
                            }
                        }
                    }
                } else {
                    q[0] -= self.step[0];
                    if q[0] <= lo[0] - 1e-6 {
                        q[0] = up[0];
                        if self.dimensions == 2 {
                            q[1] -= self.step[1];
                            if q[1] <= lo[1] - 1e-6 {
                                q[1] = up[1];
                            }
                        }
                    }
                }
            }
            rows.push(row);
            corners.push(points);
        }
        let d = self.direction_mut(forward);
        let previous = std::mem::replace(&mut d.buckets, rows);
        d.corners = corners;
        previous
    }

    pub fn rebuild<const D: usize>(&mut self, g: &Graph<D>, forward: bool) -> Result<()> {
        let layout = self.bucket_layout(self.step)?;
        self.rebuild_with_layout(g, forward, &layout)
    }

    pub(super) fn rebuild_with_layout<const D: usize>(
        &mut self,
        g: &Graph<D>,
        forward: bool,
        layout: &[RowLayout],
    ) -> Result<()> {
        self.regenerate_retaining_buckets(forward, layout);
        let mut counter = 0;
        for position in 0..self.arc_order.len() {
            let index = self.arc_order[position];
            let arc = &g.arcs[index];
            let v = self.internal[if forward { arc.tail } else { arc.head }];
            let count = self.direction(forward).buckets[v].len();
            for k in 0..count {
                let id = counter;
                counter += 1;
                let entry = BucketArc {
                    id,
                    from: BucketId {
                        vertex: v,
                        bucket: k,
                    },
                    physical: index,
                    jump: None,
                    flags: 0,
                };
                let flags = self.flags(g, forward, &entry);
                if flags != 0 {
                    self.direction_mut(forward).buckets[v][k]
                        .arcs
                        .push(BucketArc { flags, ..entry });
                }
            }
        }
        self.direction_mut(forward).arc_counter = counter;
        self.order_components(g, forward)?;
        self.refresh_counts(g, forward);
        Ok(())
    }

    pub(super) fn refresh_counts<const D: usize>(&mut self, g: &Graph<D>, forward: bool) {
        // Both directions use the original outgoing degree, including
        // excluded physical arcs, as the denominator for fixing statistics.
        let mut degrees = vec![0usize; g.vertices.len()];
        for arc in &g.arcs {
            degrees[arc.tail] += 1;
        }
        let mut current = 0;
        let mut maximum = 0;
        for (&vertex, row) in self.order.iter().zip(&self.direction(forward).buckets) {
            let degree = degrees[vertex];
            for bucket in row.iter().filter(|b| b.reachable) {
                current += bucket.arcs.len();
                maximum += degree;
            }
        }
        let d = self.direction_mut(forward);
        d.current_arcs = current;
        d.maximum_arcs = maximum;
    }
    pub fn ensure_backward<const D: usize>(&mut self, g: &Graph<D>) -> Result<()> {
        if self.backward.buckets.is_empty() {
            self.rebuild(g, false)?;
            self.regenerate_jumps(g, false);
        }
        Ok(())
    }
}
