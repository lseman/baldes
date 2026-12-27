type ComponentOrder = (Vec<BucketId>, Vec<usize>, Vec<Vec<usize>>);

use super::*;

impl BucketGraph {
    pub(super) fn auxiliary<const D: usize>(
        &self,
        g: &Graph<D>,
        forward: bool,
    ) -> Result<ComponentOrder> {
        let d = self.direction(forward);
        let mut ids = vec![];
        let mut offsets = vec![];
        for row in &d.buckets {
            offsets.push(ids.len());
            ids.extend(row.iter().map(|b| b.id));
        }
        let mut edges = vec![vec![]; ids.len()];
        for (source, id) in ids.iter().enumerate() {
            for a in &d.buckets[id.vertex][id.bucket].arcs {
                let physical = &g.arcs[a.physical];
                let target = self.internal[if forward {
                    physical.head
                } else {
                    physical.tail
                }];
                let corner = d.corners[id.vertex][id.bucket];
                let paired = self.paired_vertices.is_some();
                let Some(mut high) = self.project(g, forward, a.physical, corner)? else {
                    continue;
                };
                if paired && self.dimensions == 1 {
                    // Paired states cover an interval, rather than one scalar
                    // cell image. The auxiliary graph retains every destination
                    // cell from the mapped corner to the vertex domain end.
                    let Some(start) = self
                        .bucket_id_checked(forward, target, high)
                        .map_err(|()| crate::incomplete("bucket graph index overflow"))?
                    else {
                        continue;
                    };
                    for k in start..d.corners[target].len() {
                        edges[source].push(offsets[target] + k);
                    }
                    continue;
                }
                if g.has_time_windows() {
                    // Waiting across a gap is monotone but discontinuous.
                    // Bound its image by propagating both cell endpoints.
                    // If the far endpoint is infeasible, use the target hull
                    // as a conservative bound rather than deleting the cell.
                    let mut far = corner;
                    for (r, value) in far.iter_mut().enumerate().take(self.dimensions) {
                        *value = if forward {
                            (*value + self.step[r]).min(self.upper[id.vertex][r])
                        } else {
                            (*value - self.step[r]).max(self.lower[id.vertex][r])
                        };
                        if let Some(jump) = a.jump {
                            let point = d.corners[id.vertex][jump][r];
                            *value = if forward {
                                value.max(point)
                            } else {
                                value.min(point)
                            };
                        }
                    }
                    let far = self
                        .propagate(g, forward, a.physical, far)
                        .unwrap_or(if forward {
                            self.upper[target]
                        } else {
                            self.lower[target]
                        });
                    let (low, high) = if forward { (high, far) } else { (far, high) };
                    let corners = &d.corners[target];
                    for (k, point) in corners.iter().enumerate() {
                        let intersects = (0..self.dimensions).all(|r| {
                            if forward {
                                point[r] + self.step[r] >= low[r] - 1e-6
                                    && point[r] <= high[r] + 1e-6
                            } else {
                                point[r] - self.step[r] <= high[r] + 1e-6
                                    && point[r] >= low[r] - 1e-6
                            }
                        });
                        if intersects {
                            edges[source].push(offsets[target] + k);
                        }
                    }
                    continue;
                }
                let mut low = high;
                let cons = self.consumption[a.physical];
                let lo = self.arc_lower[a.physical];
                let up = self.arc_upper[a.physical];
                if forward {
                    let x = (corner[0] + self.step[0] - 1e-6).min(self.upper[id.vertex][0]);
                    let max0 = lo[0].max(x + cons[0]);
                    if self.dimensions == 1 {
                        high[0] = up[0].min(max0);
                    } else {
                        let (selected, c1) = if up[0] < max0 {
                            (up[0], corner[1])
                        } else {
                            (if low[1] <= up[1] { max0 } else { up[0] }, low[1])
                        };
                        high[0] = lo[0].max(selected + cons[0]);
                        let t1 = (self.step[1] - 1e-6 + c1).min(self.upper[id.vertex][1]);
                        high[1] = up[1];
                        if high[0] <= up[0] {
                            let m = lo[1].max(t1 + cons[1]);
                            if m <= up[1] {
                                high[1] = m;
                            }
                        }
                    }
                } else {
                    low = corner;
                    low[0] = (corner[0] - (self.step[0] - 1e-6)).max(self.lower[id.vertex][0]);
                    let value = low[0].min(up[0]);
                    let mut feasible = lo[0] <= value;
                    if feasible {
                        low[0] = (value - cons[0]).min(self.upper[target][0]);
                        feasible = self.lower[target][0] <= low[0];
                    }
                    if !feasible {
                        low[0] = self.lower[target][0];
                    }
                    if self.dimensions == 2 {
                        if feasible {
                            low[1] = high[1];
                        }
                        low[1] = (low[1] - (self.step[1] - 1e-6)).max(self.lower[id.vertex][1]);
                        low[0] = low[0].min(up[0]);
                        feasible = lo[0] <= low[0];
                        if feasible {
                            low[0] = (low[0] - cons[0]).min(self.upper[target][0]);
                            feasible = self.lower[target][0] <= low[0];
                        }
                        if feasible {
                            let value = low[1].min(up[1]);
                            feasible = lo[1] <= value;
                            if feasible {
                                low[1] = (value - cons[1]).min(self.upper[target][1]);
                                feasible = self.lower[target][1] <= low[1];
                            }
                        }
                        if !feasible {
                            low[1] = self.lower[target][1];
                        }
                    }
                }
                let Some(start) = self
                    .bucket_id_checked(forward, target, if forward { low } else { high })
                    .map_err(|()| crate::incomplete("bucket graph index overflow"))?
                else {
                    continue;
                };
                let corners = &d.corners[target];
                let mut row = start;
                let mut k = start;
                loop {
                    edges[source].push(offsets[target] + k);
                    k += 1;
                    let next_row = if k >= corners.len() {
                        if self.dimensions != 2 {
                            break;
                        }
                        true
                    } else if forward {
                        let end = corners[k][0] - 1e-7;
                        if self.dimensions == 2 {
                            high[0] <= end || corners[row][1] != corners[k][1]
                        } else {
                            if high[0] <= end {
                                break;
                            }
                            false
                        }
                    } else {
                        let end = corners[k][0] + 1e-7;
                        if self.dimensions == 2 {
                            end <= low[0] || corners[k - 1][1] != corners[k][1]
                        } else {
                            if end <= low[0] {
                                break;
                            }
                            false
                        }
                    };
                    if next_row {
                        row += self.stride[target][1];
                        if row < corners.len()
                            && if forward {
                                corners[row][1] - 1e-7 < high[1]
                            } else {
                                low[1] < corners[row][1] + 1e-7
                            }
                        {
                            k = row;
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        Ok((ids, offsets, edges))
    }

    pub(super) fn order_components<const D: usize>(
        &mut self,
        g: &Graph<D>,
        forward: bool,
    ) -> Result<()> {
        self.order_components_impl(g, forward, true)
    }

    pub(super) fn order_components_preserving_depth<const D: usize>(
        &mut self,
        g: &Graph<D>,
        forward: bool,
    ) -> Result<()> {
        self.order_components_impl(g, forward, false)
    }

    fn order_components_impl<const D: usize>(
        &mut self,
        g: &Graph<D>,
        forward: bool,
        update_depth: bool,
    ) -> Result<()> {
        let (ids, offsets, mut edges) = self.auxiliary(g, forward)?;
        if ids.is_empty() {
            return Err(invalid("empty bucket graph"));
        }
        let root = if forward {
            0
        } else {
            offsets[self.order.len() - 1]
        };
        let mut reached = vec![false; ids.len()];
        reached[root] = true;
        let mut stack = vec![root];
        while let Some(i) = stack.pop() {
            for &target in &edges[i] {
                if !reached[target] {
                    reached[target] = true;
                    stack.push(target);
                }
            }
        }
        let dimensions = self.dimensions;
        for (v, &offset) in offsets.iter().enumerate() {
            let stride = self.stride[v][1];
            let mut previous = None;
            for (idx, bucket) in self.direction_mut(forward).buckets[v]
                .iter_mut()
                .enumerate()
            {
                let i = offset + idx;
                bucket.reachable = reached[i];
                bucket.component = None;
                if !bucket.reachable {
                    bucket.arcs.clear();
                }
                let preds = &mut bucket.predecessors;
                preds.clear();
                if dimensions == 1 {
                    // Unreachable cells also need the nearest reachable predecessor
                    // for depth calculation. Only a reachable cell advances it.
                    if let Some(id) = previous {
                        preds.push(Predecessor {
                            bucket: id,
                            minimum: 0,
                        });
                    }
                    if bucket.reachable {
                        previous = Some(bucket.id);
                    }
                } else {
                    grid_predecessors(bucket.id, stride, &reached[offset..], preds);
                }
                if reached[i] {
                    for p in preds {
                        edges[offset + p.bucket.bucket].push(i);
                    }
                }
            }
        }
        // Every added predecessor edge connects two already reachable cells.
        let (component, count) = component_indices(&edges, root);
        let mut components = vec![vec![]; count];
        for (i, &id) in ids.iter().enumerate() {
            if reached[i] {
                let c = count - 1 - component[i];
                self.direction_mut(forward).buckets[id.vertex][id.bucket].component = Some(c);
                components[c].push(id);
            }
        }
        for row in &mut components {
            row.sort_by_key(|id| (id.bucket, id.vertex));
        }
        self.direction_mut(forward).components = components;
        if !update_depth {
            return Ok(());
        }
        let d = self.direction_mut(forward);
        d.depth.resize(d.buckets.len(), 0);
        let mut work = Vec::new();
        for (depth, row) in d.depth.iter_mut().zip(&d.buckets) {
            let Some(last) = row.last() else {
                continue;
            };
            work.push((last.id.bucket, 0usize, 0i32));
            while let Some((k, minimum, level)) = work.pop() {
                *depth = (*depth).max(level);
                for p in &row[k].predecessors {
                    if p.bucket.bucket >= minimum {
                        work.push((p.bucket.bucket, minimum.max(p.minimum), level + 1));
                    }
                }
            }
        }
        Ok(())
    }
}

// Scan two-dimensional rows backwards. A predecessor rules out all
// earlier cells at or to its left, so the next column must be larger.
pub(super) fn grid_predecessors(
    id: BucketId,
    stride: usize,
    reached: &[bool],
    out: &mut Vec<Predecessor>,
) {
    let row = id.bucket / stride;
    let column = id.bucket % stride;
    let mut first = 0;
    for r in (0..=row).rev() {
        let base = r * stride;
        // Exclude the current cell, but allow its column on earlier rows.
        let end = if r == row { column } else { column + 1 };
        if let Some(c) = (first..end).rev().find(|&c| reached[base + c]) {
            out.push(Predecessor {
                bucket: BucketId {
                    vertex: id.vertex,
                    bucket: base + c,
                },
                minimum: 0,
            });
            if c == column {
                break;
            }
            first = c + 1;
        }
        if let Some(p) = out.last_mut() {
            p.minimum = base;
        }
    }
}

// Iterative Tarjan preserves adjacency visitation order without a recursive stack.
pub(super) fn component_indices(edges: &[Vec<usize>], root: usize) -> (Vec<usize>, usize) {
    let n = edges.len();
    let mut index = vec![None; n];
    let mut low = vec![0; n];
    let mut active = vec![];
    let mut component = vec![usize::MAX; n];
    let mut serial = 0;
    let mut count = 0;
    index[root] = Some(serial);
    low[root] = serial;
    serial += 1;
    active.push(root);
    let mut frames = vec![(root, 0usize)];
    while let Some((v, next)) = frames.last_mut() {
        let v = *v;
        if *next < edges[v].len() {
            let w = edges[v][*next];
            *next += 1;
            if index[w].is_none() {
                index[w] = Some(serial);
                low[w] = serial;
                serial += 1;
                active.push(w);
                frames.push((w, 0));
            } else if component[w] == usize::MAX {
                // A discovered vertex without a component is still active.
                low[v] = low[v].min(index[w].unwrap());
            }
        } else {
            frames.pop();
            if low[v] == index[v].unwrap() {
                loop {
                    let w = active.pop().unwrap();
                    component[w] = count;
                    if w == v {
                        break;
                    }
                }
                count += 1;
            }
            if let Some((parent, _)) = frames.last() {
                low[*parent] = low[*parent].min(low[v]);
            }
        }
    }
    (component, count)
}
