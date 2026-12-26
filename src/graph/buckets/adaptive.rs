use super::*;

impl BucketGraph {
    /// Refine cells while transferring only surviving physical arcs. Rebuilding
    /// from the physical graph here would silently undo reduced-cost fixing.
    pub fn decrease_steps<const D: usize>(&mut self, g: &Graph<D>) -> Result<()> {
        let old_steps = self.step;
        let mut steps = old_steps;
        for r in 0..self.dimensions {
            steps[r] = if self.dimensions == 1 {
                (old_steps[r] * 5. + 0.5).floor() / 10.
            } else {
                (old_steps[r] * 10. / 1.4 + 0.5).floor() / 10.
            };
        }
        if steps[..self.dimensions].iter().any(|&s| s <= 0.) {
            return Err(invalid("bucket step cannot be refined further"));
        }
        // Reject invalid geometry before replacing either directional graph or
        // its shared indexing strides. A failed round must remain reusable.
        let layout = self.bucket_layout(steps)?;
        // Old cells are indexed with the old grid's own row width, built with
        // +1e-6. Native recomputes it without, which skips a row when
        // (ub - lb)/step rounds just below an integer and loses arcs.
        let old_stride = self.stride.clone();
        let mut selected = vec![false; g.arcs.len()];
        self.step = steps;
        for forward in [true, false] {
            if !forward && !self.bidirectional {
                continue;
            }
            let old = self.regenerate_retaining_buckets(forward, &layout);
            // Group once in canonical order. Each refined bucket only needs
            // to inspect arcs incident to its vertex in this direction.
            let mut incident = vec![Vec::new(); self.order.len()];
            for &physical in &self.arc_order {
                let arc = &g.arcs[physical];
                let vertex = if forward { arc.tail } else { arc.head };
                incident[self.internal[vertex]].push(physical);
            }
            let mut identity = 0;
            for (v, order) in incident.iter().enumerate() {
                let count = self.direction(forward).buckets[v].len();
                for k in 0..count {
                    let point = self.direction(forward).corners[v][k];
                    let old_row = old_stride[v][1].max(1);
                    let origin = if forward {
                        point[0] - (self.lower[v][0] - 1e-6)
                    } else {
                        self.upper[v][0] + 1e-6 - point[0]
                    };
                    let mut index = (origin / old_steps[0]).floor() as usize;
                    if self.dimensions == 2 {
                        let origin = if forward {
                            point[1] - (self.lower[v][1] - 1e-6)
                        } else {
                            self.upper[v][1] + 1e-6 - point[1]
                        };
                        index += ((origin / old_steps[1]).floor() as usize) * old_row;
                    }
                    let bound0 = if forward {
                        (point[0] + self.step[0] - 1e-6).min(self.upper[v][0])
                    } else {
                        (point[0] - self.step[0] + 1e-6).max(self.lower[v][0])
                    };
                    let bound1 = if forward {
                        (point[1] + self.step[1] - 1e-6).min(self.upper[v][1])
                    } else {
                        (point[1] - self.step[1] + 1e-6).max(self.lower[v][1])
                    };
                    let within = if self.dimensions == 1 {
                        index
                    } else {
                        index % old_row
                    };
                    let origin0 = if forward {
                        self.lower[v][0] + within as f64 * old_steps[0]
                    } else {
                        self.upper[v][0] - within as f64 * old_steps[0]
                    };
                    let mut run1 = if forward {
                        self.lower[v][1] + (index / old_row) as f64 * old_steps[1]
                    } else {
                        self.upper[v][1] - (index / old_row) as f64 * old_steps[1]
                    };
                    let mut base = index;
                    loop {
                        let mut coord = origin0;
                        let mut scan = base;
                        loop {
                            if let Some(bucket) = old[v].get(scan) {
                                for arc in &bucket.arcs {
                                    if arc.jump.is_none() {
                                        selected[arc.physical] = true;
                                    }
                                }
                            }
                            coord = if forward {
                                coord + old_steps[0]
                            } else {
                                coord - old_steps[0]
                            };
                            if !coord.is_finite()
                                || if forward {
                                    bound0 <= coord - 1e-7
                                } else {
                                    coord + 1e-7 <= bound0
                                }
                            {
                                break;
                            }
                            scan += 1;
                        }
                        if self.dimensions != 2 {
                            break;
                        }
                        run1 = if forward {
                            run1 + old_steps[1]
                        } else {
                            run1 - old_steps[1]
                        };
                        base += old_row;
                        if base >= old[v].len()
                            || !run1.is_finite()
                            || if forward {
                                bound1 <= run1 - 1e-7
                            } else {
                                run1 + 1e-7 <= bound1
                            }
                        {
                            break;
                        }
                    }
                    for &physical in order {
                        if !std::mem::take(&mut selected[physical]) {
                            continue;
                        }
                        let mut arc = BucketArc {
                            id: identity,
                            from: BucketId {
                                vertex: v,
                                bucket: k,
                            },
                            physical,
                            jump: None,
                            flags: 0,
                        };
                        identity += 1;
                        arc.flags = self.flags(g, forward, &arc);
                        if arc.flags != 0 {
                            self.direction_mut(forward).buckets[v][k].arcs.push(arc);
                        }
                    }
                }
            }
            self.direction_mut(forward).arc_counter = identity;
            // regenerateBuckets after a step change only scales the preceding
            // depths below: createBucketGraph's depth initialization (the
            // maximum with the new graph's chain depth) does not run here.
            self.order_components_preserving_depth(g, forward)?;
            self.refresh_counts(g, forward);
            self.regenerate_jumps(g, forward);
            let factor = if self.dimensions == 1 { 2. } else { 1.4 };
            for depth in &mut self.direction_mut(forward).depth {
                *depth = if *depth < 1 {
                    1
                } else {
                    (*depth as f64 * factor) as i32
                };
            }
        }
        self.issue_step_version();
        if self.bidirectional {
            self.backward_version += 1;
        }
        Ok(())
    }
}
