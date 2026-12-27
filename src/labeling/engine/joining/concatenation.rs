//! Search compatible buckets for each crossing label, tightening the pool
//! cutoff in traversal order. Pair feasibility and costs live in `join`.
use super::*;

impl<const D: usize> LabelingEngine<D> {
    pub(in crate::labeling::engine) fn concatenate_crossings(
        &self,
        g: &Graph<D>,
        controls: &Controls,
        started: Instant,
        pool: &mut RoutePool,
        tests: &mut usize,
    ) -> Result<()> {
        let ctx = self.ctx();
        let filter = JoinFilter::new(g, self.consumption_joins);
        let storage = self.storage(self.consumption_joins);
        // Crossing labels share a traversal stack; each traversal resets
        // its contents while retaining capacity from the previous label.
        let mut work = Vec::new();
        let knapsack_lower = self
            .cuts
            .knapsack
            .global_cost_lower_bound()
            .unwrap_or(f64::NEG_INFINITY);
        for internal in 0..self.grid.order.len() {
            let v = self.grid.order[internal];
            let mut cutoff = pool.cutoff(v);
            for &f in &self.forward.crossing[v] {
                let label = self.forward.labels.view(f);
                let mut coordinate = ctx
                    .label_coordinates(g, true, &label)
                    .ok_or_else(|| incomplete("paired crossing coordinate is unavailable"))?;
                if self.consumption_joins {
                    for (r, value) in coordinate[..self.grid.dimensions].iter_mut().enumerate() {
                        *value =
                            (self.grid.upper[internal][r] + self.grid.lower[internal][r]) - *value;
                    }
                }
                let Some(bucket) = self
                    .grid
                    .bucket_id_checked(self.consumption_joins, internal, coordinate)
                    .map_err(|()| incomplete("pricing bucket index overflow"))?
                else {
                    continue;
                };
                let base_key = crate::core::rounding::add_down(label.key(), knapsack_lower)
                    .unwrap_or(f64::NEG_INFINITY);
                let key = ctx.resource_completion_key(
                    g,
                    true,
                    label.coupled_state(),
                    label.presence_state(),
                    base_key,
                );
                work.clear();
                work.push((bucket, 0usize));
                while let Some((k, min)) = work.pop() {
                    let row = &storage.buckets[internal][k];
                    if ctx.completion_sum(key, row.completion_bound(false)) >= cutoff {
                        continue;
                    }
                    if let Some(scan_key) = ctx.bucket_completion(
                        g,
                        true,
                        label,
                        base_key,
                        BucketId {
                            vertex: internal,
                            bucket: k,
                        },
                        row.hot.key.first().copied(),
                        cutoff,
                    ) {
                        let mut rejected = 0u8;
                        for (i, &b) in row.active.iter().enumerate() {
                            // Even rejected lanes must observe the latest cutoff
                            // and count as tests in the original scan order.
                            if ctx.completion_sum(scan_key, row.hot.key[i]) >= cutoff {
                                break;
                            }
                            *tests += 1;
                            if let Some(filter) = &filter {
                                if i % 8 == 0 && row.active.len() - i >= 8 {
                                    rejected =
                                        filter.rejected(label.resources(), &row.hot.resources, i);
                                }
                                let skip = rejected & 1 != 0;
                                rejected >>= 1;
                                if skip {
                                    continue;
                                }
                            }
                            let other = storage.labels.view(b);
                            if let Some(cost) = ctx.join_cost(g, v, label, other) {
                                if cost < cutoff
                                    && controls.max_route_arcs.is_none_or(|limit| {
                                        label
                                            .hops()
                                            .checked_add(other.hops())
                                            .is_some_and(|hops| hops <= limit)
                                    })
                                {
                                    pool.insert(v, cost, 0., (Some(f), Some(b)));
                                    cutoff = pool.cutoff(v);
                                }
                            }
                        }
                    }
                    for p in self.grid.direction(self.consumption_joins).buckets[internal][k]
                        .predecessors
                        .iter()
                        .rev()
                    {
                        if p.bucket.bucket >= min {
                            work.push((p.bucket.bucket, min.max(p.minimum)));
                        }
                    }
                }
            }
            if started.elapsed() > controls.time_limit {
                return Err(incomplete("pricing concatenation time limit exceeded"));
            }
        }
        Ok(())
    }
}

/// Necessary conditions only. Coupled joins can report errors before
/// scalar feasibility is evaluated, so they must keep the full path.
enum JoinFilter {
    Windows,
    Consumption { upper: [f64; 2], initial: [f64; 2] },
}

impl JoinFilter {
    fn new<const D: usize>(g: &Graph<D>, consumption: bool) -> Option<Self> {
        if !cfg!(feature = "simd")
            || g.coupled_kernel().is_some()
            || !matches!(
                g.resources.as_slice(),
                [ResourceKind::Disposable, ResourceKind::Disposable, ..]
            )
        {
            return None;
        }
        Some(if consumption {
            Self::Consumption {
                upper: std::array::from_fn(|r| g.vertices[g.sink].bounds[r].upper + EPSILON),
                initial: std::array::from_fn(|r| {
                    g.initial[r].unwrap_or(g.vertices[g.source].bounds[r].lower)
                }),
            }
        } else {
            Self::Windows
        })
    }

    /// Fixed-width slices let LLVM vectorize comparisons without gather loads.
    /// Match standard_resources_join's operation order, including unordered values.
    #[inline]
    fn rejected<const D: usize>(&self, f: &[f64], columns: &[Vec<f64>; D], start: usize) -> u8 {
        let mut mask = 0;
        for r in 0..2 {
            let values: &[f64; 8] = columns[r][start..start + 8].try_into().unwrap();
            let forward = f[r];
            match self {
                Self::Windows => {
                    for (lane, &value) in values.iter().enumerate() {
                        mask |= ((value + EPSILON < forward) as u8) << lane;
                    }
                }
                Self::Consumption { upper, initial } => {
                    for (lane, &value) in values.iter().enumerate() {
                        mask |= ((upper[r] < forward + value - initial[r]) as u8) << lane;
                    }
                }
            }
        }
        mask
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/labeling/engine/join_filter_tests.rs"]
mod join_filter_tests;
