use super::*;

impl BucketGraph {
    pub fn prepare<const D: usize>(
        g: &Graph<D>,
        steps: impl AsRef<[f64]>,
        target_buckets: i32,
        bidirectional: bool,
    ) -> Result<Self> {
        g.validate()?;
        let steps = steps.as_ref();
        if target_buckets <= 0 {
            return Err(invalid("positive bucket count required"));
        }
        let mut order = vec![g.source];
        order.extend(
            (0..g.vertices.len())
                .rev()
                .filter(|&v| v != g.source && v != g.sink),
        );
        order.push(g.sink);
        let mut internal = vec![0; order.len()];
        for (i, &v) in order.iter().enumerate() {
            internal[v] = i;
        }
        // Halfway bounds require a nondecreasing axis. A signed equality
        // resource stays on each label, even when it cannot index the grid.
        let disposable = g.main_disposable_resource();
        let preferred = g.main_resource.or(disposable).unwrap_or(0);
        let main = if g.resources.get(preferred) == Some(&crate::graph::ResourceKind::Equality)
            && g.arcs.iter().all(|arc| arc.consumption[preferred] >= 0.)
        {
            Some(preferred)
        } else {
            disposable
        };
        let mut resource_slots: Vec<_> = g
            .resources
            .iter()
            .enumerate()
            .filter_map(|(r, k)| {
                (Some(r) == main
                    || (*k == crate::graph::ResourceKind::Disposable
                        && steps.get(r).copied().unwrap_or(0.) > 1e-6
                        && g.arcs.iter().all(|arc| arc.consumption[r] >= 0.)))
                .then_some(r)
            })
            .collect();
        // Retain the main axis even when its resource index exceeds one.
        if g.resources.len() > 2 {
            if let Some(axis) = resource_slots.iter().position(|&r| Some(r) == main) {
                resource_slots.swap(0, axis);
            }
        }
        resource_slots.truncate(2);
        let paired_domains = g
            .coupled_kernel()
            .map(|kernel| kernel.paired_bucket_domains(g))
            .transpose()?
            .flatten();
        let paired_base = g
            .coupled_kernel()
            .and_then(|kernel| kernel.bound_paired_base_resource(g));
        // The paired manager owns its base axis even with extra standard
        // label resources. An implicit axis has no scalar-resource index.
        if paired_domains.is_some() {
            resource_slots.clear();
            if let Some(base) = paired_base {
                resource_slots.push(base);
            }
        }
        let mut grid_steps = [0.; 2];
        for (axis, &r) in resource_slots.iter().enumerate() {
            grid_steps[axis] = steps.get(r).copied().unwrap_or(0.);
        }
        if let (Some(domains), None) = (&paired_domains, paired_base) {
            grid_steps[0] = steps.first().copied().unwrap_or(0.);
            if !grid_steps[0].is_finite() {
                return Err(invalid("finite paired bucket width required"));
            }
            if grid_steps[0] <= 0. {
                // Compatibility default: one exact interval bucket. A split
                // strategy requires explicit positive registration instead.
                let width = domains
                    .iter()
                    .flatten()
                    .map(|w| w.upper - w.lower)
                    .fold(0., f64::max)
                    + 1e-6;
                if !width.is_finite() {
                    return Err(invalid("paired bucket interval width overflow"));
                }
                grid_steps[0] = f64::from_bits(width.to_bits() + 1);
            }
        }
        let dimensions = resource_slots.len().max(1);
        let n = order.len();
        let mut lower = vec![[0.; 2]; n];
        let mut upper = lower.clone();
        for (v, &id) in order.iter().enumerate() {
            for (r, &slot) in resource_slots.iter().enumerate() {
                let bounds = g.vertices[id].bounds[slot];
                lower[v][r] = g
                    .project_resource(id, slot, bounds, bounds.lower, true)
                    .unwrap_or(bounds.lower);
                upper[v][r] = g
                    .project_resource(id, slot, bounds, bounds.upper, false)
                    .unwrap_or(bounds.upper);
            }
        }
        if let Some(bounds) = &paired_domains {
            for (v, &id) in order.iter().enumerate() {
                if let Some(bounds) = bounds[id] {
                    lower[v][0] = bounds.lower;
                    upper[v][0] = bounds.upper;
                }
            }
        }
        for (r, &slot) in resource_slots.iter().enumerate() {
            if let Some(initial) = g.initial[slot] {
                lower[0][r] = lower[0][r].max(initial);
            }
        }
        let mut consumption = vec![[0.; 2]; g.arcs.len()];
        let mut arc_lower = consumption.clone();
        let mut arc_upper = consumption.clone();
        for (i, a) in g.arcs.iter().enumerate() {
            let h = internal[a.head];
            for (r, &slot) in resource_slots.iter().enumerate() {
                consumption[i][r] = a.consumption[slot];
                arc_lower[i][r] =
                    lower[h][r].max(a.bounds[slot].map_or(f64::NEG_INFINITY, |w| w.lower));
                arc_upper[i][r] =
                    upper[h][r].min(a.bounds[slot].map_or(f64::INFINITY, |w| w.upper));
            }
        }
        if let Some(domains) = &paired_domains {
            let kernel = g.coupled_kernel().expect("paired bucket domains");
            for (i, arc) in g.arcs.iter().enumerate() {
                let bounds = kernel
                    .paired_bucket_arc_bounds(i)
                    .ok_or_else(|| invalid("paired bucket arc bounds are unavailable"))?;
                let head = internal[arc.head];
                let known = domains[arc.head].is_some();
                arc_lower[i][0] = if known {
                    bounds.lower.max(lower[head][0])
                } else {
                    bounds.lower
                };
                arc_upper[i][0] = if known {
                    bounds.upper.min(upper[head][0])
                } else {
                    bounds.upper
                };
            }
        }
        // Prepared paired vertex domains are independent of their arc windows:
        // in particular, native reduction leaves the sink lower bound intact.
        // Other axes use the incoming window hull before source widening.
        let mut tightened_arrival_upper = false;
        if paired_domains.is_none() && !resource_slots.is_empty() {
            let mut incoming = vec![[(f64::INFINITY, f64::NEG_INFINITY); 2]; n];
            for (i, arc) in g.traversable_arcs() {
                let head = &mut incoming[internal[arc.head]];
                for (r, (lo, hi)) in head.iter_mut().enumerate().take(resource_slots.len()) {
                    *lo = lo.min(arc_lower[i][r]);
                    *hi = hi.max(arc_upper[i][r]);
                }
            }
            for (v, hull) in incoming.iter().enumerate() {
                for (r, &(lo, hi)) in hull.iter().enumerate().take(resource_slots.len()) {
                    if lo.is_finite() {
                        lower[v][r] = lower[v][r].max(lo);
                    }
                    if hi.is_finite() {
                        tightened_arrival_upper |= hi < upper[v][r]
                            && v != 0
                            && g.resources[resource_slots[r]]
                                == crate::graph::ResourceKind::Disposable;
                        upper[v][r] = upper[v][r].min(hi);
                    }
                }
            }
        }
        if g.has_time_windows() {
            // Incoming arc hulls can end inside a gap. Reproject both grid
            // endpoints so the first terminal bucket contains its root.
            // If the hull intersection is empty, retain the vertex domain;
            // exact transitions will reject every incoming arc instead.
            for (v, &id) in order.iter().enumerate() {
                for (axis, &slot) in resource_slots.iter().enumerate() {
                    let effective = crate::graph::Window {
                        lower: lower[v][axis],
                        upper: upper[v][axis],
                    };
                    let first = g.project_resource(id, slot, effective, effective.lower, true);
                    let last = g.project_resource(id, slot, effective, effective.upper, false);
                    if let (Some(first), Some(last)) = (first, last) {
                        lower[v][axis] = first;
                        upper[v][axis] = last;
                    } else {
                        let original = g.vertices[id].bounds[slot];
                        lower[v][axis] = g
                            .project_resource(id, slot, original, original.lower, true)
                            .unwrap_or(original.lower);
                        upper[v][axis] = g
                            .project_resource(id, slot, original, original.upper, false)
                            .unwrap_or(original.upper);
                    }
                }
            }
        }
        for (r, &slot) in resource_slots.iter().enumerate() {
            // A paired base has its own explicit preprocessed source domain;
            // copying the terminal upper would discard that supplied geometry.
            if paired_domains.is_none() || paired_base != Some(slot) {
                upper[0][r] = upper[n - 1][r];
            }
        }
        let mut arc_order: Vec<_> = if g.excluded_arcs.is_none() {
            (0..g.arcs.len()).collect()
        } else {
            g.traversable_arcs().map(|(i, _)| i).collect()
        };
        arc_order.sort_by_key(|&a| {
            (
                internal[g.arcs[a].tail],
                internal[g.arcs[a].head],
                std::cmp::Reverse(a),
            )
        });
        let mut centers = 0.;
        let mut centered = 0;
        for v in 0..n {
            if paired_domains
                .as_ref()
                .is_some_and(|bounds| bounds[order[v]].is_none())
            {
                continue;
            }
            centers = centers + upper[v][0] + lower[v][0];
            centered += 1;
        }
        let middle = (centers / (2 * centered) as f64 * 10. + 0.5).floor() / 10.;
        let mut grid = Self {
            forward: Direction::default(),
            backward: Direction::default(),
            bidirectional,
            tightened_arrival_upper,
            dimensions,
            paired_vertices: paired_domains
                .as_ref()
                .map(|bounds| order.iter().map(|&id| bounds[id].is_some()).collect()),
            lower,
            upper,
            stride: vec![[0; 2]; n],
            consumption,
            arc_lower,
            arc_upper,
            step: grid_steps,
            middle,
            jump_arcs: true,
            version: 0,
            backward_version: 0,
            versions: Default::default(),
            target_buckets,
            resource_slots,
            order,
            internal,
            arc_order,
        };
        grid.set_steps(grid_steps)?;
        let layout = grid.bucket_layout(grid.step)?;
        grid.rebuild_with_layout(g, true, &layout)?;
        if bidirectional {
            grid.rebuild_with_layout(g, false, &layout)?;
        }
        grid.regenerate_jumps(g, true);
        if bidirectional {
            grid.regenerate_jumps(g, false);
        }
        Ok(grid)
    }

    pub fn set_steps(&mut self, steps: [f64; 2]) -> Result<()> {
        self.step = steps;
        if self.paired_vertices.is_some() && steps[0].is_finite() && steps[0] > 0. {
            return Ok(());
        }
        if steps[..self.dimensions]
            .iter()
            .all(|s| s.is_finite() && *s >= 1e-6)
        {
            return Ok(());
        }
        let mut unit = [1_000_000_000u64; 2];
        // Keep scaled integers exact in both the conversion and the later
        // conversion back to f64. Large resource windows need not fit i32.
        const MAX_EXACT_INTEGER: f64 = 9_007_199_254_740_992.;
        for v in 0..self.order.len() {
            if self.paired_vertices.as_ref().is_some_and(|known| !known[v]) {
                continue;
            }
            for (r, step) in unit[..self.dimensions].iter_mut().enumerate() {
                for x in [self.lower[v][r], self.upper[v][r]] {
                    let scaled = (10000. * x).ceil();
                    if !scaled.is_finite() || scaled.abs() > MAX_EXACT_INTEGER {
                        return Err(invalid("bucket grid unit overflows integer domain"));
                    }
                    *step = gcd(*step, (scaled as i64).unsigned_abs());
                }
            }
        }
        for a in &self.consumption {
            for r in 0..self.dimensions {
                let scaled = (10000. * a[r]).ceil();
                if !scaled.is_finite() || scaled.abs() > MAX_EXACT_INTEGER {
                    return Err(invalid("arc grid unit overflows integer domain"));
                }
                unit[r] = gcd(unit[r], (scaled as i64).unsigned_abs());
            }
        }
        let last = self.order.len() - 1;
        let range0 = self.upper[last][0] - self.lower[0][0];
        if range0 < 1e-6 {
            self.step = [1.; 2];
            return Ok(());
        }
        if unit[..self.dimensions].contains(&0) {
            return Err(invalid("zero bucket grid unit"));
        }
        if self.dimensions == 1 {
            let u = unit[0] as f64;
            self.step[0] = (range0 / self.target_buckets as f64 * 10000. / u).ceil() * u / 10000.;
        } else {
            let root = (self.target_buckets as f64).sqrt();
            let range1 = self.upper[last][1] - self.lower[0][1];
            if range1 < 1e-6 {
                self.step = [1.; 2];
            } else {
                let u0 = unit[0] as f64;
                let u1 = unit[1] as f64;
                self.step = [
                    u0 * (range0 / root * 10000. / u0).ceil() / 10000.,
                    (range1 / root * 10000. / u1).ceil() * u1 / 10000.,
                ];
            }
        }
        Ok(())
    }

    /// A backward disposable label records the latest admissible arrival.
    /// A complete prefix must enter through one of this vertex's incoming
    /// windows, which can end earlier than its ordinary vertex upper bound.
    #[inline(always)]
    pub(crate) fn restrict_backward_arrival<const D: usize>(
        &self,
        g: &Graph<D>,
        vertex: usize,
        resources: &mut crate::graph::ResourceValues<D>,
    ) -> Option<()> {
        if !self.tightened_arrival_upper || vertex == g.source {
            return Some(());
        }
        // Runtime-indexed writes go to a copy, so callers whose windows are
        // not tightened can keep `resources` in registers.
        let mut restricted = *resources;
        let internal = self.internal[vertex];
        for (axis, &slot) in self.resource_slots.iter().enumerate() {
            let upper = self.upper[internal][axis];
            if restricted[slot] > upper
                && g.resources[slot] == crate::graph::ResourceKind::Disposable
            {
                restricted[slot] = g.project_resource(
                    vertex,
                    slot,
                    g.vertices[vertex].bounds[slot],
                    upper,
                    false,
                )?;
            }
        }
        *resources = restricted;
        Some(())
    }
    // Both take `q` element by element through selects: indexing it with a
    // runtime slot keeps the array in memory, and reloading it right after
    // its two scalar stores stalls on store forwarding in the labeling loop.
    #[inline(always)]
    pub fn coordinate(&self, q: impl AsRef<[f64]>) -> [f64; 2] {
        let q = q.as_ref();
        let pick = |r: usize| {
            if r == 0 {
                q[0]
            } else if r == 1 {
                q[1]
            } else {
                q[r]
            }
        };
        let slots = &self.resource_slots;
        [
            slots.first().map_or(0., |&r| pick(r)),
            slots.get(1).map_or(0., |&r| pick(r)),
        ]
    }

    /// Coordinates shared by pricing, enumeration and completion. A paired
    /// axis is read from its actual directional state, not a dummy scalar slot.
    /// Inlined so the labeling loop's resources never need an address: an
    /// outlined call spills them as scalars that the next vector copy reloads.
    #[inline(always)]
    pub(crate) fn coordinates_with_paired<const D: usize>(
        &self,
        g: &Graph<D>,
        forward: bool,
        resources: &[f64],
        state: Option<&crate::graph::coupled::CoupledLabelState>,
    ) -> Option<[f64; 2]> {
        let mut q = self.coordinate(resources);
        if self.paired_vertices.is_some() {
            q[0] = g
                .coupled_kernel()?
                .paired_state_coordinate(state?, forward)?;
        }
        Some(q)
    }

    #[inline(always)]
    pub fn bucket_id(&self, forward: bool, vertex: usize, q: [f64; 2]) -> Option<usize> {
        self.bucket_id_checked(forward, vertex, q).ok().flatten()
    }

    /// Distinguish an unrepresentable lookup from a coordinate outside the
    /// grid, so completion queries do not treat arithmetic failure as proof.
    #[inline]
    pub(crate) fn bucket_id_checked(
        &self,
        forward: bool,
        vertex: usize,
        q: [f64; 2],
    ) -> std::result::Result<Option<usize>, ()> {
        let mut index = 0isize;
        let dimensions = self.dimensions.min(q.len());
        if dimensions > 0 {
            let origin = if forward { &self.lower } else { &self.upper };
            let origin = origin.get(vertex).ok_or(())?;
            let stride = self.stride.get(vertex).ok_or(())?;
            for r in 0..dimensions {
                let step = self.step[r];
                let x = if forward {
                    q[r] - (origin[r] - 1e-6)
                } else {
                    origin[r] + 1e-6 - q[r]
                } / step;
                // With a valid step, a NaN or infinite coordinate or origin
                // leaves `x` outside the open range, so one test covers all
                // of them. An infinite step would hide them behind x == 0.
                if !(step > 0.
                    && step < f64::INFINITY
                    && x > isize::MIN as f64
                    && x < isize::MAX as f64)
                {
                    return Err(());
                }
                let stride = isize::try_from(stride[r]).map_err(|_| ())?;
                let term = floor_isize(x).checked_mul(stride).ok_or(())?;
                index = index.checked_add(term).ok_or(())?;
            }
        }
        Ok(usize::try_from(index).ok().filter(|&i| {
            self.direction(forward)
                .buckets
                .get(vertex)
                .is_some_and(|row| i < row.len())
        }))
    }
}
