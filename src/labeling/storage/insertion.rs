use super::*;

impl<const D: usize> LabelStorage<D> {
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep the public calling convention stable"
    )]
    pub fn insert(
        &mut self,
        g: &Graph<D>,
        label: StoredLabel<D>,
        forward: bool,
        test: InsertionTest,
        capacity: usize,
        hop_limit: bool,
        cuts: &[DominanceDescriptor],
        stats: &mut Statistics,
    ) -> bool {
        let candidate = HotLabel::of(&label);
        self.insert_label::<true, StoredLabel<D>, _>(
            g, label, candidate, forward, test, capacity, hop_limit, cuts, stats,
        )
    }

    /// `insert` that copies `label` into the arena only when it is kept.
    /// `candidate` is `HotLabel::of(label)`, built by the caller while the
    /// fields are still in registers: reading them back from a label just
    /// written stalls on store forwarding. Inlined for the same reason: passed
    /// through memory, `candidate` was reloaded as 16-byte pairs.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep the public calling convention stable"
    )]
    pub fn insert_ref(
        &mut self,
        g: &Graph<D>,
        label: &StoredLabel<D>,
        candidate: HotLabel<D>,
        forward: bool,
        test: InsertionTest,
        capacity: usize,
        hop_limit: bool,
        cuts: &[DominanceDescriptor],
        stats: &mut Statistics,
    ) -> bool {
        self.insert_label::<true, StoredLabel<D>, _>(
            g, label, candidate, forward, test, capacity, hop_limit, cuts, stats,
        )
    }

    /// The branch-free specialization is only used by a sweep with no active
    /// branch resources; the public insertion path checks branch state.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep the candidate, insertion limits and mutable statistics separate"
    )]
    pub(crate) fn insert_label<const BRANCHING: bool, R: ArenaRecord<D>, L: LabelInput<D>>(
        &mut self,
        g: &Graph<D>,
        input: L,
        candidate: HotLabel<D>,
        forward: bool,
        test: InsertionTest,
        capacity: usize,
        hop_limit: bool,
        cuts: &[DominanceDescriptor],
        stats: &mut Statistics,
    ) -> bool {
        let label = input.label();
        let bucket = label.bucket;
        let vertex = label.vertex;
        let Some(position) = self.insertion_position::<BRANCHING, false, R>(
            g,
            bucket,
            vertex,
            &candidate,
            (
                &label.presence_state,
                &label.branch_state,
                label.coupled_state.as_deref(),
                &label.cut_words,
            ),
            forward,
            test,
            capacity,
            hop_limit,
            cuts,
            stats,
        ) else {
            return false;
        };
        self.insert_at::<BRANCHING, R, L>(
            g, input, bucket, vertex, candidate, position, forward, test, capacity, hop_limit,
            cuts, stats,
        )
    }

    /// Where `candidate` enters bucket `b`, or `None` when an active label
    /// dominates it or the bucket is full. Rejection needs no label record, so
    /// a sweep can decide before building one. `state` holds the candidate's
    /// presence, branch and coupled states and its cut words.
    /// Only the ordinary sweep without cuts, presence, branching or coupled
    /// resources can set `SCALAR`. Other callers must check the arena state.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insertion_position<
        const BRANCHING: bool,
        const SCALAR: bool,
        R: ArenaRecord<D>,
    >(
        &self,
        g: &Graph<D>,
        b: BucketId,
        // Bucket IDs use the internal ordering; continuation metadata uses
        // physical graph vertices, retained independently by the label.
        physical_vertex: usize,
        candidate: &HotLabel<D>,
        state: (
            &crate::cuts::soft_conflicts::LabelState,
            &crate::pricing::restrictions::BranchState,
            Option<&crate::graph::coupled::CoupledLabelState>,
            &[u32],
        ),
        forward: bool,
        test: InsertionTest,
        capacity: usize,
        hop_limit: bool,
        cuts: &[DominanceDescriptor],
        stats: &mut Statistics,
    ) -> Option<usize> {
        let labels = &self.labels;
        let bucket = &self.buckets[b.vertex][b.bucket];
        // Native single-label phases retain the cheapest prefix, regardless of
        // resource/NG dominance.
        if capacity == 1 {
            let improves = bucket.active.is_empty() || bucket.hot.key[0] - EPSILON > candidate.key;
            return improves.then_some(0);
        }
        let (presence_state, branch_state, coupled_state, cut_words) = state;
        let threshold = EPSILON + candidate.key;
        let dimensions = Self::scan_dimensions(g);
        let ng = matches!(test, InsertionTest::Full | InsertionTest::ResourcesAndNg);
        let mut position = 0;
        loop {
            // Labels skipped here fail dominance's resource or NG test, but
            // still count as checked.
            let next = Self::next_candidate::<true>(
                dimensions,
                &bucket.hot,
                position,
                threshold,
                candidate.resources.first().copied().unwrap_or(0.),
                candidate.resources.get(1).copied().unwrap_or(0.),
                candidate.ng,
                forward,
                ng,
            );
            stats.dominance_checks += next - position;
            position = next;
            if position == bucket.active.len() || bucket.hot.key[position] > threshold {
                break;
            }
            stats.dominance_checks += 1;
            // A prefix hit below the key cutoff already passed the resource
            // and (when requested) NG tests. Keep the remaining checks in
            // the hot columns and avoid materializing a label or arena view.
            let dominated = if SCALAR && dimensions != 0 && self.protected_resources.is_empty() {
                (!hop_limit || bucket.hot.hops[position] <= candidate.hops)
                    && test.costs_dominate(
                        || bucket.hot.cost[position],
                        || bucket.hot.additional_cost[position],
                        candidate,
                        &[],
                        || (&[], &[]),
                    )
            } else {
                let previous = bucket.active[position];
                let hot = bucket.hot.get(position);
                labels.presence_for::<R>(previous) == presence_state
                    && (!BRANCHING || labels.branch_for::<R>(previous) == branch_state)
                    && Self::protected_resources_equal(&self.protected_resources, &hot, candidate)
                    && Self::dominates_coupled_slices(
                        g,
                        &hot,
                        candidate,
                        forward,
                        physical_vertex,
                        test,
                        hop_limit,
                        cuts,
                        labels.view(previous).coupled_state(),
                        coupled_state,
                        || (labels.words_for::<R>(previous), cut_words),
                    )
            };
            if dominated {
                stats.dominated += 1;
                return None;
            }
            position += 1;
        }
        if position == bucket.active.len() && capacity <= bucket.active.len() {
            stats.capped += 1;
            return None;
        }
        Some(position)
    }

    /// Insert at the `insertion_position` of an unchanged bucket and evict the
    /// later labels this one dominates.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert_at<const BRANCHING: bool, R: ArenaRecord<D>, L: LabelInput<D>>(
        &mut self,
        g: &Graph<D>,
        input: L,
        b: BucketId,
        physical_vertex: usize,
        candidate: HotLabel<D>,
        position: usize,
        forward: bool,
        test: InsertionTest,
        capacity: usize,
        hop_limit: bool,
        cuts: &[DominanceDescriptor],
        stats: &mut Statistics,
    ) -> bool {
        let labels = &self.labels;
        let bucket = &mut self.buckets[b.vertex][b.bucket];
        // Replacing a single-label phase's label notifies the SCC scheduler.
        if capacity == 1 {
            if let Some(&previous) = bucket.active.first() {
                if labels.view(previous).expanded() {
                    bucket.archived.push(previous);
                }
            }
            let local_id = bucket.next_id;
            bucket.next_id += 1;
            bucket.active.clear();
            bucket.hot.truncate(0);
            let id = input.retain_for::<R>(self, local_id);
            let bucket = &mut self.buckets[b.vertex][b.bucket];
            bucket.active.push(id);
            bucket.hot.push(candidate);
            stats.generated += 1;
            return true;
        }
        let dimensions = Self::scan_dimensions(g);
        let ng = matches!(test, InsertionTest::Full | InsertionTest::ResourcesAndNg);
        let local_id = bucket.next_id;
        bucket.next_id += 1;
        let inserted = input.retain_for::<R>(self, local_id);
        let labels = &self.labels;
        let bucket = &mut self.buckets[b.vertex][b.bucket];
        bucket.active.insert(position, inserted);
        bucket.hot.insert(position, candidate);
        // Compact the later labels the candidate does not dominate; every
        // one of them is checked.
        let len = bucket.active.len();
        let tail = len - (position + 1);
        stats.dominance_checks += tail;
        stats.later_label_checks += tail.saturating_sub(1);
        let mut kept = position + 1;
        let mut read = position + 1;
        loop {
            let next = Self::next_candidate::<false>(
                dimensions,
                &bucket.hot,
                read,
                0.,
                candidate.resources.first().copied().unwrap_or(0.),
                candidate.resources.get(1).copied().unwrap_or(0.),
                candidate.ng,
                forward,
                ng,
            );
            if kept != read {
                bucket.active.copy_within(read..next, kept);
                bucket.hot.move_run(read..next, kept);
            }
            kept += next - read;
            if next == len {
                break;
            }
            read = next + 1;
            let id = bucket.active[next];
            let hot = bucket.hot.get(next);
            if labels.presence_for::<R>(inserted) == labels.presence_for::<R>(id)
                && (!BRANCHING || labels.branch_for::<R>(inserted) == labels.branch_for::<R>(id))
                && Self::protected_resources_equal(&self.protected_resources, &candidate, &hot)
                && Self::dominates_coupled_slices(
                    g,
                    &candidate,
                    &hot,
                    forward,
                    physical_vertex,
                    test,
                    hop_limit,
                    cuts,
                    labels.view(inserted).coupled_state(),
                    labels.view(id).coupled_state(),
                    || (labels.words_for::<R>(inserted), labels.words_for::<R>(id)),
                )
            {
                stats.dominated += 1;
                // archives(): only the resources(+cost) tests keep dominated
                // expanded labels reachable for solution recording.
                if labels.view(id).expanded()
                    && matches!(
                        test,
                        InsertionTest::ResourcesAndCost | InsertionTest::Resources
                    )
                {
                    bucket.archived.push(id);
                }
            } else {
                bucket.active[kept] = id;
                bucket.hot.move_run(next..next + 1, kept);
                kept += 1;
            }
        }
        // Native insertion keeps the newly inserted candidate even if the last
        // carried label cannot fit, but reports no new expansion in that case.
        let accepted = kept <= capacity;
        if !accepted {
            stats.capped += 1;
        }
        let len = kept.min(capacity);
        bucket.active.truncate(len);
        bucket.hot.truncate(len);
        stats.generated += 1;
        accepted
    }
}
