use super::*;

fn cut_words_equal(a: &[u32], b: &[u32]) -> bool {
    let shared = a.len().min(b.len());
    a[..shared] == b[..shared]
        && a[shared..].iter().all(|&word| word == 0)
        && b[shared..].iter().all(|&word| word == 0)
}

impl InsertionTest {
    /// Read only the columns required by the current dominance mode.
    #[inline(always)]
    pub(super) fn costs_dominate<'w, const D: usize>(
        self,
        cost: impl FnOnce() -> f64,
        additional_cost: impl FnOnce() -> f64,
        candidate: &HotLabel<D>,
        cuts: &[DominanceDescriptor],
        words: impl FnOnce() -> (&'w [u32], &'w [u32]),
    ) -> bool {
        match self {
            Self::NoDominance => false,
            // Full dominance: the additional cost joins the gap, then
            // the vertex's packed cut fields.
            Self::Full => {
                let mut gap =
                    (cost() - candidate.cost) + (additional_cost() - candidate.additional_cost);
                if gap >= EPSILON {
                    return false;
                }
                if cuts.is_empty() {
                    return true;
                }
                let (wa, wb) = words();
                packed_dominate(cuts, wa, wb, &mut gap)
            }
            Self::ResourcesAndCost => cost() - candidate.cost < EPSILON,
            Self::Resources | Self::ResourcesAndNg => true,
        }
    }
}

impl<const D: usize> LabelStorage<D> {
    pub(crate) fn protected_resources_equal(
        protected: &[usize],
        a: &HotLabel<D>,
        b: &HotLabel<D>,
    ) -> bool {
        protected.iter().all(|&resource| {
            a.resources
                .get(resource)
                .zip(b.resources.get(resource))
                .is_some_and(|(a, b)| a.to_bits() == b.to_bits())
        })
    }
    #[inline]
    pub fn dominates(
        g: &Graph<D>,
        a: &StoredLabel<D>,
        b: &StoredLabel<D>,
        forward: bool,
        test: InsertionTest,
        hop_limit: bool,
        cuts: &[DominanceDescriptor],
    ) -> bool {
        a.vertex == b.vertex
            && a.presence_state == b.presence_state
            && a.branch_state == b.branch_state
            && Self::dominates_coupled_slices(
                g,
                &HotLabel::of(a),
                &HotLabel::of(b),
                forward,
                a.vertex,
                test,
                hop_limit,
                cuts,
                a.coupled_state.as_deref(),
                b.coupled_state.as_deref(),
                || (&a.cut_words[..], &b.cut_words[..]),
            )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)] // Scalar hot-scan parameters plus the two coupled states.
    pub(crate) fn dominates_coupled_slices<'w>(
        g: &Graph<D>,
        a: &HotLabel<D>,
        b: &HotLabel<D>,
        forward: bool,
        vertex: usize,
        test: InsertionTest,
        hop_limit: bool,
        cuts: &[DominanceDescriptor],
        a_state: Option<&crate::graph::coupled::CoupledLabelState>,
        b_state: Option<&crate::graph::coupled::CoupledLabelState>,
        words: impl FnOnce() -> (&'w [u32], &'w [u32]),
    ) -> bool {
        if test == InsertionTest::NoDominance {
            return false;
        }
        let Some(penalty) = g.coupled_dominance_penalty(a_state, b_state, forward, vertex) else {
            return false;
        };
        let retained_fronts = g
            .coupled_kernel()
            .is_some_and(|k| k.retains_cost_components());
        let (cached_words, pending_words) = if retained_fronts {
            // Rounded common future costs can shrink the current mixed-key
            // gap. Do not spend that gap on different future cut behavior or
            // on an oppositely ordered additional-cost component.
            if a.additional_cost > b.additional_cost {
                return false;
            }
            let pair = words();
            if !cut_words_equal(pair.0, pair.1) {
                return false;
            }
            (Some(pair), None)
        } else {
            (None, Some(words))
        };
        // Read the cold words at most once, retaining lazy access for the
        // ordinary scalar-only hot path.
        let words = || cached_words.unwrap_or_else(|| pending_words.expect("uncached cut words")());
        if penalty == 0. {
            return Self::dominates_hot_slices(g, a, b, forward, test, hop_limit, cuts, words);
        }
        let Some(cost) = crate::core::rounding::add_up(a.cost, penalty) else {
            return false;
        };
        let adjusted = HotLabel { cost, ..*a };
        Self::dominates_hot_slices(g, &adjusted, b, forward, test, hop_limit, cuts, words)
    }

    /// `dominates` on the packed fields; `words` loads the cut words only
    /// when full dominance reaches a nonempty cut list. Every scalar
    /// coordinate is held in the fixed-size hot cache.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep the public calling convention stable"
    )]
    pub fn dominates_hot<'w>(
        g: &Graph<D>,
        a: &HotLabel<D>,
        b: &HotLabel<D>,
        forward: bool,
        test: InsertionTest,
        hop_limit: bool,
        cuts: &[DominanceDescriptor],
        words: impl FnOnce() -> (&'w [u32; LIMITED_WORDS], &'w [u32; LIMITED_WORDS]),
    ) -> bool {
        // Hot records alone cannot establish a coupled state relation.
        if g.has_coupled_resources() {
            return false;
        }
        Self::dominates_hot_slices(g, a, b, forward, test, hop_limit, cuts, || {
            let (a, b) = words();
            (&a[..], &b[..])
        })
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "Pass label fields separately so dominance can run directly on column slices"
    )]
    pub(crate) fn dominates_hot_slices<'w>(
        g: &Graph<D>,
        a: &HotLabel<D>,
        b: &HotLabel<D>,
        forward: bool,
        test: InsertionTest,
        hop_limit: bool,
        cuts: &[DominanceDescriptor],
        words: impl FnOnce() -> (&'w [u32], &'w [u32]),
    ) -> bool {
        if test == InsertionTest::NoDominance {
            return false;
        }
        if hop_limit && a.hops > b.hops {
            return false;
        }
        if !crate::labeling::ScalarResourceKernel::<D>::dominates(
            &g.resources,
            &a.resources,
            &b.resources,
            forward,
        ) {
            return false;
        }
        if matches!(test, InsertionTest::Full | InsertionTest::ResourcesAndNg) && a.ng & !b.ng != 0
        {
            return false;
        }
        test.costs_dominate(|| a.cost, || a.additional_cost, b, cuts, words)
    }

    /// Nonzero only when the column scan checks every active resource.
    #[inline]
    pub(super) fn scan_dimensions(g: &Graph<D>) -> usize {
        match g.resources.as_slice() {
            [ResourceKind::Disposable] if D >= 2 => 1,
            [ResourceKind::Disposable, ResourceKind::Disposable] if D >= 2 => 2,
            _ => 0,
        }
    }

    /// `HotColumns::next_candidate` for this graph's resources; without a
    /// specialization every index is a candidate. Pass the candidate resources
    /// as scalars instead of reloading a freshly assembled `HotLabel`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "Pass label fields separately so dominance can run directly on column slices"
    )]
    pub(super) fn next_candidate<const PREFIX: bool>(
        dimensions: usize,
        cols: &HotColumns<D>,
        from: usize,
        threshold: f64,
        candidate_r0: f64,
        candidate_r1: f64,
        candidate_ng: NgMask,
        forward: bool,
        ng: bool,
    ) -> usize {
        macro_rules! scan {
            ($f:literal, $r:literal, $n:literal) => {
                cols.next_candidate::<PREFIX, $f, $r, $n>(
                    from,
                    threshold,
                    candidate_r0,
                    candidate_r1,
                    candidate_ng,
                )
            };
        }
        match (dimensions, forward, ng) {
            (1, true, true) => scan!(true, 1, true),
            (1, true, false) => scan!(true, 1, false),
            (1, false, true) => scan!(false, 1, true),
            (1, false, false) => scan!(false, 1, false),
            (2, true, true) => scan!(true, 2, true),
            (2, true, false) => scan!(true, 2, false),
            (2, false, true) => scan!(false, 2, true),
            (2, false, false) => scan!(false, 2, false),
            _ => from,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/labeling/storage/dominance/retained_front_cut_tests.rs"]
mod retained_front_cut_tests;
