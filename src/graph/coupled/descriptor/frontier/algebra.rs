//! Construction, restriction and arithmetic of slope fronts.
use super::*;

impl SlopeFront {
    /// Reduce consecutive near slopes in the fixed machine array. The first
    /// slope is retained on a merge; the original snapshots remain available
    /// for reconstruction. Zero-width first segments follow the same scan.
    pub fn machine_reduce_for_continuation(&self, budget: FrontierBudget) -> FrontierOutcome<Self> {
        let mut work = Work::new(budget);
        let mut compute = || -> FrontResult<Self> {
            if self.components.len() != 1 {
                return Err(FrontierUnknown::Unsupported(
                    "machine reduction requires one component",
                ));
            }
            if budget.max_components == 0 {
                return Err(FrontierUnknown::ComponentLimit);
            }
            let pairs = self.components[0].pairs();
            if !(2..=12).contains(&pairs.len()) {
                return Err(FrontierUnknown::Unsupported("machine reduction array size"));
            }
            if pairs.len() > budget.max_pairs {
                return Err(FrontierUnknown::PairLimit);
            }
            work.charge(pairs.len().saturating_mul(8).saturating_add(4))?;
            let mut reduced = vec![pairs[0], pairs[1]];
            let mut merged = false;
            for &(slope, end) in &pairs[2..] {
                work.charge(0)?;
                let last = reduced.len() - 1;
                if reduced[last].0.is_finite()
                    && slope.is_finite()
                    && near(reduced[last].0, slope, FrontOperationPolicy::FrontAlgebra)?
                {
                    reduced[last].1 = end;
                    merged = true;
                } else {
                    reduced.push((slope, end));
                }
            }
            // The reducer checks consecutive emitted slopes after merging.
            // The anchor is a value, so comparisons start at segment two.
            for index in 2..reduced.len() {
                work.charge(0)?;
                if reduced[index - 1].0.is_finite()
                    && reduced[index].0.is_finite()
                    && near(
                        reduced[index - 1].0,
                        reduced[index].0,
                        FrontOperationPolicy::FrontAlgebra,
                    )?
                {
                    return Err(FrontierUnknown::Unsupported(
                        "machine reduction consecutive slopes",
                    ));
                }
            }
            let components = if merged {
                vec![PreparedSlopeFunction::from_machine_output_pairs(reduced)
                    .map_err(FrontierUnknown::Arithmetic)?]
                .into()
            } else {
                self.components.clone()
            };
            work.charge(0)?;
            Ok(Self {
                components,
                provenance: Arc::new(FrontierProvenance::MachineReduction {
                    input: self.provenance.clone(),
                    input_front: self.components.clone(),
                    merged,
                }),
                tolerant_alignment: self.tolerant_alignment || merged,
            })
        };
        match compute() {
            Ok(value) => FrontierOutcome::Complete(value),
            Err(reason) => FrontierOutcome::Unknown(reason),
        }
    }

    pub(in crate::graph::coupled::descriptor) fn with_provenance(
        mut self,
        provenance: FrontierProvenance,
        tolerant_alignment: bool,
    ) -> Self {
        self.provenance = Arc::new(provenance);
        self.tolerant_alignment |= tolerant_alignment;
        self
    }
    pub fn zero(lower: f64, upper: f64) -> Result<Self, RawFunctionError> {
        let function = super::RawAffine::new(0., 0.)?.prepare(lower, upper)?;
        Ok(Self::from_prepared(function))
    }

    /// Translate every retained coordinate with a literal addition. Slopes
    /// and anchor values remain unchanged. A rounded coordinate collapse is
    /// unsupported, rather than a reason to drop one of the source pieces.
    pub fn translate(&self, delta: f64, budget: FrontierBudget) -> FrontierOutcome<Self> {
        if self.has_machine_zero_length() {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine zero-length segment translation",
            ));
        }
        if !delta.is_finite() {
            return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(
                RawFunctionError::NonFinite("translation"),
            ));
        }
        let mut work = Work::new(budget);
        if self.components.len() > budget.max_components {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        let mut components = Vec::with_capacity(self.components.len());
        for component in self.components.iter() {
            let mut pairs = Vec::with_capacity(component.pairs().len());
            let mut previous = None;
            for &(value_or_slope, coordinate) in component.pairs() {
                if let Err(reason) = work.pair() {
                    return FrontierOutcome::Unknown(reason);
                }
                let translated =
                    match arithmetic(coordinate + delta, "front coordinate translation") {
                        Ok(value) => value,
                        Err(reason) => return FrontierOutcome::Unknown(reason),
                    };
                if previous.is_some_and(|previous| translated <= previous) {
                    return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                        "translation collapsed consecutive coordinates",
                    ));
                }
                pairs.push((value_or_slope, translated));
                previous = Some(translated);
            }
            match PreparedSlopeFunction::from_prepared_pairs(pairs) {
                Ok(component) => {
                    if components.len() >= budget.max_components {
                        return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
                    }
                    components.push(component);
                }
                Err(error) => return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
            }
        }
        if let Err(reason) = validate(&components, &mut work) {
            return FrontierOutcome::Unknown(reason);
        }
        FrontierOutcome::Complete(Self {
            components: components.into(),
            provenance: Arc::new(FrontierProvenance::Translation {
                input: self.provenance.clone(),
                delta,
            }),
            tolerant_alignment: self.tolerant_alignment,
        })
    }

    /// Intersect the component union with the exact requested closed window.
    /// Re-anchor at its lower coordinate and retain native slopes; no secant
    /// fitting or bridging a gap occurs. Unrecovered near-boundary native
    /// truncation cases remain Unknown instead of guessing their topology.
    pub fn restrict(
        &self,
        lower: f64,
        upper: f64,
        policy: FrontOperationPolicy,
        budget: FrontierBudget,
    ) -> FrontierOutcome<Self> {
        if self.has_machine_zero_length() {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine zero-length segment restriction",
            ));
        }
        if !lower.is_finite() || !upper.is_finite() {
            return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(
                RawFunctionError::NonFinite("restriction window"),
            ));
        }
        if lower > upper {
            return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(
                RawFunctionError::InvalidDomain,
            ));
        }
        let mut work = Work::new(budget);
        let mut components = Vec::new();
        for function in self.components.iter() {
            if let Err(reason) = work.charge(function.pairs().len()) {
                return FrontierOutcome::Unknown(reason);
            }
            let (start, end) = function.domain();
            let lo = start.max(lower);
            let hi = end.min(upper);
            if lo > hi {
                continue;
            }
            if policy == FrontOperationPolicy::FrontAlgebra {
                for &(_, boundary) in function.pairs() {
                    for coordinate in [lo, hi] {
                        if coordinate != boundary {
                            match near(coordinate, boundary, policy) {
                                Ok(true) => {
                                    return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                                        "nonexact near-boundary truncation needs a topology proof",
                                    ))
                                }
                                Err(reason) => return FrontierOutcome::Unknown(reason),
                                Ok(false) => (),
                            }
                        }
                    }
                }
            }
            let anchor = match value_at(function, lo, policy) {
                Ok(value) => value,
                Err(reason) => return FrontierOutcome::Unknown(reason),
            };
            if let Err(reason) = work.pair() {
                return FrontierOutcome::Unknown(reason);
            }
            let mut pairs = vec![(anchor, lo)];
            if lo != hi {
                for &(slope, segment_end) in &function.pairs()[1..] {
                    if segment_end <= lo {
                        continue;
                    }
                    if let Err(reason) = work.pair() {
                        return FrontierOutcome::Unknown(reason);
                    }
                    pairs.push((slope, segment_end.min(hi)));
                    if segment_end >= hi {
                        break;
                    }
                }
            }
            match PreparedSlopeFunction::from_prepared_pairs(pairs) {
                Ok(component) => {
                    if components.len() >= budget.max_components {
                        return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
                    }
                    components.push(component);
                }
                Err(error) => return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
            }
        }
        if components.is_empty() {
            return FrontierOutcome::Empty;
        }
        if let Err(reason) = validate(&components, &mut work) {
            return FrontierOutcome::Unknown(reason);
        }
        FrontierOutcome::Complete(Self {
            components: components.into(),
            provenance: Arc::new(FrontierProvenance::Restriction {
                input: self.provenance.clone(),
                lower,
                upper,
                policy,
            }),
            tolerant_alignment: self.tolerant_alignment,
        })
    }
    pub fn from_prepared(function: PreparedSlopeFunction) -> Self {
        let tolerant_alignment = function.has_machine_only_geometry();
        let components: Arc<[PreparedSlopeFunction]> = vec![function].into();
        Self {
            provenance: Arc::new(FrontierProvenance::Source(components.clone())),
            components,
            tolerant_alignment,
        }
    }
    /// Components must be strictly disjoint and sorted. Overlaps/touching
    /// components need an envelope, which this addition primitive does not fake.
    pub fn from_components(
        components: Vec<PreparedSlopeFunction>,
        budget: FrontierBudget,
    ) -> FrontierOutcome<Self> {
        if components.is_empty() {
            return FrontierOutcome::Empty;
        }
        let mut work = Work::new(budget);
        if let Err(reason) = validate(&components, &mut work) {
            return FrontierOutcome::Unknown(reason);
        }
        let tolerant_alignment = components
            .iter()
            .any(PreparedSlopeFunction::is_machine_zero_length);
        let components: Arc<[PreparedSlopeFunction]> = components.into();
        FrontierOutcome::Complete(Self {
            provenance: Arc::new(FrontierProvenance::Source(components.clone())),
            components,
            tolerant_alignment,
        })
    }
    pub fn components(&self) -> &[PreparedSlopeFunction] {
        &self.components
    }
    pub(in crate::graph::coupled::descriptor) fn has_machine_zero_length(&self) -> bool {
        self.components
            .iter()
            .any(PreparedSlopeFunction::is_machine_zero_length)
    }
    pub fn provenance(&self) -> &Arc<FrontierProvenance> {
        &self.provenance
    }
    pub fn used_tolerant_alignment(&self) -> bool {
        self.tolerant_alignment
    }
    /// Add active slopes directly, without fitting rounded endpoint values.
    pub fn add(
        &self,
        other: &Self,
        policy: FrontOperationPolicy,
        budget: FrontierBudget,
    ) -> FrontierOutcome<Self> {
        if self
            .components
            .iter()
            .any(PreparedSlopeFunction::has_internal_zero_length)
            || other
                .components
                .iter()
                .any(PreparedSlopeFunction::has_internal_zero_length)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine internal zero-length segment addition",
            ));
        }
        if (self.has_machine_zero_length() || other.has_machine_zero_length())
            && (policy != FrontOperationPolicy::FrontAlgebra
                || self.components.len() != 1
                || other.components.len() != 1
                || !self.components[0].has_machine_only_geometry())
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine zero-length segment addition",
            ));
        }
        let mut work = Work::new(budget);
        let mut output = Vec::new();
        let mut tolerant = self.tolerant_alignment || other.tolerant_alignment;
        let (mut i, mut j) = (0, 0);
        while i < self.components.len() && j < other.components.len() {
            if let Err(reason) = work.charge(1) {
                return FrontierOutcome::Unknown(reason);
            }
            let a = &self.components[i];
            let b = &other.components[j];
            match add_component(a, b, policy, &mut work) {
                Ok(Some((component, aligned))) => {
                    if output.len() >= budget.max_components {
                        return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
                    }
                    output.push(component);
                    tolerant |= aligned;
                }
                Ok(None) => (),
                Err(reason) => return FrontierOutcome::Unknown(reason),
            }
            let ae = a.domain().1;
            let be = b.domain().1;
            if ae <= be {
                i += 1;
            }
            if be <= ae {
                j += 1;
            }
        }
        if output.is_empty() {
            return FrontierOutcome::Empty;
        }
        if let Err(reason) = validate(&output, &mut work) {
            return FrontierOutcome::Unknown(reason);
        }
        FrontierOutcome::Complete(Self {
            components: output.into(),
            provenance: Arc::new(FrontierProvenance::Addition {
                left: self.provenance.clone(),
                right: other.provenance.clone(),
                policy,
            }),
            tolerant_alignment: tolerant,
        })
    }
    /// The largest amount by which this front exceeds `other` on `other`'s
    /// domain, or None when it does not cover that domain. Checked knot-wise
    /// exactly as `covers_below`; a value no higher than (or, under the
    /// native policy, near) `other` contributes zero.
    pub(crate) fn excess(&self, other: &Self, policy: FrontOperationPolicy) -> Option<f64> {
        if self.has_machine_zero_length() || other.has_machine_zero_length() {
            return None;
        }
        let evaluation = match policy {
            FrontOperationPolicy::StrictDomain => EvaluationPolicy::StrictDomain,
            FrontOperationPolicy::FrontAlgebra => EvaluationPolicy::EndpointTolerance,
        };
        let value = |f: &PreparedSlopeFunction, x: f64| f.evaluate(x, evaluation).ok().flatten();
        let gap = |a: f64, b: f64| {
            if a <= b || near(a, b, policy).unwrap_or(false) {
                Some(0.)
            } else {
                Some(a - b).filter(|gap| gap.is_finite())
            }
        };
        let mut knots = Vec::new();
        let mut worst = 0f64;
        for b in other.components.iter() {
            let (lo, hi) = b.domain();
            knots.clear();
            knots.extend(b.pairs().iter().map(|p| p.1));
            knots.extend(
                self.components
                    .iter()
                    .flat_map(|a| a.pairs().iter().map(|p| p.1))
                    .filter(|&x| lo < x && x < hi),
            );
            knots.sort_by(f64::total_cmp);
            knots.dedup();
            // The least excess of any single component covering [l, h];
            // components are continuous, so endpoint gaps bound it.
            let covers = |l: f64, h: f64| {
                let (bl, bh) = (value(b, l)?, value(b, h)?);
                self.components
                    .iter()
                    .filter_map(|a| {
                        let (al, ah) = (value(a, l)?, value(a, h)?);
                        Some(gap(al, bl)?.max(gap(ah, bh)?))
                    })
                    .min_by(f64::total_cmp)
            };
            if knots.len() == 1 {
                worst = worst.max(covers(knots[0], knots[0])?);
                continue;
            }
            for w in knots.windows(2) {
                worst = worst.max(covers(w[0], w[1])?);
            }
        }
        Some(worst)
    }
}
