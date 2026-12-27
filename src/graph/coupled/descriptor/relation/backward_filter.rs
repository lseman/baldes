//! Backward cover checks and lower-bound scans.
use super::*;

impl PairedFrontOperations {
    /// Run the recovered backward preflight and constant lower-bound case.
    /// The returned front has not passed the later upper, waiting, composition,
    /// or increment stages and cannot certify a route.
    pub fn machine_backward_initial_filter(
        front: &SlopeFront,
        waiting_lower: f64,
        waiting_upper: f64,
        forward_lower: f64,
        mapped_upper: f64,
        lower: &PreparedSlopeFunction,
        budget: FrontierBudget,
    ) -> FrontierOutcome<(SlopeFront, f64)> {
        match Self::machine_backward_initial_filter_output(
            front,
            waiting_lower,
            waiting_upper,
            forward_lower,
            mapped_upper,
            lower,
            budget,
        ) {
            FrontierOutcome::Complete((Some(front), limit)) => {
                FrontierOutcome::Complete((front, limit))
            }
            FrontierOutcome::Complete((None, _)) => FrontierOutcome::Empty,
            FrontierOutcome::Empty => FrontierOutcome::Empty,
            FrontierOutcome::Unknown(reason) => FrontierOutcome::Unknown(reason),
        }
    }

    pub(super) fn machine_backward_initial_filter_output(
        front: &SlopeFront,
        waiting_lower: f64,
        waiting_upper: f64,
        forward_lower: f64,
        mapped_upper: f64,
        lower: &PreparedSlopeFunction,
        budget: FrontierBudget,
    ) -> FrontierOutcome<(Option<SlopeFront>, f64)> {
        let started = Instant::now();
        let first_work = budget.max_operations / 2;
        let first_budget = FrontierBudget {
            max_operations: first_work,
            ..budget
        };
        let (front, upper) = match Self::machine_backward_cover_preflight(
            front,
            waiting_lower,
            waiting_upper,
            forward_lower,
            mapped_upper,
            first_budget,
        ) {
            FrontierOutcome::Complete(value) => value,
            FrontierOutcome::Empty => return FrontierOutcome::Empty,
            FrontierOutcome::Unknown(reason) => return FrontierOutcome::Unknown(reason),
        };
        let remaining_time = budget
            .max_elapsed
            .map(|limit| limit.saturating_sub(started.elapsed()));
        if remaining_time.is_some_and(|limit| limit.is_zero()) {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        match Self::machine_backward_constant_lower_pass(
            &front,
            lower,
            FrontierBudget {
                max_operations: budget.max_operations - first_work,
                max_elapsed: remaining_time,
                ..budget
            },
        ) {
            FrontierOutcome::Complete(front) => FrontierOutcome::Complete((Some(front), upper)),
            FrontierOutcome::Empty => FrontierOutcome::Complete((None, upper)),
            // The lower-filter helper returns status 2 when the feasible
            // front re-enters after leaving. The backward caller rejects the
            // extension on that status; status 1 remains diagnostic.
            FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine lower stream reentry status",
            )) => FrontierOutcome::Empty,
            FrontierOutcome::Unknown(reason) => FrontierOutcome::Unknown(reason),
        }
    }

    /// Apply the machine lower-bound scan to one fixed front and a covering
    /// vector. Statuses without a valid retained machine front stay unknown.
    pub fn machine_backward_constant_lower_pass(
        front: &SlopeFront,
        lower: &PreparedSlopeFunction,
        budget: FrontierBudget,
    ) -> FrontierOutcome<SlopeFront> {
        Self::machine_backward_lower_streams(front, lower, budget)
    }

    /// Walk the original operand segments in order, including near starts,
    /// near endpoint comparisons and the lower filter's re-entry status.
    /// Machine tolerance is not a source-domain feasibility certificate.
    pub fn machine_backward_lower_streams(
        front: &SlopeFront,
        lower: &PreparedSlopeFunction,
        budget: FrontierBudget,
    ) -> FrontierOutcome<SlopeFront> {
        let started = Instant::now();
        let Some(fixed) = front
            .components()
            .first()
            .filter(|_| front.components().len() == 1)
        else {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine lower stream components",
            ));
        };
        let a = fixed.pairs();
        let b = lower.pairs();
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if a.len() > budget.max_pairs || b.len() > budget.max_pairs {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if a.is_empty() || b.is_empty() || a.len() > 12 {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine lower stream geometry",
            ));
        }
        if budget.max_operations < a.len().saturating_add(b.len()).saturating_mul(64) {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        }
        let compute = || -> Result<SlopeFront, FrontierUnknown> {
            let deadline = || -> Result<(), FrontierUnknown> {
                if budget
                    .max_elapsed
                    .is_some_and(|limit| started.elapsed() >= limit)
                {
                    return Err(FrontierUnknown::Deadline);
                }
                Ok(())
            };
            deadline()?;
            if (a[0].1 < b[0].1 && !near(a[0].1, b[0].1)?)
                || (a.last().unwrap().1 > b.last().unwrap().1
                    && !near(a.last().unwrap().1, b.last().unwrap().1)?)
            {
                return Err(FrontierUnknown::Unsupported(
                    "machine lower stream domain status",
                ));
            }
            let (mut i, mut j) = (1usize, 1usize);
            let (mut av, mut bv) = (a[0].0, b[0].0);
            let (mut ax, mut bx) = (a[0].1, b[0].1);
            let b_start = if near(ax, bx)? {
                bv
            } else {
                while j < b.len() && b[j].1 < ax {
                    deadline()?;
                    bv = bv + ((b[j].1 - bx) * b[j].0);
                    bx = b[j].1;
                    j += 1;
                }
                let &(slope, end) = b.get(j).ok_or(FrontierUnknown::Unsupported(
                    "machine lower stream start lookup",
                ))?;
                if near(end, ax)? {
                    bv = bv + ((end - bx) * slope);
                    bx = end;
                    j += 1;
                    bv
                } else {
                    bv + ((ax - bx) * slope)
                }
            };
            let mut active = b_start < av || near(av, b_start)?;
            let mut output = if active { vec![a[0]] } else { Vec::new() };
            let append =
                |output: &mut Vec<(f64, f64)>, pair: (f64, f64)| -> Result<(), FrontierUnknown> {
                    if output.len() >= 12 || output.len() >= budget.max_pairs {
                        return Err(FrontierUnknown::PairLimit);
                    }
                    output.push(pair);
                    Ok(())
                };
            while i < a.len() && j < b.len() {
                deadline()?;
                let (ae, be) = (a[i].1, b[j].1);
                let aend = av + ((ae - ax) * a[i].0);
                let bend = bv + ((be - bx) * b[j].0);
                let order = if near(ae, be)? {
                    0
                } else if be <= ae {
                    1
                } else {
                    -1
                };
                let (x, ay, by) = match order {
                    1 => (be, (av + ((be - ax) * a[i].0)), bend),
                    -1 => (ae, aend, (bv + ((ae - bx) * b[j].0))),
                    _ => (ae, aend, bend),
                };
                // Ties are ordered. Only the active branch's JBE comparison
                // also accepts unordered endpoint values; an inactive filter
                // must not manufacture a reentry from a NaN endpoint.
                let tie = !ay.is_nan() && !by.is_nan() && near(ay, by)?;
                if active {
                    if tie || by <= ay || ay.is_nan() || by.is_nan() {
                        // The lower filter copies each common endpoint. It
                        // does not perform the minimum operator's slope merge.
                        append(&mut output, (a[i].0, x))?;
                    } else {
                        let ai = aend - (ae * a[i].0);
                        let bi = bend - (be * b[j].0);
                        let denominator = a[i].0 - b[j].0;
                        if denominator == 0. {
                            return Err(FrontierUnknown::Unsupported(
                                "machine lower stream parallel crossing",
                            ));
                        }
                        let crossing = (bi - ai) / denominator;
                        if !near(crossing, output.last().unwrap().1)? {
                            append(&mut output, (a[i].0, crossing))?;
                        }
                        active = false;
                    }
                } else if tie {
                    if !output.is_empty() {
                        return Err(FrontierUnknown::Unsupported(
                            "machine lower stream reentry status",
                        ));
                    }
                    append(&mut output, (ay, x))?;
                    active = true;
                } else if by < ay {
                    if !output.is_empty() {
                        return Err(FrontierUnknown::Unsupported(
                            "machine lower stream reentry status",
                        ));
                    }
                    let ai = aend - (ae * a[i].0);
                    let bi = bend - (be * b[j].0);
                    let denominator = a[i].0 - b[j].0;
                    if denominator == 0. {
                        return Err(FrontierUnknown::Unsupported(
                            "machine lower stream parallel crossing",
                        ));
                    }
                    let crossing = (bi - ai) / denominator;
                    let anchor = (crossing * a[i].0) + ai;
                    append(&mut output, (anchor, crossing))?;
                    // The entry branch stores the full fixed endpoint, even
                    // when this comparison exhausted only the vector segment.
                    append(&mut output, a[i])?;
                    active = true;
                }
                // Strictly rejected trailing segments emit nothing. A later
                // tie or return above the bound, rather than rejection alone,
                // is what produces the filter's unsupported re-entry status.
                if order != 1 {
                    av = aend;
                    ax = ae;
                    i += 1;
                }
                if order != -1 {
                    bv = bend;
                    bx = be;
                    j += 1;
                }
            }
            if output.is_empty() {
                return Err(FrontierUnknown::Unsupported(
                    "machine lower stream invalid empty count",
                ));
            }
            if output.len() == 1 {
                let coordinate = output[0].1;
                append(&mut output, (0., coordinate))?;
            }
            deadline()?;
            let result = PreparedSlopeFunction::from_machine_output_pairs(output)
                .map_err(FrontierUnknown::Arithmetic)?;
            Ok(SlopeFront::from_prepared(result))
        };
        match compute() {
            Ok(value) => FrontierOutcome::Complete(value),
            Err(FrontierUnknown::Unsupported("machine lower stream invalid empty count")) => {
                FrontierOutcome::Empty
            }
            Err(reason) => FrontierOutcome::Unknown(reason),
        }
    }

    /// First backward recurrence stage, including recovered bounded
    /// truncation cases. This does not establish feasibility.
    pub fn machine_backward_cover_preflight(
        front: &SlopeFront,
        waiting_lower: f64,
        waiting_upper: f64,
        forward_lower: f64,
        mapped_upper: f64,
        budget: FrontierBudget,
    ) -> FrontierOutcome<(SlopeFront, f64)> {
        let started = Instant::now();
        if [waiting_lower, waiting_upper, forward_lower, mapped_upper]
            .iter()
            .any(|value| !value.is_finite())
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine backward limits",
            ));
        }
        let reduced = match front.machine_reduce_for_continuation(budget) {
            FrontierOutcome::Complete(front) => front,
            FrontierOutcome::Empty => {
                return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                    "machine backward reduction empty",
                ))
            }
            FrontierOutcome::Unknown(reason) => return FrontierOutcome::Unknown(reason),
        };
        let components = reduced.components();
        if components.len() != 1 || components[0].pairs().len() < 2 {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine backward cover geometry",
            ));
        }
        let pairs = components[0].pairs();
        // MAXSD selects its second operand on ties, including signed zero.
        let lower = if forward_lower > waiting_lower {
            forward_lower
        } else {
            waiting_lower
        };
        if lower > pairs.last().unwrap().1 {
            match near(lower, pairs.last().unwrap().1) {
                Ok(false) => return FrontierOutcome::Empty,
                Ok(true) => {}
                Err(reason) => return FrontierOutcome::Unknown(reason),
            }
        }
        // Reduction and the entire fixed-array truncation share this budget.
        let original_pairs = front.components()[0].pairs().len();
        let needed = original_pairs
            .saturating_mul(8)
            .saturating_add(4)
            .saturating_add(pairs.len().saturating_mul(24).saturating_add(4));
        if budget.max_operations < needed {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        }
        let reduced = match components[0].machine_truncate_fixed(lower, waiting_upper) {
            Ok(value) => SlopeFront::from_prepared(value),
            Err(error) => return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
        };
        let last = reduced.components()[0].pairs().last().unwrap().1;
        let after_head = if last <= waiting_upper {
            last
        } else {
            waiting_upper
        };
        let after_mapped = if mapped_upper <= after_head {
            mapped_upper
        } else {
            after_head
        };
        if budget
            .max_elapsed
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        FrontierOutcome::Complete((reduced, after_mapped))
    }
}
