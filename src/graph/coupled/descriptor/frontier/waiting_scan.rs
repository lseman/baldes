//! Waiting scans over the retained slope segments.
use super::*;

impl SlopeFront {
    /// Compatibility entry point for the recovered forward waiting scan.
    pub fn machine_single_segment_waiting(
        &self,
        lower: f64,
        upper: f64,
        waiting: i32,
        budget: FrontierBudget,
    ) -> FrontierOutcome<MachineWaitingEnvelope> {
        self.machine_waiting(lower, upper, waiting, budget)
    }

    /// Literal forward-extension waiting scan, retaining the original source
    /// value anchor across runs and the recorder's predecessor and waiting
    /// bits. This is an intermediate machine array, before dependent bounds.
    pub fn machine_waiting(
        &self,
        lower: f64,
        upper: f64,
        waiting: i32,
        budget: FrontierBudget,
    ) -> FrontierOutcome<MachineWaitingEnvelope> {
        let started = Instant::now();
        let compute = || -> FrontResult<MachineWaitingEnvelope> {
            let deadline = || -> FrontResult<()> {
                if budget
                    .max_elapsed
                    .is_some_and(|limit| started.elapsed() >= limit)
                {
                    return Err(FrontierUnknown::Deadline);
                }
                Ok(())
            };
            deadline()?;
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(FrontierUnknown::Unsupported(
                    "machine waiting needs finite ordered bounds",
                ));
            }
            if budget.max_components == 0 {
                return Err(FrontierUnknown::ComponentLimit);
            }
            let [function] = self.components() else {
                return Err(FrontierUnknown::Unsupported(
                    "machine waiting requires one component",
                ));
            };
            let pairs = function.pairs();
            if !(2..=12).contains(&pairs.len()) || pairs[0].0 == 1e12 {
                return Err(FrontierUnknown::Unsupported("machine waiting input array"));
            }
            if pairs.len() > budget.max_pairs {
                return Err(FrontierUnknown::PairLimit);
            }
            let required = pairs
                .len()
                .saturating_mul(pairs.len())
                .saturating_mul(32)
                .saturating_add(32);
            if required > budget.max_operations {
                return Err(FrontierUnknown::WorkLimit);
            }
            let close = |a, b| near(a, b, FrontOperationPolicy::FrontAlgebra);
            let finite = |value| arithmetic(value, "machine forward waiting scan");
            fn emit(
                out: &mut Vec<(f64, f64)>,
                bits: &mut u64,
                slope: f64,
                end: f64,
                waits: bool,
                budget: FrontierBudget,
            ) -> FrontResult<()> {
                if out.len() >= 12 || out.len() >= budget.max_pairs {
                    return Err(FrontierUnknown::PairLimit);
                }
                let bit = 1u64 << out.len();
                if waits {
                    *bits |= bit;
                } else {
                    *bits &= !bit;
                }
                out.push((slope, end));
                Ok(())
            }
            // The wrapper resets bits and predecessor before extension.
            let mut output = vec![(0., 0.)];
            let mut bits = 0;
            let mut predecessor = None;
            let rate = f64::from(waiting);
            let mut value = pairs[0].0;
            let last = pairs.len() - 1;
            let mut i = 1;
            while i <= last {
                deadline()?;
                let (slope, end) = pairs[i];
                let previous = pairs[i - 1].1;
                if slope <= rate {
                    if lower < end && !close(lower, end)? {
                        if output.len() == 1 {
                            let start = if previous <= lower { lower } else { previous };
                            output[0] = (
                                finite(finite(finite(start - previous)? * slope)? + value)?,
                                start,
                            );
                        }
                        if upper <= end || close(upper, end)? {
                            emit(&mut output, &mut bits, slope, upper, false, budget)?;
                            break;
                        }
                        emit(&mut output, &mut bits, slope, end, false, budget)?;
                    }
                    value = finite(value + finite(slope * finite(end - previous)?)?)?;
                    if i < last {
                        i += 1;
                        continue;
                    }
                    if end < upper && !close(end, upper)? {
                        if output.len() == 1 {
                            output[0] =
                                (finite(value + finite(finite(lower - end)? * rate)?)?, lower);
                            predecessor = Some(end);
                        }
                        emit(&mut output, &mut bits, rate, upper, true, budget)?;
                    }
                    break;
                }
                // Follow a waiting line from the beginning of this run until
                // the scanned source endpoint reaches it or the source ends.
                let anchor_coordinate = previous;
                let mut scanned = finite(finite(finite(end - previous)? * slope)? + value)?;
                let mut j = i + 1;
                if j <= last {
                    let mut wait_value =
                        finite(finite(finite(pairs[j].1 - anchor_coordinate)? * rate)? + value)?;
                    scanned = finite(scanned + finite(pairs[j].0 * finite(pairs[j].1 - end)?)?)?;
                    while scanned > wait_value && !close(scanned, wait_value)? {
                        deadline()?;
                        j += 1;
                        if j > last {
                            break;
                        }
                        wait_value = finite(
                            finite(finite(pairs[j].1 - anchor_coordinate)? * rate)? + value,
                        )?;
                        scanned = finite(
                            scanned + finite(finite(pairs[j].1 - pairs[j - 1].1)? * pairs[j].0)?,
                        )?;
                    }
                }
                if j > last {
                    if output.len() == 1 {
                        let start = if anchor_coordinate <= lower {
                            lower
                        } else {
                            anchor_coordinate
                        };
                        // The exhausted branch uses the original run slope
                        // for its anchor, even though the emitted slope waits.
                        output[0] = (
                            finite(value + finite(slope * finite(start - anchor_coordinate)?)?)?,
                            start,
                        );
                        predecessor = Some(anchor_coordinate);
                    }
                    let finish = if pairs[last].1 <= upper {
                        upper
                    } else {
                        pairs[last].1
                    };
                    emit(&mut output, &mut bits, rate, finish, true, budget)?;
                    break;
                }
                let (next_slope, next_end) = pairs[j];
                if next_end <= lower || close(next_end, lower)? {
                    // Retain the value anchor, as the ordered recorder does;
                    // replacing it with the scanned endpoint changes later runs.
                    i = j + 1;
                    continue;
                }
                let before_next = pairs[j - 1].1;
                let crossing = finite(
                    finite(
                        finite(finite(scanned - value)? - finite(before_next * next_slope)?)?
                            + finite(anchor_coordinate * rate)?,
                    )? / finite(rate - next_slope)?,
                )?;
                if crossing <= lower || close(crossing, lower)? {
                    if output.len() == 1 {
                        let start = if anchor_coordinate <= lower {
                            lower
                        } else {
                            anchor_coordinate
                        };
                        output[0] = (
                            finite(scanned + finite(finite(start - before_next)? * next_slope)?)?,
                            start,
                        );
                    }
                } else {
                    if output.len() == 1 {
                        let start = if anchor_coordinate <= lower {
                            lower
                        } else {
                            anchor_coordinate
                        };
                        output[0] = (
                            finite(finite(finite(start - anchor_coordinate)? * rate)? + value)?,
                            start,
                        );
                        predecessor = Some(anchor_coordinate);
                    }
                    if upper <= crossing || close(upper, crossing)? {
                        emit(&mut output, &mut bits, rate, upper, true, budget)?;
                        break;
                    }
                    emit(&mut output, &mut bits, rate, crossing, true, budget)?;
                }
                if upper <= next_end || close(upper, next_end)? {
                    emit(&mut output, &mut bits, next_slope, upper, false, budget)?;
                    break;
                }
                emit(&mut output, &mut bits, next_slope, next_end, false, budget)?;
                if j == last {
                    if next_end < upper && !close(next_end, upper)? {
                        emit(&mut output, &mut bits, rate, upper, true, budget)?;
                    }
                    break;
                }
                i = j + 1;
            }
            if output.len() == 1 {
                return Err(FrontierUnknown::Unsupported(
                    "machine waiting produced no segments",
                ));
            }
            let function = PreparedSlopeFunction::from_machine_pairs(output)
                .map_err(FrontierUnknown::Arithmetic)?;
            deadline()?;
            Ok(MachineWaitingEnvelope {
                function,
                predecessor,
                waiting_bits: bits,
            })
        };
        match compute() {
            Ok(value) => FrontierOutcome::Complete(value),
            Err(reason) => FrontierOutcome::Unknown(reason),
        }
    }

    /// Recovered machine waiting steps for a single zero-length segment.
    /// The lower-slope branch accepts a lower bound at or above the point,
    /// or a lower bound below it within the machine tolerance, and requires
    /// a distinctly later upper bound. `lower` and `upper` are the
    /// reference helper's second and third floating-point arguments. The
    /// returned array and predecessor bit have not passed subsequent native
    /// maximum or upper-bound operations and are not a feasibility result.
    pub fn machine_zero_length_waiting(
        &self,
        lower: f64,
        upper: f64,
        waiting: i32,
        budget: FrontierBudget,
    ) -> FrontierOutcome<MachineWaitingEnvelope> {
        let started = Instant::now();
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine waiting needs finite ordered bounds",
            ));
        }
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if budget.max_pairs < 2 {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if budget.max_operations < 4 {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        }
        if budget
            .max_elapsed
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        if self.components.len() != 1
            || !self.components[0].has_machine_only_geometry()
            || self.components[0].has_internal_zero_length()
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine waiting requires one zero-length segment",
            ));
        }
        let pairs = self.components[0].pairs();
        let (value, predecessor) = pairs[0];
        let (slope, end) = pairs[1];
        let wait_slope = f64::from(waiting);
        if value == 1e12 {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "unrecovered machine waiting branch",
            ));
        }
        if slope <= wait_slope {
            if lower >= upper || upper <= predecessor {
                return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                    "unrecovered lower-slope machine waiting bounds",
                ));
            }
            if lower < predecessor {
                match near(lower, predecessor, FrontOperationPolicy::FrontAlgebra) {
                    Ok(true) => {}
                    Ok(false) => {
                        let upper_near =
                            match near(upper, predecessor, FrontOperationPolicy::FrontAlgebra) {
                                Ok(value) => value,
                                Err(error) => return FrontierOutcome::Unknown(error),
                            };
                        let anchor = match checked(end - predecessor, "machine waiting span")
                            .and_then(|span| {
                                checked(span * slope, "machine waiting multiplication")
                            })
                            .and_then(|product| {
                                checked(value + product, "machine waiting accumulation")
                            }) {
                            Ok(value) => value,
                            Err(error) => {
                                return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error))
                            }
                        };
                        if !upper_near && budget.max_pairs < 3 {
                            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
                        }
                        if budget
                            .max_elapsed
                            .is_some_and(|limit| started.elapsed() >= limit)
                        {
                            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
                        }
                        let function = if upper_near {
                            PreparedSlopeFunction::from_prepared_pairs(vec![
                                (anchor, predecessor),
                                (slope, upper),
                            ])
                        } else {
                            PreparedSlopeFunction::machine_internal_zero_length(
                                anchor,
                                slope,
                                predecessor,
                                wait_slope,
                                upper,
                            )
                        };
                        return match function {
                            Ok(function) => FrontierOutcome::Complete(MachineWaitingEnvelope {
                                function,
                                predecessor: None,
                                waiting_bits: if upper_near { 0 } else { 1 << 2 },
                            }),
                            Err(error) => {
                                FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error))
                            }
                        };
                    }
                    Err(error) => return FrontierOutcome::Unknown(error),
                }
            }
            match near(upper, predecessor, FrontOperationPolicy::FrontAlgebra) {
                Ok(false) => {}
                Ok(true) => {
                    return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                        "unrecovered near-end machine waiting branch",
                    ))
                }
                Err(error) => return FrontierOutcome::Unknown(error),
            }
            let anchor = checked(end - predecessor, "machine waiting span")
                .and_then(|span| checked(span * slope, "machine waiting multiplication"))
                .and_then(|product| checked(value + product, "machine waiting accumulation"))
                .and_then(|v| {
                    checked(lower - end, "machine waiting lower span")
                        .and_then(|span| {
                            checked(span * wait_slope, "machine waiting lower multiplication")
                        })
                        .and_then(|product| {
                            checked(v + product, "machine waiting lower accumulation")
                        })
                });
            let anchor = match anchor {
                Ok(value) => value,
                Err(error) => return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
            };
            if budget.max_operations < 6 {
                return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
            }
            if budget
                .max_elapsed
                .is_some_and(|limit| started.elapsed() >= limit)
            {
                return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
            }
            return match PreparedSlopeFunction::from_prepared_pairs(vec![
                (anchor, lower),
                (wait_slope, upper),
            ]) {
                Ok(function) => FrontierOutcome::Complete(MachineWaitingEnvelope {
                    function,
                    predecessor: Some(predecessor),
                    waiting_bits: 1 << 1,
                }),
                Err(error) => FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
            };
        }
        // MAXSD selects its second operand on equality, including signed
        // zero. Preserve that order for both observed maximum operations.
        let start = if predecessor > lower {
            predecessor
        } else {
            lower
        };
        let finish = if end > upper { end } else { upper };
        let anchor = match checked(start - predecessor, "machine waiting span")
            .and_then(|span| checked(slope * span, "machine waiting multiplication"))
            .and_then(|product| checked(value + product, "machine waiting accumulation"))
        {
            Ok(value) => value,
            Err(error) => return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
        };
        let function = if start == finish {
            PreparedSlopeFunction::machine_zero_length(anchor, wait_slope, start, finish)
        } else {
            PreparedSlopeFunction::from_prepared_pairs(vec![(anchor, start), (wait_slope, finish)])
        };
        if budget
            .max_elapsed
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        match function {
            Ok(function) => FrontierOutcome::Complete(MachineWaitingEnvelope {
                function,
                predecessor: Some(predecessor),
                waiting_bits: 1 << 1,
            }),
            Err(error) => FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
        }
    }
}
