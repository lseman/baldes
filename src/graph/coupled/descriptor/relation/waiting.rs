//! Backward waiting and intersection scans.
use super::*;

impl PairedFrontOperations {
    /// Recover the first scan point of the machine backward-waiting helper.
    ///
    /// The caller supplies the finite anchor `(value, coordinate)` of an
    /// already computed minimum front, the initial forward lookup, target,
    /// and the reference's already converted integer waiting rate. This does
    /// not compute or validate that minimum, inspect later scan points, or
    /// certify a source route. Sentinel ambiguity and unmatched anchors are
    /// unknown rather than infeasibility.
    pub fn machine_backward_wait_first_point(
        anchor: (f64, f64),
        initial: f64,
        target: f64,
        waiting_rate: i32,
        budget: FrontierBudget,
    ) -> FrontierOutcome<f64> {
        let started = Instant::now();
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if budget.max_pairs == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if budget.max_operations < 8 {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        }
        if budget
            .max_elapsed
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        let (value, coordinate) = anchor;
        if [value, coordinate, initial, target]
            .iter()
            .any(|v| !v.is_finite() || *v == 1e12)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine backward waiting first-point inputs",
            ));
        }
        let (position, adjusted) = if coordinate > initial {
            let adjusted = finite(coordinate - initial)
                .and_then(|span| finite(f64::from(waiting_rate) * span))
                .and_then(|product| finite(target + product));
            match adjusted {
                Ok(value) => (coordinate, value),
                Err(reason) => return FrontierOutcome::Unknown(reason),
            }
        } else {
            (initial, target)
        };
        match near(value, adjusted) {
            Ok(true) => {}
            Ok(false) => {
                return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                    "unrecovered machine backward waiting later scan",
                ));
            }
            Err(reason) => return FrontierOutcome::Unknown(reason),
        }
        let waiting = match finite(position - initial) {
            Ok(value) => value,
            Err(reason) => return FrontierOutcome::Unknown(reason),
        };
        if budget
            .max_elapsed
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        FrontierOutcome::Complete(waiting)
    }

    /// Recover waiting from the next backward entry: clip its copied front,
    /// take the machine minimum, then scan its stored endpoints in order.
    /// Diagnostic/no-intersection branches are unknown, never infeasibility.
    pub fn machine_backward_waiting(
        next: &PreparedSlopeFunction,
        input: &MachineBackwardInputs<'_>,
        initial: f64,
        target: f64,
        mode: i32,
        budget: FrontierBudget,
    ) -> FrontierOutcome<f64> {
        Self::machine_backward_waiting_with_debug(next, input, initial, target, mode, 0, budget)
    }

    /// Run the waiting scan with the resource's diagnostic level.
    pub fn machine_backward_waiting_with_debug(
        next: &PreparedSlopeFunction,
        input: &MachineBackwardInputs<'_>,
        initial: f64,
        target: f64,
        _mode: i32,
        debug_level: i32,
        budget: FrontierBudget,
    ) -> FrontierOutcome<f64> {
        let started = Instant::now();
        let count = next.pairs().len();
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if count > budget.max_pairs || input.dependent_upper.pairs().len() > budget.max_pairs {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if count == 0
            || count > 12
            || !initial.is_finite()
            || !target.is_finite()
            || !input.waiting_lower.is_finite()
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine backward waiting inputs",
            ));
        }
        let reserved = count.saturating_mul(16).saturating_add(160);
        let Some(minimum_work) = budget.max_operations.checked_sub(reserved) else {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        };
        let compute = || -> Result<f64, FrontierUnknown> {
            let deadline = || -> Result<Option<std::time::Duration>, FrontierUnknown> {
                let remaining = budget
                    .max_elapsed
                    .map(|limit| limit.saturating_sub(started.elapsed()));
                if remaining.is_some_and(|limit| limit.is_zero()) {
                    return Err(FrontierUnknown::Deadline);
                }
                Ok(remaining)
            };
            deadline()?;
            let pairs = next.pairs();
            if debug_level > 1
                && initial > pairs.last().unwrap().1
                && !near(initial, pairs.last().unwrap().1)?
            {
                return Err(FrontierUnknown::Unsupported(
                    "machine backward waiting initial diagnostic",
                ));
            }
            let mut clipped = None;
            let lower = input.waiting_lower;
            if lower > pairs[0].1 && !near(lower, pairs[0].1)? {
                let mut value = pairs[0].0;
                let mut previous = pairs[0].1;
                let mut first = 1;
                while let Some(&(slope, end)) = pairs.get(first) {
                    deadline()?;
                    if lower < end && !near(end, lower)? {
                        break;
                    }
                    value = finite(value + finite(slope * finite(end - previous)?)?)?;
                    previous = end;
                    first += 1;
                }
                if first == count {
                    if near(pairs.last().unwrap().1, lower)? {
                        clipped = Some(
                            PreparedSlopeFunction::machine_zero_length(value, 0., lower, lower)
                                .map_err(FrontierUnknown::Arithmetic)?,
                        );
                    }
                } else {
                    let anchor =
                        finite(value + finite(finite(lower - previous)? * pairs[first].0)?)?;
                    let mut output = Vec::with_capacity(count - first + 1);
                    output.push((anchor, lower));
                    output.extend_from_slice(&pairs[first..]);
                    clipped = Some(
                        PreparedSlopeFunction::from_machine_pairs(output)
                            .map_err(FrontierUnknown::Arithmetic)?,
                    );
                }
            }
            let minimum = match Self::machine_minimum_streams(
                clipped.as_ref().unwrap_or(next),
                input.dependent_upper,
                FrontierBudget {
                    max_operations: minimum_work,
                    max_elapsed: deadline()?,
                    ..budget
                },
            ) {
                FrontierOutcome::Complete(value) => value,
                FrontierOutcome::Empty => {
                    return Err(FrontierUnknown::Unsupported(
                        "machine backward waiting minimum empty",
                    ))
                }
                FrontierOutcome::Unknown(reason) => return Err(reason),
            };
            let mut position = initial;
            let mut adjusted = target;
            let mut value = minimum.pairs()[0].0;
            let mut previous = minimum.pairs()[0].1;
            for (index, &(slope, coordinate)) in minimum.pairs().iter().enumerate() {
                deadline()?;
                if position < coordinate {
                    let span = finite(coordinate - position)?;
                    adjusted = finite(adjusted + finite(f64::from(input.waiting_rate) * span)?)?;
                    position = coordinate;
                }
                if index != 0 {
                    value = finite(value + finite(finite(coordinate - previous)? * slope)?)?;
                }
                if near(value, adjusted)? {
                    return finite(position - initial);
                }
                previous = coordinate;
            }
            Err(FrontierUnknown::Unsupported(
                "machine backward waiting no intersection",
            ))
        };
        match compute() {
            Ok(value) => FrontierOutcome::Complete(value),
            Err(reason) => FrontierOutcome::Unknown(reason),
        }
    }
}
