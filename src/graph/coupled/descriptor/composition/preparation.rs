//! Machine inversion, initial limits and arc input preparation.
use super::*;

/// Literal vector inversion used by machine arc initialization. Unlike source
/// inversion, this retains representable collapsed endpoint coordinates. A
/// nonfinite reciprocal or an unrepresentable array remains unknown.
pub fn machine_inverse(
    function: &PreparedSlopeFunction,
    budget: FrontierBudget,
) -> FrontierOutcome<PreparedSlopeFunction> {
    finish((|| {
        let mut work = Work::new(budget);
        work.pairs(function.pairs().len())?;
        work.charge(function.pairs().len().saturating_mul(6))?;
        let (mut value, mut coordinate) = function.pairs()[0];
        let mut output = Vec::with_capacity(function.pairs().len());
        output.push((coordinate, value));
        for &(slope, end) in &function.pairs()[1..] {
            work.charge(0)?;
            let span = checked(end - coordinate, "machine inverse span")?;
            let product = checked(span * slope, "machine inverse multiplication")?;
            value = checked(value + product, "machine inverse endpoint")?;
            let reciprocal = checked(1. / slope, "machine inverse reciprocal")?;
            output.push((reciprocal, value));
            coordinate = end;
        }
        let result = PreparedSlopeFunction::from_machine_pairs(output)
            .map_err(FrontierUnknown::Arithmetic)?;
        work.charge(0)?;
        Ok(Some(result))
    })())
}

/// The three distinct machine-program vectors prepared for one paired arc.
/// These are intermediate arrays, not a source-control feasibility certificate.
#[derive(Clone, Debug)]
pub struct MachinePreparedInputs {
    pub forward: PreparedSlopeFunction,
    pub inverse: PreparedSlopeFunction,
    pub sum: PreparedSlopeFunction,
}

/// Bounded machine values computed while initializing one paired arc.
/// These values are not source-domain feasibility or pricing certificates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MachineInitialLimits {
    /// The prepared forward lookup at the tail lower bound.
    pub forward_at_tail_lower: f64,
    /// The corrected first scalar used by forward continuation.
    pub tail_limit: f64,
    /// The corrected mapped upper value retained by the initializer.
    pub mapped_upper: f64,
}

/// Prepared arc vectors and finite initialization limits. These are machine
/// program inputs, not a source-control or pricing certificate.
#[derive(Clone, Debug)]
pub struct MachineArcPreparation {
    pub inputs: MachinePreparedInputs,
    pub limits: MachineInitialLimits,
}

/// Prepare machine vectors from explicitly supplied, already prepared inputs
/// and compute the reference initializer's bounded limit branch. This does not
/// infer truncation, dependent map entries, resource identity, or graph bounds.
/// Both stages share one elapsed deadline and a bounded work allowance.
pub fn prepare_machine_arc(
    truncated: &PreparedSlopeFunction,
    dependent: &PreparedSlopeFunction,
    tail_lower: f64,
    tail_upper: f64,
    head_upper: f64,
    budget: FrontierBudget,
) -> FrontierOutcome<MachineArcPreparation> {
    let started = Instant::now();
    // Forward and inverse vectors preserve the truncated array's pair count.
    // The initial-limit scan charges two pair checks, two forward lookups,
    // one inverse lookup and four branch operations.
    let Some(limit_work) = truncated
        .pairs()
        .len()
        .checked_mul(3)
        .and_then(|work| work.checked_add(6))
    else {
        return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
    };
    let limit_work = limit_work.min(budget.max_operations / 2);
    let Some(input_work) = budget.max_operations.checked_sub(limit_work) else {
        return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
    };
    let stage_budget = |max_operations| -> Result<FrontierBudget> {
        let remaining = budget
            .max_elapsed
            .map(|limit| limit.saturating_sub(started.elapsed()));
        if remaining.is_some_and(|limit| limit.is_zero()) {
            return Err(FrontierUnknown::Deadline);
        }
        Ok(FrontierBudget {
            max_operations,
            max_elapsed: remaining,
            ..budget
        })
    };
    let first_budget = match stage_budget(input_work) {
        Ok(value) => value,
        Err(reason) => return FrontierOutcome::Unknown(reason),
    };
    let inputs = match prepare_machine_inputs(truncated, dependent, first_budget) {
        FrontierOutcome::Complete(value) => value,
        FrontierOutcome::Empty => {
            return FrontierOutcome::Unknown(unsupported("machine arc preparation empty"));
        }
        FrontierOutcome::Unknown(reason) => return FrontierOutcome::Unknown(reason),
    };
    let second_budget = match stage_budget(limit_work) {
        Ok(value) => value,
        Err(reason) => return FrontierOutcome::Unknown(reason),
    };
    let limits = match machine_initial_limits(
        &inputs.forward,
        &inputs.inverse,
        tail_lower,
        tail_upper,
        head_upper,
        second_budget,
    ) {
        FrontierOutcome::Complete(value) => value,
        FrontierOutcome::Empty => {
            return FrontierOutcome::Unknown(unsupported("machine arc limits empty"));
        }
        FrontierOutcome::Unknown(reason) => return FrontierOutcome::Unknown(reason),
    };
    if budget
        .max_elapsed
        .is_some_and(|limit| started.elapsed() >= limit)
    {
        return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
    }
    FrontierOutcome::Complete(MachineArcPreparation { inputs, limits })
}

/// Compute the recovered finite initial-limit branch using separately
/// prepared forward and inverse vectors. Lookup sentinel `1e12` is treated
/// exactly like an out-of-domain return, including a genuine value of `1e12`.
/// Unknown includes the reference's diagnostic branches and does not assert
/// source infeasibility. This does not install inputs or invoke pricing.
pub fn machine_initial_limits(
    forward: &PreparedSlopeFunction,
    inverse: &PreparedSlopeFunction,
    tail_lower: f64,
    tail_upper: f64,
    head_upper: f64,
    budget: FrontierBudget,
) -> FrontierOutcome<MachineInitialLimits> {
    let result = (|| {
        if !tail_lower.is_finite() || !tail_upper.is_finite() || !head_upper.is_finite() {
            return Err(unsupported("machine initial limit inputs"));
        }
        let mut work = Work::new(budget);
        work.pairs(forward.pairs().len())?;
        work.pairs(inverse.pairs().len())?;
        // Reserve both forward lookups, the inverse lookup and branch work.
        let operations = forward
            .pairs()
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(inverse.pairs().len()))
            .and_then(|n| n.checked_add(4))
            .ok_or(FrontierUnknown::WorkLimit)?;
        work.charge(operations)?;
        let lookup = |function: &PreparedSlopeFunction, coordinate: f64| -> Result<Option<f64>> {
            function
                .machine_vector_value_and_segment(coordinate)
                .map(|value| value.map(|(value, _)| value).filter(|&value| value != 1e12))
                .map_err(FrontierUnknown::Arithmetic)
        };
        let first = lookup(forward, tail_lower)?
            .ok_or_else(|| unsupported("machine initial lower lookup sentinel"))?;
        let inverse_upper = lookup(inverse, head_upper)?;
        let forward_upper = lookup(forward, tail_upper)?;
        // MINSD takes its second operand on equality, including signed zero.
        let min_second = |first: f64, second: f64| {
            if first < second {
                first
            } else {
                second
            }
        };
        let (tail_limit, mapped_upper) = match (inverse_upper, forward_upper) {
            (Some(z), Some(y)) => (min_second(tail_upper, z), min_second(head_upper, y)),
            (None, Some(y)) => (tail_upper, y),
            (Some(z), None) => (z, head_upper),
            (None, None) => return Err(unsupported("machine initial upper lookup sentinels")),
        };
        work.charge(0)?;
        Ok(MachineInitialLimits {
            forward_at_tail_lower: first,
            tail_limit,
            mapped_upper,
        })
    })();
    match result {
        Ok(limits) => FrontierOutcome::Complete(limits),
        Err(reason) => FrontierOutcome::Unknown(reason),
    }
}

/// Prepare the recovered finite machine vectors from an already truncated
/// base vector and an already prepared dependent vector. This does not perform
/// the reference's truncation, map lookup or graph initialization. Its bounded
/// inverse and composition operations can return unknown for machine behavior
/// that the prepared representation cannot express.
pub fn prepare_machine_inputs(
    truncated: &PreparedSlopeFunction,
    dependent: &PreparedSlopeFunction,
    budget: FrontierBudget,
) -> FrontierOutcome<MachinePreparedInputs> {
    let started = Instant::now();
    let forward_work = match truncated.pairs().len().checked_mul(2) {
        Some(value) => value,
        None => return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit),
    };
    let inverse_work = match truncated
        .pairs()
        .len()
        .checked_mul(6)
        .and_then(|work| work.checked_add(1))
    {
        Some(value) => value,
        None => return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit),
    };
    // A machine array accepted by the following check has at most twelve
    // pairs. For smaller budgets retain the earlier quarter-budget limit,
    // so a short output is not rejected merely by reserving for twelve.
    let check_work = 72usize.min(budget.max_operations / 4);
    let Some(composition_work) = budget
        .max_operations
        .checked_sub(forward_work)
        .and_then(|work| work.checked_sub(inverse_work))
        .and_then(|work| work.checked_sub(check_work))
    else {
        return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
    };
    if budget.max_components == 0 {
        return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
    }
    if truncated.pairs().len() > budget.max_pairs || dependent.pairs().len() > budget.max_pairs {
        return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
    }
    let remaining = |max_operations| -> std::result::Result<FrontierBudget, FrontierUnknown> {
        let remaining = budget
            .max_elapsed
            .map(|limit| limit.saturating_sub(started.elapsed()));
        if remaining.is_some_and(|limit| limit.is_zero()) {
            return Err(FrontierUnknown::Deadline);
        }
        Ok(FrontierBudget {
            max_operations,
            max_elapsed: remaining,
            ..budget
        })
    };
    if let Err(reason) = remaining(forward_work) {
        return FrontierOutcome::Unknown(reason);
    }
    let forward = match truncated.machine_forward_from_truncated() {
        Ok(value) => value,
        Err(error) => return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
    };
    let inverse_budget = match remaining(inverse_work) {
        Ok(value) => value,
        Err(reason) => return FrontierOutcome::Unknown(reason),
    };
    let inverse = match machine_inverse(&forward, inverse_budget) {
        FrontierOutcome::Complete(value) => value,
        FrontierOutcome::Empty => {
            return FrontierOutcome::Unknown(unsupported("machine inverse preparation empty"))
        }
        FrontierOutcome::Unknown(reason) => return FrontierOutcome::Unknown(reason),
    };
    let (lower, upper) = inverse.domain();
    let composition_budget = match remaining(composition_work) {
        Ok(value) => value,
        Err(reason) => return FrontierOutcome::Unknown(reason),
    };
    let sum = match compose_increasing(
        dependent,
        &inverse,
        lower,
        upper,
        FrontOperationPolicy::FrontAlgebra,
        composition_budget,
    ) {
        FrontierOutcome::Complete(value) => value,
        FrontierOutcome::Empty => {
            return FrontierOutcome::Unknown(unsupported("machine sum preparation empty"))
        }
        FrontierOutcome::Unknown(reason) => return FrontierOutcome::Unknown(reason),
    };
    // The initializer checks the composed fixed array before consuming it.
    // Its first segment is exempt from coordinate-separation checks; later
    // coordinates must strictly increase outside the machine tolerance band.
    if sum.pairs().len() > 12 {
        return FrontierOutcome::Unknown(unsupported("machine prepared sum output check"));
    }
    let check_budget = match remaining(check_work) {
        Ok(value) => value,
        Err(reason) => return FrontierOutcome::Unknown(reason),
    };
    let mut work = Work::new(check_budget);
    if let Err(reason) = work.charge(sum.pairs().len().saturating_mul(6)) {
        return FrontierOutcome::Unknown(reason);
    }
    match sum.check_machine_array() {
        Ok(true) => {}
        Ok(false) => {
            return FrontierOutcome::Unknown(unsupported("machine prepared sum output check"));
        }
        Err(error) => return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
    }
    if let Err(reason) = work.charge(0) {
        return FrontierOutcome::Unknown(reason);
    }
    if let Err(reason) = remaining(0) {
        return FrontierOutcome::Unknown(reason);
    }
    FrontierOutcome::Complete(MachinePreparedInputs {
        forward,
        inverse,
        sum,
    })
}
