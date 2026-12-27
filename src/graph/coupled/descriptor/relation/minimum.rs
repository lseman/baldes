//! Ordered stream minima and constant front comparisons.
use super::*;

impl PairedFrontOperations {
    /// Merge the ordered machine streams, carrying the selected operand and
    /// near-tie state. Losing-operand endpoints advance without manufacturing
    /// output pieces. This operation does not certify source-model feasibility.
    pub fn machine_minimum_streams(
        fixed: &PreparedSlopeFunction,
        vector: &PreparedSlopeFunction,
        budget: FrontierBudget,
    ) -> FrontierOutcome<PreparedSlopeFunction> {
        let started = Instant::now();
        let a = fixed.pairs();
        let b = vector.pairs();
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if a.len() > budget.max_pairs || b.len() > budget.max_pairs {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if a.is_empty() || b.is_empty() || a.len() > 12 {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine minimum stream geometry",
            ));
        }
        if budget.max_operations < a.len().saturating_add(b.len()).saturating_mul(64) {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        }
        let compute = || -> Result<PreparedSlopeFunction, FrontierUnknown> {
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
                    "machine minimum stream domain",
                ));
            }
            let (mut i, mut j) = (1usize, 1usize);
            let (mut av, mut bv) = (a[0].0, b[0].0);
            let (mut ax, mut bx) = (a[0].1, b[0].1);
            let mut previous_order = 0i8;
            let b_start = if near(ax, bx)? {
                bv
            } else {
                // This lookup snaps to a near vector knot before returning
                // its value, unlike the ordinary point-evaluation helper.
                while j < b.len() && b[j].1 < ax {
                    deadline()?;
                    bv = bv + ((b[j].1 - bx) * b[j].0);
                    bx = b[j].1;
                    j += 1;
                }
                let &(slope, end) = b.get(j).ok_or(FrontierUnknown::Unsupported(
                    "machine minimum stream start lookup",
                ))?;
                if near(end, ax)? {
                    bv = bv + ((end - bx) * slope);
                    bx = end;
                    j += 1;
                    bv
                } else {
                    previous_order = -1;
                    bv + ((ax - bx) * slope)
                }
            };
            let mut choose_a = av <= b_start;
            let mut previous_tie = near(av, b_start)?;
            let mut output = vec![(if choose_a { av } else { b_start }, ax)];
            let append = |output: &mut Vec<(f64, f64)>,
                          slope: f64,
                          end: f64|
             -> Result<(), FrontierUnknown> {
                if output.len() > 1
                    && slope.is_finite()
                    && output.last().unwrap().0.is_finite()
                    && near(output.last().unwrap().0, slope)?
                {
                    // Both slope and endpoint are overwritten on a merge.
                    *output.last_mut().unwrap() = (slope, end);
                } else {
                    if output.len() >= 12 || output.len() >= budget.max_pairs {
                        return Err(FrontierUnknown::PairLimit);
                    }
                    output.push((slope, end));
                }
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
                // The native value comparison's unordered branch retains the
                // current operand; slope coalescing below remains ordered.
                let tie = ay.is_nan() || by.is_nan() || near(ay, by)?;
                let next_a = if tie { choose_a } else { ay <= by };
                if choose_a != next_a {
                    // A tie at a jointly consumed previous endpoint changes
                    // selection without an artificial zero-width crossing.
                    if !(previous_tie && previous_order == 0) {
                        let ai = aend - (ae * a[i].0);
                        let bi = bend - (be * b[j].0);
                        let denominator = a[i].0 - b[j].0;
                        if denominator == 0. {
                            return Err(FrontierUnknown::Unsupported(
                                "machine minimum stream parallel crossing",
                            ));
                        }
                        let crossing = (bi - ai) / denominator;
                        append(
                            &mut output,
                            if choose_a { a[i].0 } else { b[j].0 },
                            crossing,
                        )?;
                    }
                    append(&mut output, if next_a { a[i].0 } else { b[j].0 }, x)?;
                } else if (choose_a && order != 1) || (!choose_a && order != -1) {
                    append(&mut output, if choose_a { a[i].0 } else { b[j].0 }, x)?;
                }
                choose_a = next_a;
                previous_tie = tie;
                previous_order = order;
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
            if output.len() == 1 {
                if budget.max_pairs < 2 {
                    return Err(FrontierUnknown::PairLimit);
                }
                output.push((0., output[0].1));
            }
            deadline()?;
            PreparedSlopeFunction::from_machine_output_pairs(output)
                .map_err(FrontierUnknown::Arithmetic)
        };
        match compute() {
            Ok(value) => FrontierOutcome::Complete(value),
            Err(FrontierUnknown::Unsupported("machine minimum stream domain")) => {
                FrontierOutcome::Empty
            }
            Err(reason) => FrontierOutcome::Unknown(reason),
        }
    }

    /// Apply the recovered aligned segment minimum to a sequence of ordinary
    /// segments, retaining each input's ordered endpoint accumulation.
    pub fn machine_minimum_aligned_streams(
        fixed: &PreparedSlopeFunction,
        vector: &PreparedSlopeFunction,
        budget: FrontierBudget,
    ) -> FrontierOutcome<PreparedSlopeFunction> {
        let started = Instant::now();
        let a = fixed.pairs();
        let b = vector.pairs();
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if a.len() < 2
            || a.len() != b.len()
            || a.len() > 12
            || fixed.has_internal_zero_length()
            || vector.has_internal_zero_length()
            || fixed.has_machine_only_geometry()
            || vector.has_machine_only_geometry()
            || !a.iter().zip(b).all(|(x, y)| x.1.to_bits() == y.1.to_bits())
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine aligned minimum geometry",
            ));
        }
        if a.len() > budget.max_pairs {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        let required = a.len().saturating_mul(64);
        if budget.max_operations < required {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        }
        let compute = || -> Result<PreparedSlopeFunction, FrontierUnknown> {
            let mut output = Vec::with_capacity(a.len());
            let mut a_value = a[0].0;
            let mut b_value = b[0].0;
            for index in 1..a.len() {
                let start = a[index - 1].1;
                let end = a[index].1;
                if end <= start || near(start, end)? {
                    return Err(FrontierUnknown::Unsupported(
                        "machine aligned minimum short segment",
                    ));
                }
                let first =
                    PreparedSlopeFunction::from_prepared_pairs(vec![(a_value, start), a[index]])
                        .map_err(FrontierUnknown::Arithmetic)?;
                let second =
                    PreparedSlopeFunction::from_prepared_pairs(vec![(b_value, start), b[index]])
                        .map_err(FrontierUnknown::Arithmetic)?;
                let remaining = budget
                    .max_elapsed
                    .map(|limit| limit.saturating_sub(started.elapsed()));
                if remaining.is_some_and(|limit| limit.is_zero()) {
                    return Err(FrontierUnknown::Deadline);
                }
                let part = match Self::machine_minimum_separated_segments(
                    &first,
                    &second,
                    FrontierBudget {
                        max_operations: 64,
                        max_elapsed: remaining,
                        ..budget
                    },
                ) {
                    FrontierOutcome::Complete(value) => value,
                    FrontierOutcome::Empty => {
                        return Err(FrontierUnknown::Unsupported(
                            "machine aligned minimum empty segment",
                        ))
                    }
                    FrontierOutcome::Unknown(reason) => return Err(reason),
                };
                if output.is_empty() {
                    output.push(part.pairs()[0]);
                }
                for &segment in &part.pairs()[1..] {
                    if output.len() > 1 && near(output.last().unwrap().0, segment.0)? {
                        *output.last_mut().unwrap() = segment;
                        continue;
                    }
                    if output.len() >= 12 || output.len() >= budget.max_pairs {
                        return Err(FrontierUnknown::PairLimit);
                    }
                    output.push(segment);
                }
                let span = finite(end - start)?;
                a_value = finite(a_value + finite(span * a[index].0)?)?;
                b_value = finite(b_value + finite(span * b[index].0)?)?;
            }
            PreparedSlopeFunction::from_machine_pairs(output).map_err(FrontierUnknown::Arithmetic)
        };
        match compute() {
            Ok(result) => FrontierOutcome::Complete(result),
            Err(reason) => FrontierOutcome::Unknown(reason),
        }
    }

    /// Minimum of an ordinary reduced front and a covering constant or
    /// aligned piecewise-linear vector when one stays strictly below the other.
    pub fn machine_minimum_constant_multisegment(
        fixed: &PreparedSlopeFunction,
        vector: &PreparedSlopeFunction,
        budget: FrontierBudget,
    ) -> FrontierOutcome<PreparedSlopeFunction> {
        let started = Instant::now();
        let f = fixed.pairs();
        let v = vector.pairs();
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if f.len() > budget.max_pairs || v.len() > budget.max_pairs {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if budget.max_operations < f.len().saturating_mul(12) {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        }
        let constant = v.len() == 2 && v[1].0.to_bits() == 0.0f64.to_bits();
        let aligned =
            v.len() == f.len() && f.iter().zip(v).all(|(a, b)| a.1.to_bits() == b.1.to_bits());
        if f.len() < 2
            || f.len() > 12
            || v.len() < 2
            || fixed.has_internal_zero_length()
            || fixed.has_machine_only_geometry()
            || vector.has_internal_zero_length()
            || vector.has_machine_only_geometry()
            || (!constant && !aligned)
            || f[0].1 < v[0].1
            || f.last().unwrap().1 > v.last().unwrap().1
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine multi-segment minimum geometry",
            ));
        }
        if aligned
            && f.iter()
                .zip(v)
                .all(|(a, b)| a.0.to_bits() == b.0.to_bits() && a.1.to_bits() == b.1.to_bits())
        {
            let mut value = f[0].0;
            for index in 1..f.len() {
                if f[index].1 <= f[index - 1].1
                    || matches!(near(f[index].1, f[index - 1].1), Ok(true) | Err(_))
                    || (index > 1 && matches!(near(f[index].0, f[index - 1].0), Ok(true) | Err(_)))
                {
                    return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                        "machine multi-segment minimum equal geometry",
                    ));
                }
                let span = f[index].1 - f[index - 1].1;
                let product = f[index].0 * span;
                value += product;
                if !span.is_finite() || !product.is_finite() || !value.is_finite() {
                    return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                        "machine multi-segment minimum equal arithmetic",
                    ));
                }
            }
            if budget
                .max_elapsed
                .is_some_and(|limit| started.elapsed() >= limit)
            {
                return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
            }
            return FrontierOutcome::Complete(fixed.clone());
        }
        let calculate = || -> Result<(bool, f64), FrontierUnknown> {
            if (f[0].1.to_bits() != v[0].1.to_bits() && near(f[0].1, v[0].1)?)
                || (f.last().unwrap().1.to_bits() != v.last().unwrap().1.to_bits()
                    && near(f.last().unwrap().1, v.last().unwrap().1)?)
            {
                return Err(FrontierUnknown::Unsupported("machine minimum near domain"));
            }
            let mut bound = if f[0].1.to_bits() == v[0].1.to_bits() {
                v[0].0
            } else {
                finite(v[0].0 + finite(v[1].0 * finite(f[0].1 - v[0].1)?)?)?
            };
            let below = f[0].0 < bound;
            let initial_bound = bound;
            let mut value = f[0].0;
            let mut x = f[0].1;
            if near(value, bound)? {
                return Err(FrontierUnknown::Unsupported(
                    "machine multi-segment minimum near value",
                ));
            }
            for (index, &(slope, end)) in f.iter().enumerate().skip(1) {
                if end <= x || near(x, end)? || (index > 1 && near(f[index - 1].0, slope)?) {
                    return Err(FrontierUnknown::Unsupported(
                        "machine multi-segment minimum reduction",
                    ));
                }
                value = finite(value + finite(slope * finite(end - x)?)?)?;
                if !constant {
                    if index > 1 && near(v[index - 1].0, v[index].0)? {
                        return Err(FrontierUnknown::Unsupported(
                            "machine multi-segment minimum vector reduction",
                        ));
                    }
                    bound = finite(bound + finite(v[index].0 * finite(end - x)?)?)?;
                }
                if near(value, bound)? || (value < bound) != below {
                    return Err(FrontierUnknown::Unsupported(
                        "machine multi-segment minimum crossing",
                    ));
                }
                x = end;
            }
            Ok((below, initial_bound))
        };
        let (below, bound) = match calculate() {
            Ok(value) => value,
            Err(reason) => return FrontierOutcome::Unknown(reason),
        };
        if budget
            .max_elapsed
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        if below {
            FrontierOutcome::Complete(fixed.clone())
        } else if !constant {
            FrontierOutcome::Complete(vector.clone())
        } else {
            match PreparedSlopeFunction::from_prepared_pairs(vec![
                (bound, f[0].1),
                (v[1].0, f.last().unwrap().1),
            ]) {
                Ok(value) => FrontierOutcome::Complete(value),
                Err(error) => FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
            }
        }
    }

    /// Mode-4 meeting coordinate for two ordinary, common-end one-segment
    /// machine fronts. This is not a source-domain feasibility certificate.
    /// Unrecovered and exceptional cases return unknown.
    pub fn machine_mode_four_single_segment_meeting(
        forward: &PreparedSlopeFunction,
        backward: &PreparedSlopeFunction,
        budget: FrontierBudget,
    ) -> FrontierOutcome<f64> {
        let started = Instant::now();
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if budget.max_pairs < 2 {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if budget.max_operations < 24 {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        }
        let f = forward.pairs();
        let b = backward.pairs();
        if forward.has_machine_only_geometry()
            || backward.has_machine_only_geometry()
            || f.len() != 2
            || b.len() != 2
            || f[1].1.to_bits() != b[1].1.to_bits()
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine meeting geometry",
            ));
        }
        let calculate = || -> Result<f64, FrontierUnknown> {
            let start = if b[0].1 > f[0].1 { b[0].1 } else { f[0].1 };
            if start >= f[1].1 || near(start, f[1].1)? {
                return Err(FrontierUnknown::Unsupported(
                    "machine meeting short interval",
                ));
            }
            if f[0].1 != b[0].1 && near(f[0].1, b[0].1)? {
                return Err(FrontierUnknown::Unsupported("machine meeting near starts"));
            }
            let lookup = |function: &PreparedSlopeFunction| match function
                .evaluate(start, EvaluationPolicy::EndpointTolerance)
            {
                Ok(Some(value)) if value != 1e12 => Ok(value),
                Ok(_) => Err(FrontierUnknown::Unsupported("machine meeting sentinel")),
                Err(error) => Err(FrontierUnknown::Arithmetic(error)),
            };
            let f_start = lookup(forward)?;
            let b_start = lookup(backward)?;
            if f_start == 1e12 || b_start == 1e12 {
                return Err(FrontierUnknown::Unsupported("machine meeting sentinel"));
            }
            if near(f_start, b_start)? || f_start <= b_start {
                return Ok(start);
            }
            let span = finite(f[1].1 - start)?;
            let f_end = finite(f_start + finite(f[1].0 * span)?)?;
            let b_end = finite(b_start + finite(b[1].0 * span)?)?;
            if f_end > b_end && !near(f_end, b_end)? {
                return Err(FrontierUnknown::Unsupported(
                    "machine meeting requires later scan",
                ));
            }
            let denominator = finite(f[1].0 - b[1].0)?;
            if denominator == 0. {
                return Err(FrontierUnknown::Unsupported("machine meeting equal slopes"));
            }
            let numerator = finite(
                finite(finite(b_end - f_end)? + finite(f[1].1 * f[1].0)?)?
                    - finite(b[1].1 * b[1].0)?,
            )?;
            finite(numerator / denominator)
        };
        let result = match calculate() {
            Ok(result) => result,
            Err(reason) => return FrontierOutcome::Unknown(reason),
        };
        if budget
            .max_elapsed
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        FrontierOutcome::Complete(result)
    }

    /// Recover the bounded minimum of two aligned, separated constant
    /// machine fronts. This is not a source-domain dominance certificate.
    /// Input endpoints must be bit-identical, the slopes positive zero, and
    /// the constants outside the machine tolerance band. Endpoints must not
    /// themselves be near. This is not a source-control certificate.
    pub fn machine_minimum_separated_constants(
        fixed: &PreparedSlopeFunction,
        vector: &PreparedSlopeFunction,
        budget: FrontierBudget,
    ) -> FrontierOutcome<PreparedSlopeFunction> {
        let started = Instant::now();
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if budget.max_pairs < 2 {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if budget.max_operations < 12 {
            return FrontierOutcome::Unknown(FrontierUnknown::WorkLimit);
        }
        if fixed.has_machine_only_geometry()
            || vector.has_machine_only_geometry()
            || fixed.pairs().len() != 2
            || vector.pairs().len() != 2
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine minimum constant geometry",
            ));
        }
        let a = fixed.pairs();
        let b = vector.pairs();
        if a[0].1.to_bits() != b[0].1.to_bits()
            || a[1].0.to_bits() != 0.0f64.to_bits()
            || b[1].0.to_bits() != 0.0f64.to_bits()
            || a[1].1.to_bits() != b[1].1.to_bits()
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine minimum constant bounds",
            ));
        }
        match near(a[0].1, a[1].1) {
            Ok(false) => {}
            Ok(true) => {
                return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                    "machine minimum short interval",
                ));
            }
            Err(reason) => return FrontierOutcome::Unknown(reason),
        }
        if a.iter().zip(b).all(|(left, right)| {
            left.0.to_bits() == right.0.to_bits() && left.1.to_bits() == right.1.to_bits()
        }) {
            if budget
                .max_elapsed
                .is_some_and(|limit| started.elapsed() >= limit)
            {
                return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
            }
            return FrontierOutcome::Complete(fixed.clone());
        }
        match near(a[0].0, b[0].0) {
            Ok(false) => {}
            Ok(true) => {
                return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                    "machine minimum near constants",
                ));
            }
            Err(reason) => return FrontierOutcome::Unknown(reason),
        }
        if budget
            .max_elapsed
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        // The smaller anchor wins; the endpoint is copied from the fixed
        // input. Both recovered slopes are positive zero.
        let value = if a[0].0 < b[0].0 { a[0].0 } else { b[0].0 };
        let result = match PreparedSlopeFunction::from_prepared_pairs(vec![
            (value, a[0].1),
            (0.0, a[1].1),
        ]) {
            Ok(result) => result,
            Err(error) => return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
        };
        if budget
            .max_elapsed
            .is_some_and(|limit| started.elapsed() >= limit)
        {
            return FrontierOutcome::Unknown(FrontierUnknown::Deadline);
        }
        FrontierOutcome::Complete(result)
    }
}
