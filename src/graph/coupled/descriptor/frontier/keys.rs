//! Machine keys and minimum witnesses for slope fronts.
use super::*;

impl SlopeFront {
    /// Compute the backward wrapper's key after a successful machine
    /// transition. This key is a machine quantity, not a source-domain
    /// objective bound. Mode 4 leaves the wrapper's sentinel in place.
    pub fn machine_backward_key(
        &self,
        mode: i32,
        terminal_ceiling: f64,
        budget: FrontierBudget,
    ) -> FrontierOutcome<f64> {
        let mut work = Work::new(budget);
        if self.components.len() != 1 {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine backward key requires one front",
            ));
        }
        if budget.max_components == 0 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        let pairs = self.components[0].pairs();
        if pairs.len() > 12 {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine backward key pair count",
            ));
        }
        if pairs.len() > budget.max_pairs {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if let Err(reason) = work.charge(1) {
            return FrontierOutcome::Unknown(reason);
        }
        if mode == 4 {
            return FrontierOutcome::Complete(1e12);
        }
        if !terminal_ceiling.is_finite() {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine backward key ceiling",
            ));
        }
        let (mut value, mut coordinate) = pairs[0];
        let mut maximum = value;
        for &(slope, end) in &pairs[1..] {
            if let Err(reason) = work.charge(1) {
                return FrontierOutcome::Unknown(reason);
            }
            // The native key scan propagates IEEE arithmetic through a
            // retained empty NaN segment. Its ordered maximum comparison
            // keeps the preceding finite maximum when the next value is NaN.
            value += (end - coordinate) * slope;
            // MAXSD takes the preceding maximum on an equal comparison.
            if value > maximum {
                maximum = value;
            }
            coordinate = end;
        }
        if let Err(reason) = work.charge(0) {
            return FrontierOutcome::Unknown(reason);
        }
        match checked(
            terminal_ceiling - maximum,
            "machine backward key subtraction",
        ) {
            Ok(key) => FrontierOutcome::Complete(key),
            Err(error) => FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
        }
    }

    /// Reproduce the stored forward machine key for the recovered single
    /// internal-zero-width front after a successful extension. `mode` is the
    /// reference resource mode integer; mode 4 retains the sentinel. This
    /// value is diagnostic and is not a source-control bound or a witness.
    pub fn machine_internal_forward_key(
        &self,
        mode: i32,
        budget: FrontierBudget,
    ) -> FrontierOutcome<f64> {
        if mode != 4 {
            return match self.machine_internal_forward_minimum(budget) {
                FrontierOutcome::Complete(witness) => FrontierOutcome::Complete(witness.value),
                FrontierOutcome::Empty => FrontierOutcome::Empty,
                FrontierOutcome::Unknown(reason) => FrontierOutcome::Unknown(reason),
            };
        }
        let mut work = Work::new(budget);
        if self.components.len() != 1 || !self.components[0].has_internal_zero_length() {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine forward key requires one internal zero-length segment",
            ));
        }
        if budget.max_components < 1 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if budget.max_pairs < self.components[0].pairs().len() {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if let Err(reason) = work.charge(1) {
            return FrontierOutcome::Unknown(reason);
        }
        FrontierOutcome::Complete(1e12)
    }

    /// Ordered endpoint minimum for the recovered single internal-zero-width
    /// machine front. The coordinate identifies the first scanned endpoint
    /// attaining the returned value; it is not a source-control witness, and
    /// endpoint-tolerant reevaluation may select a different value. This is
    /// diagnostic and is not a directed lower bound or route certificate.
    pub fn machine_internal_forward_minimum(
        &self,
        budget: FrontierBudget,
    ) -> FrontierOutcome<FrontAlgebraWitness> {
        let mut work = Work::new(budget);
        if self.components.len() != 1 || !self.components[0].has_internal_zero_length() {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine forward minimum requires one internal zero-length segment",
            ));
        }
        if budget.max_components < 1 {
            return FrontierOutcome::Unknown(FrontierUnknown::ComponentLimit);
        }
        if budget.max_pairs < self.components[0].pairs().len() {
            return FrontierOutcome::Unknown(FrontierUnknown::PairLimit);
        }
        if let Err(reason) = work.charge(1 + 3 * (self.components[0].pairs().len() - 1)) {
            return FrontierOutcome::Unknown(reason);
        }
        let pairs = self.components[0].pairs();
        let (mut value, mut coordinate) = pairs[0];
        let mut minimum = value;
        let mut minimum_coordinate = coordinate;
        for &(slope, end) in &pairs[1..] {
            value = match checked(end - coordinate, "machine key span")
                .and_then(|span| checked(span * slope, "machine key multiplication"))
                .and_then(|product| checked(value + product, "machine key accumulation"))
            {
                Ok(value) => value,
                Err(error) => return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error)),
            };
            // MINSD uses the previous minimum as its second operand, so it
            // retains that value on equality, including signed-zero ties.
            if value < minimum {
                minimum = value;
                minimum_coordinate = end;
            }
            coordinate = end;
        }
        if let Err(reason) = work.charge(0) {
            return FrontierOutcome::Unknown(reason);
        }
        FrontierOutcome::Complete(FrontAlgebraWitness {
            coordinate: minimum_coordinate,
            value: minimum,
            component: 0,
            provenance: self.provenance.clone(),
        })
    }

    /// Minimum of the computed slope front, not of a separate source program.
    /// Ordered endpoint accumulation suffices for each monotone slope segment.
    pub fn minimum(&self, budget: FrontierBudget) -> FrontierOutcome<FrontAlgebraWitness> {
        if self.has_machine_zero_length() {
            return FrontierOutcome::Unknown(FrontierUnknown::Unsupported(
                "machine zero-length segment minimum",
            ));
        }
        let mut work = Work::new(budget);
        let mut best: Option<(f64, f64, usize)> = None;
        for (component, function) in self.components.iter().enumerate() {
            let (mut value, mut x) = function.pairs()[0];
            for (index, &(slope, end)) in function.pairs().iter().enumerate() {
                if let Err(reason) = work.charge(1) {
                    return FrontierOutcome::Unknown(reason);
                }
                if index > 0 {
                    let next = checked(end - x, "minimum span")
                        .and_then(|span| checked(slope * span, "minimum multiplication"))
                        .and_then(|product| checked(value + product, "minimum accumulation"));
                    match next {
                        Ok(next) => value = next,
                        Err(error) => {
                            return FrontierOutcome::Unknown(FrontierUnknown::Arithmetic(error))
                        }
                    }
                    x = end;
                }
                if best.as_ref().map_or(true, |old| value < old.1) {
                    best = Some((x, value, component));
                }
            }
        }
        match best {
            Some((coordinate, value, component)) => {
                FrontierOutcome::Complete(FrontAlgebraWitness {
                    coordinate,
                    value,
                    component,
                    provenance: self.provenance.clone(),
                })
            }
            None => FrontierOutcome::Empty,
        }
    }
}
