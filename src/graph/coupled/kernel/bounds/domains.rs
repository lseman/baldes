//! Bounded, descending interval propagation for complete physical routes.
//!
//! Every intermediate iterate encloses all feasible source/sink route states.
//! Reaching the work limit weakens pruning; it never proves infeasibility by
//! exhaustion. No finite-walk or acyclicity assumption is introduced here.
use super::super::{transitions::NumericOperation, Graph, PreparedTransitions, Window};
use super::Range;

type Domain = Option<Vec<Range>>;

impl RouteDomains {
    pub(in super::super) fn contains_vertex(&self, vertex: usize) -> bool {
        vertex < self.vertices
    }
    pub(in super::super) fn entry(&self, vertex: usize) -> Option<&[Range]> {
        self.forward.get(vertex)?.as_deref()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(in super::super) struct RouteDomains {
    pub(in super::super) endpoints: Vec<(usize, usize)>,
    pub(in super::super) source: usize,
    pub(in super::super) sink: usize,
    vertices: usize,
    pub(in super::super) possible: Vec<bool>,
    pub(in super::super) forward: Vec<Domain>,
    pub(in super::super) backward: Vec<Domain>,
    pub(in super::super) passes: usize,
    pub(in super::super) converged: bool,
}
fn intersect(values: &mut [Range], bounds: &[Range]) -> Option<()> {
    for (value, bound) in values.iter_mut().zip(bounds) {
        value.lo = value.lo.max(bound.lo);
        value.hi = value.hi.min(bound.hi);
        if value.lo > value.hi {
            return None;
        }
    }
    Some(())
}

fn restrict(domain: Domain, previous: &Domain, opposite: &Domain) -> Domain {
    let mut values = domain?;
    intersect(&mut values, previous.as_deref()?)?;
    intersect(&mut values, opposite.as_deref()?)?;
    Some(values)
}

fn include(target: &mut Domain, values: &[Range]) {
    if let Some(target) = target {
        for (target, value) in target.iter_mut().zip(values) {
            target.lo = target.lo.min(value.lo);
            target.hi = target.hi.max(value.hi);
        }
    } else {
        *target = Some(values.to_vec());
    }
}
fn constrain(value: Range, bounds: Window) -> Option<Range> {
    let value = Range {
        lo: value.lo.max(bounds.lower),
        hi: value.hi.min(bounds.upper),
    };
    (value.lo <= value.hi).then_some(value)
}
fn image(operations: &[NumericOperation], values: &mut [Range]) -> Option<()> {
    for operation in operations {
        match *operation {
            NumericOperation::BaseMap {
                slot,
                bounds,
                ref function,
            } => {
                values[slot] = constrain(function.range(values[slot])?, bounds)?;
            }
            NumericOperation::StateCost {
                parent,
                ref function,
            } => {
                values[parent] = constrain(values[parent], function.prepared_domain())?;
            }
            NumericOperation::Cumulative {
                slot, increment, ..
            } => {
                values[slot] = values[slot].add(Range::point(increment));
            }
            NumericOperation::PiecewiseLinear {
                slot,
                parent,
                bounds,
                ref function,
            } => {
                values[parent] = constrain(values[parent], function.prepared_domain())?;
                let delta = function.range(values[parent])?;
                values[slot] = constrain(values[slot].add(delta), bounds)?;
            }
            NumericOperation::Dependent {
                slot,
                parent,
                offset,
                factor,
                bounds,
            } => {
                let delta = Range::point(offset).add(Range::point(factor).multiply(values[parent]));
                values[slot] = constrain(values[slot].add(delta), bounds)?;
            }
        }
    }
    Some(())
}
// Enclose exact operands of a rounded addition producing a value in this
// interval. A subtraction alone would miss preimages at rounding boundaries.
fn unround(value: Range) -> Range {
    fn down(x: f64) -> f64 {
        if x == f64::NEG_INFINITY {
            return x;
        }
        if x == 0. {
            return -f64::from_bits(1);
        }
        f64::from_bits(if x > 0. {
            x.to_bits() - 1
        } else {
            x.to_bits() + 1
        })
    }
    Range {
        lo: down(value.lo),
        hi: -down(-value.hi),
    }
}
fn preimage(
    operations: &[NumericOperation],
    entry: &[Range],
    output: &[Range],
    values: &mut [Range],
) -> Option<()> {
    values.copy_from_slice(entry);
    image(operations, values)?;
    intersect(values, output)?;
    for operation in operations.iter().rev() {
        let (slot, delta) = match *operation {
            NumericOperation::BaseMap {
                slot, ref function, ..
            } => {
                values[slot] = function.preimage(entry[slot], values[slot])?;
                continue;
            }
            NumericOperation::StateCost {
                parent,
                ref function,
            } => {
                values[parent] = constrain(values[parent], function.prepared_domain())?;
                continue;
            }
            NumericOperation::Cumulative {
                slot, increment, ..
            } => (slot, Range::point(increment)),
            NumericOperation::PiecewiseLinear {
                slot,
                parent,
                ref function,
                ..
            } => {
                values[parent] = constrain(values[parent], function.prepared_domain())?;
                (slot, function.range(values[parent])?)
            }
            NumericOperation::Dependent {
                slot,
                parent,
                offset,
                factor,
                ..
            } => (
                slot,
                Range::point(offset).add(Range::point(factor).multiply(values[parent])),
            ),
        };
        let value = unround(values[slot]).subtract(delta);
        values[slot] = Range {
            lo: value.lo.max(entry[slot].lo),
            hi: value.hi.min(entry[slot].hi),
        };
        if values[slot].lo > values[slot].hi {
            return None;
        }
    }
    Some(())
}
impl RouteDomains {
    pub(in super::super) fn prepare<const D: usize>(
        g: &Graph<D>,
        transitions: &PreparedTransitions,
        baseline: &[Range],
        initial: &[f64],
    ) -> Self {
        let count = g.vertices.len();
        let mut result = Self {
            endpoints: g.arcs.iter().map(|arc| (arc.tail, arc.head)).collect(),
            source: g.source,
            sink: g.sink,
            vertices: count,
            possible: transitions.arcs.iter().map(|arc| !arc.impossible).collect(),
            forward: vec![Some(baseline.to_vec()); count],
            backward: vec![Some(baseline.to_vec()); count],
            passes: 0,
            converged: false,
        };
        // Graph validation owns malformed topology. Preparation must not panic
        // when called before that validation, or infer pruning from it.
        if g.source >= count
            || g.sink >= count
            || g.arcs
                .iter()
                .any(|arc| arc.tail >= count || arc.head >= count)
        {
            return result;
        }
        let root: Vec<_> = initial.iter().copied().map(Range::point).collect();
        let mut scratch = baseline.to_vec();
        for _ in 0..count.clamp(1, 64) {
            let mut forward = vec![None; count];
            forward[g.source] = Some(root.clone());
            for (index, arc) in g.arcs.iter().enumerate() {
                if !result.possible[index] {
                    continue;
                }
                if let Some(entry) = &result.forward[arc.tail] {
                    scratch.copy_from_slice(entry);
                    if image(&transitions.arcs[index].operations, &mut scratch).is_some() {
                        include(&mut forward[arc.head], &scratch);
                    }
                }
            }
            for (vertex, value) in forward.iter_mut().enumerate() {
                *value = restrict(
                    value.take(),
                    &result.forward[vertex],
                    &result.backward[vertex],
                );
            }
            let mut backward = vec![None; count];
            backward[g.sink] = forward[g.sink].clone();
            for (index, arc) in g.arcs.iter().enumerate() {
                if !result.possible[index] {
                    continue;
                }
                if let (Some(entry), Some(exit)) = (&forward[arc.tail], &result.backward[arc.head])
                {
                    if preimage(
                        &transitions.arcs[index].operations,
                        entry,
                        exit,
                        &mut scratch,
                    )
                    .is_some()
                    {
                        include(&mut backward[arc.tail], &scratch);
                    }
                }
            }
            for (vertex, value) in backward.iter_mut().enumerate() {
                *value = restrict(value.take(), &result.backward[vertex], &forward[vertex]);
            }
            let unchanged = forward == result.forward && backward == result.backward;
            result.forward = forward;
            result.backward = backward;
            result.passes += 1;
            let mut removed = false;
            for (index, arc) in g.arcs.iter().enumerate() {
                if !result.possible[index] {
                    continue;
                }
                let possible = match (&result.forward[arc.tail], &result.backward[arc.head]) {
                    (Some(entry), Some(exit)) => preimage(
                        &transitions.arcs[index].operations,
                        entry,
                        exit,
                        &mut scratch,
                    )
                    .is_some(),
                    _ => false,
                };
                if !possible {
                    result.possible[index] = false;
                    removed = true;
                }
            }
            if unchanged && !removed {
                result.converged = true;
                break;
            }
        }
        result
    }
    pub(in super::super) fn matches<const D: usize>(&self, g: &Graph<D>) -> bool {
        self.source == g.source
            && self.sink == g.sink
            && self.vertices == g.vertices.len()
            && self.endpoints.len() == g.arcs.len()
            && self
                .endpoints
                .iter()
                .zip(&g.arcs)
                .all(|(&(tail, head), arc)| tail == arc.tail && head == arc.head)
    }
}
