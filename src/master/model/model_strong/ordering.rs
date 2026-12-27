//! Order proposals while preserving the slots of unrelated families.
use super::*;

/// Reorder registered mapped candidates within their family slots, keeping
/// unrelated generators in place. Input proposals are sorted by priority.
pub(super) fn rank_mapped_slots(
    proposals: &[Proposal],
    options: &ModelTreeOptions,
    order: &mut [usize],
) {
    let variables = &options.branching_registry().mapped_variables;
    let selection = &options.branching_registry().branch_selection;
    let registrations: HashMap<&str, usize> = variables
        .iter()
        .enumerate()
        .map(|(index, variable)| (variable.name.as_str(), index))
        .collect();
    let mut groups: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    let mut first_at_level = 0;
    for (index, proposal) in proposals.iter().enumerate() {
        if index > 0
            && (exceeds(proposals[first_at_level].priority, proposal.priority)
                || exceeds(proposal.priority, proposals[first_at_level].priority))
        {
            first_at_level = index;
        }
        if let Some(name) = proposal
            .mapped_registration_name()
            .filter(|name| !selection.contains_key(*name))
        {
            if let Some(&registration) = registrations.get(name) {
                groups
                    .entry(first_at_level)
                    .or_default()
                    .push((index, registration));
            }
        }
    }
    for slots in groups.values() {
        let mut registered = slots.clone();
        registered.sort_by_key(|&(_, registration)| registration);
        let indices: HashMap<&str, usize> = slots
            .iter()
            .map(|&(index, _)| (proposals[index].name.as_str(), index))
            .collect();
        let ranked = crate::master::model::model_mapping::rank_candidates_with_selection(
            registered.iter().map(|&(index, registration)| {
                (
                    &variables[registration],
                    selection_value(&proposals[index], options),
                )
            }),
            selection,
        );
        for (&(slot, _), (variable, _)) in slots.iter().zip(ranked) {
            order[slot] = indices[variable.name.as_str()];
        }
    }
}

/// Exact family levels partition disjoint slots, so group iteration order has
/// no effect on the resulting proposal permutation. Normalize signed zero to
/// preserve floating-point equality without rescanning the proposal registry.
pub(super) fn rank_count_slots<const D: usize>(
    proposals: &[Proposal],
    options: &ModelTreeOptions,
    output: &Output<D>,
    order: &mut [usize],
) {
    let mut path_groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    let mut groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (index, proposal) in proposals.iter().enumerate() {
        let level = if proposal.priority == 0. {
            0
        } else {
            proposal.priority.to_bits()
        };
        match proposal.restriction {
            Restriction::PathCount { .. }
                if !options
                    .branching_registry()
                    .branch_selection
                    .contains_key(&proposal.name) =>
            {
                path_groups.entry(level).or_default().push(index)
            }
            Restriction::Multiplicity { .. } => groups.entry(level).or_default().push(index),
            _ => {}
        }
    }
    let mut path_order = None;
    for slots in path_groups.values() {
        let mut ranked = slots.clone();
        // Small registries are faster with their contiguous linear scan. Large
        // registries share one lookup table across every priority group.
        let registration =
            if slots.len() > 1 && options.branching_registry().paths_per_network.len() >= 128 {
                Some(path_order.get_or_insert_with(|| {
                    options
                        .branching_registry()
                        .paths_per_network
                        .iter()
                        .enumerate()
                        .map(|(index, path)| (path.network, index))
                        .collect::<HashMap<_, _>>()
                }))
            } else {
                None
            };
        let rank = |index: usize| match proposals[index].restriction {
            Restriction::PathCount { network } => registration.as_ref().map_or_else(
                || {
                    options
                        .branching_registry()
                        .paths_per_network
                        .iter()
                        .position(|path| path.network == network)
                        .unwrap_or(usize::MAX)
                },
                |ranks| ranks.get(&network).copied().unwrap_or(usize::MAX),
            ),
            _ => usize::MAX,
        };
        ranked.sort_by(|&a, &b| {
            let distance = |index: usize| (proposals[index].value.fract() - 0.5).abs();
            distance(a)
                .total_cmp(&distance(b))
                .then_with(|| rank(a).cmp(&rank(b)))
        });
        for (&slot, index) in slots.iter().zip(ranked) {
            order[slot] = index;
        }
    }
    let mut network_order = None;
    for slots in groups.values() {
        let mut registered = slots.clone();
        let registration = if slots.len() > 1 && output.snapshot.state.oracles.len() >= 128 {
            Some(network_order.get_or_insert_with(|| {
                output
                    .snapshot
                    .state
                    .oracles
                    .iter()
                    .enumerate()
                    .map(|(index, oracle)| (oracle.network.id, index))
                    .collect::<HashMap<_, _>>()
            }))
        } else {
            None
        };
        registered.sort_by_key(|&index| match proposals[index].restriction {
            Restriction::Multiplicity { network } => registration.as_ref().map_or_else(
                || {
                    output
                        .snapshot
                        .state
                        .oracles
                        .iter()
                        .position(|oracle| oracle.network.id == network)
                        .unwrap_or(usize::MAX)
                },
                |ranks| ranks.get(&network).copied().unwrap_or(usize::MAX),
            ),
            _ => unreachable!(),
        });
        for (&slot, index) in slots.iter().zip(registered) {
            order[slot] = index;
        }
    }
}

/// Fresh generated aggregates enter the candidate set before full activity
/// refresh. Keep that selection view separate from split/history activity.
pub(super) fn selection_value(proposal: &Proposal, _options: &ModelTreeOptions) -> f64 {
    if proposal.fresh && matches!(proposal.restriction, Restriction::Aggregate { .. }) {
        1.
    } else {
        proposal.value
    }
}

pub(super) fn order_proposals(proposals: &mut Vec<Proposal>, options: &ModelTreeOptions) {
    let registration = crate::master::model::family_registration::selection_order(options);
    let less = |a: &Proposal, b: &Proposal| {
        if exceeds(a.priority, b.priority) {
            return true;
        }
        if exceeds(b.priority, a.priority) {
            return false;
        }
        let metadata = |proposal: &Proposal| {
            let name = proposal.mapped_registration_name().or_else(|| {
                matches!(
                    proposal.origin,
                    Some(
                        ProducerFamily::Cluster(_)
                            | ProducerFamily::ComponentClass(_)
                            | ProducerFamily::PathsPerNetwork(_)
                            | ProducerFamily::PackingAssignment
                    )
                )
                .then_some(proposal.name.as_str())
            })?;
            options
                .branching_registry()
                .branch_selection
                .get(name)
                .zip(registration.get(name))
        };
        if let (Some((a_selection, &a_registration)), Some((b_selection, &b_registration))) =
            (metadata(a), metadata(b))
        {
            return crate::master::model::model_mapping::selection_before(
                a_selection,
                selection_value(a, options),
                a_registration,
                b_selection,
                selection_value(b, options),
                b_registration,
            );
        }
        let a_value = selection_value(a, options);
        let b_value = selection_value(b, options);
        let a_fraction = (a_value - a_value.round()).abs();
        let b_fraction = (b_value - b_value.round()).abs();
        if exceeds(a_fraction, b_fraction) {
            return true;
        }
        if exceeds(b_fraction, a_fraction) {
            return false;
        }
        options
            .branching_registry()
            .packing
            .as_ref()
            .map_or(std::cmp::Ordering::Equal, |packing| {
                let key = |proposal: &Proposal| {
                    if proposal.origin == Some(ProducerFamily::PackingAssignment) {
                        packing.tie_key(&proposal.name)
                    } else {
                        (1, 0, 0)
                    }
                };
                key(a).cmp(&key(b))
            })
            .then_with(|| a.name.cmp(&b.name))
            .is_lt()
    };
    // Tolerant comparisons are not transitive over chains of nearby levels.
    // Preserve ordered-set insertion/rebalancing rather than passing them to
    // Rust's comparison sort. Registration order distinguishes exact ties.
    let mut set = crate::cuts::shared::rbtree::CandidateSet::new();
    for index in 0..proposals.len() {
        set.insert_by(index, |a, b| {
            less(&proposals[a], &proposals[b]) || (!less(&proposals[b], &proposals[a]) && a < b)
        });
    }
    let mut slots: Vec<_> = std::mem::take(proposals).into_iter().map(Some).collect();
    *proposals = set
        .ordered()
        .into_iter()
        .map(|(_, index)| slots[index].take().unwrap())
        .collect();
}

pub(super) fn ranked_proposals<const D: usize>(
    mut proposals: Vec<Proposal>,
    options: &ModelTreeOptions,
    output: &Output<D>,
) -> Vec<Proposal> {
    order_proposals(&mut proposals, options);
    // Multiplicity generators are visited in pricing registration order,
    // including unequal fractional counts. Keep their priority-family slots
    // and the ordering of every other generator unchanged.
    let mut order: Vec<_> = (0..proposals.len()).collect();
    // Explicit mapped variables use the same in-family comparator as the
    // non-strong path. Reorder only their own slots: packing and other
    // families retain their separately defined tie rules and priorities.
    rank_mapped_slots(&proposals, options, &mut order);
    let component_slots: Vec<_> = proposals
        .iter()
        .enumerate()
        .filter_map(|(index, p)| match p.restriction {
            Restriction::GeneratedComponent { ordinal, .. } => Some((index, ordinal)),
            _ => None,
        })
        .collect();
    let mut ranked_components = component_slots.clone();
    ranked_components.sort_by_key(|&(_, ordinal)| ordinal);
    for (&(slot, _), (index, _)) in component_slots.iter().zip(ranked_components) {
        order[slot] = index;
    }
    // Explicit path-count separation ranks by distance to one half, unlike
    // the inferred empty-component family, which keeps network order.
    rank_count_slots(&proposals, options, output, &mut order);
    let mut slots: Vec<_> = proposals.into_iter().map(Some).collect();
    order
        .into_iter()
        .map(|i| slots[i].take().unwrap())
        .collect()
}
