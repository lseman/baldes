//! Allocate candidate quotas across priorities and registered families.
use super::*;

pub(super) fn prepare_component_priority(
    proposals: &mut [Proposal],
    priority: f64,
    quota: usize,
    deadline: Instant,
) -> Option<()> {
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, proposal) in proposals.iter().enumerate() {
        if proposal.priority == priority && proposal.fresh {
            if let Some(ProducerFamily::ComponentGenerator(family)) = proposal.origin {
                groups.entry(family).or_default().push(index);
            }
        }
    }
    for members in groups.values() {
        let first = proposals[members[0]].component_admission.as_ref()?;
        let selected = first.publication.publish(quota, Some(deadline))?;
        let ranks: HashMap<_, _> = selected
            .into_iter()
            .enumerate()
            .map(|(rank, index)| (index, rank))
            .collect();
        for &index in members {
            let admission = proposals[index].component_admission.as_mut()?;
            admission.native_order = ranks.get(&admission.raw_index).copied();
        }
    }
    Some(())
}

fn component_view_member(proposal: &Proposal, native: bool) -> bool {
    proposal.component_admission.as_ref().is_none_or(|view| {
        if native {
            view.native_order.is_some()
        } else {
            view.legacy_order.is_some()
        }
    })
}

fn family_kind(family: &BranchFamilyRegistration) -> u8 {
    use BranchFamilyRegistration::*;
    match family {
        MappedFamily(_) | MappedRegistration(_) => 0,
        ComponentGenerator(_) => 1,
        PackingAssignment => 2,
        PackingResource => 3,
        PackingRyanFoster => 4,
        Cluster(_) => 5,
        ComponentClass(_) => 6,
        PathsPerNetwork(_) => 7,
    }
}

/// Resolve actual producer identities before candidate sorting. Different
/// kinds require explicitly declared order; no category ordering is inferred.
pub(super) fn registered_family_batches(
    proposals: &[Proposal],
    options: &ModelTreeOptions,
    declaration: &HashMap<BranchFamilyRegistration, usize>,
    priority: f64,
) -> Option<Vec<Vec<usize>>> {
    use BranchFamilyRegistration::*;
    let registrations = crate::master::model::family_registration::mapped_families(options);
    let mut families: Vec<(BranchFamilyRegistration, usize, Vec<usize>)> = Vec::new();
    let mut family_slots: HashMap<BranchFamilyRegistration, usize> = HashMap::new();
    for (index, proposal) in proposals.iter().enumerate() {
        if !proposal.fresh
            || proposal.priority != priority
            || !component_view_member(proposal, true)
        {
            continue;
        }
        let (family, creation_order) = match proposal.origin {
            Some(ProducerFamily::PackingAssignment)
                if options.branching_registry().packing.is_some() =>
            {
                (PackingAssignment, 0)
            }
            Some(ProducerFamily::PackingResource) => (PackingResource, 0),
            Some(ProducerFamily::PackingRyanFoster)
                if options.branching_registry().ryan_foster.is_some() =>
            {
                (PackingRyanFoster, 0)
            }
            Some(ProducerFamily::ComponentGenerator(registration))
                if registration < options.branching_registry().component_generators.len() =>
            {
                (ComponentGenerator(registration), registration)
            }
            Some(ProducerFamily::Cluster(registration))
                if registration < options.branching_registry().clusters.len()
                    && declaration.contains_key(&Cluster(registration)) =>
            {
                (Cluster(registration), registration)
            }
            Some(ProducerFamily::ComponentClass(registration))
                if registration < options.branching_registry().component_classes.len()
                    && declaration.contains_key(&ComponentClass(registration)) =>
            {
                (ComponentClass(registration), registration)
            }
            Some(ProducerFamily::PathsPerNetwork(registration))
                if registration < options.branching_registry().paths_per_network.len()
                    && declaration.contains_key(&PathsPerNetwork(registration)) =>
            {
                (PathsPerNetwork(registration), registration)
            }
            Some(_) => return None,
            None => {
                if !matches!(
                    proposal.restriction,
                    Restriction::Mapped(_) | Restriction::Aggregate { .. }
                ) {
                    return None;
                }
                registrations.get(&proposal.name)?.clone()
            }
        };
        if let Some(&slot) = family_slots.get(&family) {
            families[slot].2.push(index);
        } else {
            family_slots.insert(family.clone(), families.len());
            families.push((family, creation_order, vec![index]));
        }
    }
    let all_declared = families
        .iter()
        .all(|(family, _, _)| declaration.contains_key(family));
    let none_declared = families
        .iter()
        .all(|(family, _, _)| !declaration.contains_key(family));
    let same_kind = families.first().is_none_or(|first| {
        families
            .iter()
            .all(|(family, _, _)| family_kind(family) == family_kind(&first.0))
    });
    if families.len() > 1 && !all_declared && !(none_declared && same_kind) {
        return None;
    }
    if all_declared {
        families.sort_by_key(|(family, _, _)| declaration[family]);
    } else {
        families.sort_by_key(|(_, registration, _)| *registration);
    }
    Some(
        families
            .into_iter()
            .map(|(_, _, members)| members)
            .collect(),
    )
}

// Compatibility wrapper retained for the mapped-only regression fixtures.
#[cfg(test)]
pub(super) fn mapped_family_batches(
    proposals: &[Proposal],
    options: &ModelTreeOptions,
    priority: f64,
) -> Option<Vec<Vec<usize>>> {
    let declaration =
        crate::master::model::family_registration::registration_order(options).ok()?;
    registered_family_batches(proposals, options, &declaration, priority)
}

pub(super) fn select_component_view(
    proposals: &mut Vec<Proposal>,
    native: bool,
    declaration: &HashMap<BranchFamilyRegistration, usize>,
    options: &ModelTreeOptions,
) {
    proposals.retain(|proposal| component_view_member(proposal, native));
    let slots: Vec<_> = proposals
        .iter()
        .enumerate()
        .filter_map(|(index, proposal)| proposal.component_admission.as_ref().map(|_| index))
        .collect();
    let mut ranked = slots.clone();
    ranked.sort_by(|&a, &b| {
        let view_a = proposals[a].component_admission.as_ref().unwrap();
        let view_b = proposals[b].component_admission.as_ref().unwrap();
        if !native {
            return view_a.legacy_order.cmp(&view_b.legacy_order);
        }
        let ProducerFamily::ComponentGenerator(family_a) = proposals[a].origin.unwrap() else {
            unreachable!()
        };
        let ProducerFamily::ComponentGenerator(family_b) = proposals[b].origin.unwrap() else {
            unreachable!()
        };
        let order_a = declaration
            .get(&BranchFamilyRegistration::ComponentGenerator(family_a))
            .copied()
            .unwrap_or(family_a);
        let order_b = declaration
            .get(&BranchFamilyRegistration::ComponentGenerator(family_b))
            .copied()
            .unwrap_or(family_b);
        options.branching_registry().component_generators[family_b]
            .priority
            .total_cmp(&options.branching_registry().component_generators[family_a].priority)
            .then(order_a.cmp(&order_b))
            .then(view_a.native_order.cmp(&view_b.native_order))
    });
    let mut permutation: Vec<_> = (0..proposals.len()).collect();
    for (&slot, &index) in slots.iter().zip(&ranked) {
        permutation[slot] = index;
    }
    let mut values: Vec<_> = std::mem::take(proposals).into_iter().map(Some).collect();
    *proposals = permutation
        .into_iter()
        .map(|index| values[index].take().unwrap())
        .collect();
    for (ordinal, &slot) in slots.iter().enumerate() {
        if let Restriction::GeneratedComponent { ordinal: value, .. } =
            &mut proposals[slot].restriction
        {
            *value = ordinal;
        }
    }
}

pub(super) fn fresh_priorities(proposals: &[Proposal], options: &ModelTreeOptions) -> Vec<f64> {
    let mut priorities: Vec<_> =
        crate::master::model::family_registration::registered_priorities(options).collect();
    if options.branching_registry().branching != NetworkBranchingPolicy::Phased {
        priorities.extend(proposals.iter().map(|proposal| proposal.priority));
    } else {
        let p = &options.branching_registry().branch_priorities;
        priorities.extend([
            p.multiplicity,
            p.resource,
            p.assignment,
            p.master_variable,
            p.arc,
            p.window,
        ]);
    }
    priorities.sort_by(|a, b| b.total_cmp(a));
    priorities.dedup_by(|a, b| *a == *b);
    priorities
}

pub(super) fn fresh_budget<const D: usize>(
    output: &Output<D>,
    config: &strong::StrongBranchingOptions,
    history: &History,
) -> strong::CandidateBudget {
    let mut budget = strong::CandidateBudget::new(
        config.phases.first().map_or(0, |phase| phase.candidates),
        config
            .phases
            .first()
            .map_or(0., |phase| phase.subtree_ratio),
        strong::SubtreeEstimate {
            size: history
                .completed_estimate
                .unwrap_or(output.snapshot.state.mapped_subtree_size),
            priority: output.snapshot.state.mapped_subtree_priority,
        },
    );
    if history.completed_estimate.is_some() {
        budget.use_history();
    }
    budget
}

/// Keep the quota used for screening together with the candidates it admitted.
pub(super) struct Admission<const D: usize> {
    pub(super) candidates: Vec<Candidate<D>>,
    pub(super) budget: strong::CandidateBudget,
    pub(super) priority_cutoff: f64,
}

pub(super) fn admit<const D: usize>(
    proposals: Vec<Proposal>,
    output: &Output<D>,
    options: &ModelTreeOptions,
    history: &mut History,
    config: &strong::StrongBranchingOptions,
    families: Option<&HashMap<BranchFamilyRegistration, usize>>,
    gap: f64,
) -> Admission<D> {
    let mut budget = fresh_budget(output, config, history);
    let priorities = fresh_priorities(&proposals, options);
    let (batches, fresh, priority_cutoff) = if let Some(declaration) = families {
        let (families, cutoff) = strong::fresh_family_batches(
            budget.quota,
            &priorities,
            Some(&mut budget),
            |priority, _| {
                registered_family_batches(&proposals, options, declaration, priority)
                    .expect("family admission preflight and selected view agree")
            },
        );
        (families, Vec::new(), cutoff)
    } else {
        let (fresh, cutoff) = strong::fresh_batches_with_budget(
            budget.quota,
            &priorities,
            Some(&mut budget),
            |priority| {
                proposals
                    .iter()
                    .enumerate()
                    .filter_map(|(index, proposal)| {
                        (proposal.fresh && proposal.priority == priority).then_some(index)
                    })
                    .collect()
            },
        );
        (Vec::new(), fresh, cutoff)
    };
    let limit = budget.quota;
    // Native history admission uses the actual fresh-loop cutoff, including
    // empty registered priority families, and reserves at most half the quota.
    let mut ranked = vec![];
    if options.branching_registry().use_branching_history
        && output.snapshot.state.node_depth > 0
        && gap > 0.
    {
        ranked = proposals
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                if !p.history_eligible
                    || priority_cutoff
                        - (1e-6 + p.priority.abs().max(priority_cutoff.abs()) * 1e-10)
                        > p.priority
                {
                    return None;
                }
                let prediction = if matches!(
                    p.restriction,
                    Restriction::Aggregate { .. }
                        | Restriction::Component(_)
                        | Restriction::GeneratedComponent { .. }
                ) {
                    history.prediction_from_fraction(&p.history_key, p.lower_fraction(), gap)
                } else {
                    history.prediction(&p.history_key, p.value, gap)
                };
                prediction.map(|(stage, score)| (i, stage, score, p.name.clone()))
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.1.cmp(&a.1)
                // Predictions are finite. IEEE equality keeps both zero signs
                // tied so the generator name decides, as for other equal scores.
                .then_with(|| b.2.partial_cmp(&a.2).unwrap())
                .then_with(|| a.3.cmp(&b.3))
        });
        ranked.truncate(limit / 2);
    }
    history.ranked += ranked.len();
    let fresh = if families.is_some() {
        let historical_names: HashSet<_> = ranked
            .iter()
            .map(|r| proposals[r.0].history_exclusion_key())
            .collect();
        strong::allocate_family_batches(batches, limit - ranked.len(), |&i| {
            historical_names.contains(proposals[i].history_exclusion_key())
        })
    } else {
        fresh
    };
    let mut slots: Vec<_> = proposals.into_iter().map(Some).collect();
    let mut next: Vec<_> = ranked.iter().filter_map(|r| slots[r.0].take()).collect();
    next.extend(fresh.into_iter().filter_map(|i| slots[i].take()));
    let mut proposals = next;
    proposals.truncate(limit);
    // A retained generator exists before any child evaluation. A skipped or
    // interrupted screen can still yield committed-child history later.
    for proposal in &proposals {
        history.remember_proposal(proposal, options);
    }
    let candidates = proposals
        .into_iter()
        .enumerate()
        .map(|(order, proposal)| Candidate {
            proposal,
            children: None,
            usable: true,
            score: 0.,
            stages: vec![],
            last_exact: None,
            order,
            first_child_order: None,
            trial_order: None,
            generator_order: false,
            subtree_size: 1e12,
            evaluated: vec![],
            estimates: vec![],
            proof_bounds: vec![],
        })
        .collect();

    Admission {
        candidates,
        budget,
        priority_cutoff,
    }
}
