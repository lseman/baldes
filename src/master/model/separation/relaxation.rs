//! Tighten selection and NG relaxations and identify forbidden columns.
use super::*;

/// Whether a positive generated column violates its network's original
/// selection, independent of the current remembered relaxation.
pub(super) fn has_improper_selection<const D: usize>(
    state: &State<D>,
    master: &ClpMaster,
    tags: &[i32],
) -> Result<bool> {
    if !state
        .oracles
        .iter()
        .any(|oracle| oracle.network.graph.selection_relaxed())
    {
        return Ok(false);
    }
    for (column, &tag) in tags.iter().enumerate() {
        if tag < 0 || master.values().get(column).copied().unwrap_or(0.) <= 1e-9 {
            continue;
        }
        let route = state
            .routes
            .get(tag as usize)
            .ok_or_else(|| invalid("unknown selection route"))?;
        let oracle = state
            .oracles
            .iter()
            .find(|o| o.network.id == route.network)
            .ok_or_else(|| invalid("unknown selection network"))?;
        let Some(kernel) = oracle
            .network
            .graph
            .coupled_kernel()
            .filter(|k| k.selection_relaxed())
        else {
            continue;
        };
        let arcs = route
            .route
            .arcs
            .iter()
            .map(|id| oracle.index.get(id).copied())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid("unknown selection arc"))?;
        if !kernel.selection_proper(&arcs) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Tighten relaxed selections on each network and remove loaded columns that
/// the strengthened relaxation no longer permits. Used when no single-network
/// cut separator is installed.
pub(in crate::master::model) fn tighten_selections<const D: usize>(
    state: &mut State<D>,
    master: &ClpMaster,
    tags: &[i32],
) -> Result<(usize, Vec<usize>)> {
    let mut removed = Vec::new();
    let mut changed = false;
    for oracle in &mut state.oracles {
        let Some(kernel) = oracle
            .network
            .graph
            .coupled_kernel()
            .filter(|k| k.selection_relaxed())
        else {
            continue;
        };
        let mut paths = Vec::new();
        let mut improper = false;
        let mut loaded = Vec::new();
        for (column, &tag) in tags.iter().enumerate() {
            if tag < 0 {
                continue;
            }
            let route = state
                .routes
                .get(tag as usize)
                .ok_or_else(|| invalid("unknown selection route"))?;
            if route.network != oracle.network.id {
                continue;
            }
            loaded.push((column, &route.route));
            let value = master.values().get(column).copied().unwrap_or(0.);
            if value <= 1e-9 {
                continue;
            }
            let arcs = route
                .route
                .arcs
                .iter()
                .map(|id| oracle.index.get(id).copied())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| invalid("unknown selection arc"))?;
            improper |= !kernel.selection_proper(&arcs);
            paths.push(crate::graph::relaxation::FractionalPath {
                arcs: route.route.arcs.clone(),
                value,
            });
        }
        if !improper {
            continue;
        }
        let strengthened = oracle.solver.strengthen_selection(&paths)?;
        let before = removed.len();
        let mut relaxation = oracle.solver.route_relaxation();
        for (column, route) in loaded {
            if !relaxation.accepts(&route.nodes, &route.arcs)? {
                removed.push(column);
            }
        }
        if strengthened == 0 && removed.len() == before {
            return Err(incomplete("relaxed selection could not be tightened"));
        }
        changed = true;
    }
    removed.sort_unstable();
    removed.dedup();
    Ok((usize::from(changed), removed))
}

impl<const D: usize> Round<'_, D> {
    /// Whether the master solution uses a route breaking a relaxed selection.
    pub(super) fn uses_improper_selection(&self) -> bool {
        self.tagged.iter().any(|&(column, tag)| {
            if self.values[column] <= 1e-9 {
                return false;
            }
            let route = &self.state.routes[tag];
            let Ok(oracle) = self.oracle_of(route.network) else {
                return false;
            };
            let Some(kernel) = oracle
                .network
                .graph
                .coupled_kernel()
                .filter(|kernel| kernel.selection_relaxed())
            else {
                return false;
            };
            route
                .route
                .arcs
                .iter()
                .map(|id| oracle.index.get(id).copied())
                .collect::<Option<Vec<_>>>()
                .is_some_and(|arcs| !kernel.selection_proper(&arcs))
        })
    }

    /// Dynamic NG strengthening and relaxed-selection tightening; marks the
    /// master columns the stronger relaxation forbids for removal.
    pub(super) fn improve_relaxation(&mut self, rank_one_in_master: bool) -> Result<bool> {
        let mut changed = false;
        for index in 0..self.state.oracles.len() {
            let network = self.state.oracles[index].network.id;
            let paths: Vec<_> = self
                .tagged
                .iter()
                .filter(|&&(column, tag)| {
                    self.values[column] > 1e-9 && self.state.routes[tag].network == network
                })
                .map(|&(column, tag)| crate::graph::relaxation::FractionalPath {
                    arcs: self.route(tag).arcs.clone(),
                    value: self.values[column],
                })
                .collect();
            let solver = &mut self.state.oracles[index].solver;
            let selection = solver.strengthen_selection(&paths)?;
            let option = |name: &str| solver.options.get(name);
            let mode = option("BALDESdynamicNGmode")? as i32;
            let ng = if mode == 0 || (mode < 0 && rank_one_in_master) {
                0
            } else {
                let controls = crate::graph::relaxation::Controls {
                    mode: mode.abs(),
                    max_vertex_size: option("BALDESmaxNGneighbourhoodSize")?.max(0.) as usize,
                    max_average_size: option("BALDESmaxNGaverNeighbourhoodSize")?.max(0.) as usize,
                    max_columns: option("BALDESmaxNumOfColumnsInDynamicNG")?.max(0.) as usize,
                    max_cycle_size: option("BALDESmaxCycleSizeInDynamicNG")? as i32,
                    mirror: false,
                };
                solver.strengthen_ng(&paths, &controls)?.columns_forbidden
            };
            changed |= selection > 0 || ng > 0;
        }
        if !changed {
            return Ok(false);
        }
        self.cuts.removed_columns = self.forbidden_columns()?;
        Ok(true)
    }

    pub(super) fn forbidden_columns(&self) -> Result<Vec<usize>> {
        let mut removed = vec![];
        let mut relaxations: HashMap<_, _> = self
            .state
            .oracles
            .iter()
            .map(|oracle| (oracle.network.id, oracle.solver.route_relaxation()))
            .collect();
        for &(column, tag) in &self.tagged {
            let network_route = &self.state.routes[tag];
            let route = &network_route.route;
            let relaxation = relaxations
                .get_mut(&network_route.network)
                .ok_or_else(|| invalid("unknown separated route network"))?;
            if !relaxation.accepts(&route.nodes, &route.arcs)? {
                removed.push(column);
            }
        }
        Ok(removed)
    }
}
