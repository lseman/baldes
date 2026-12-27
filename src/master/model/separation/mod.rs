//! Automatic cut separation between column-generation rounds.
//!
//! Separation applies to networks whose shared unit rows partition their interior
//! vertices consistently (see [`Problem::set_partitioning`]).
//! Separated cuts become dynamic shared rows: rank-one and strong k-path cuts
//! are full registry cuts priced by the labeling engine, knapsack cuts are
//! resource rows and capacity cuts are arc-linear rows of the network.
//! Separators run by decreasing priority (capacity 3 at the root and 1 below
//! it, rank-one family 1, dynamic NG at its configured priority); a lower
//! level runs only while nothing at a higher level was added in that round.
use super::*;
use crate::cuts::capacity::{CapacityKind, CapacitySeparator};
use crate::cuts::knapsack::{KnapsackColumn, KnapsackKind, ResourceKnapsackSeparator};
use crate::cuts::kpath::{GeneralKPathSeparator, KPathSeparator};
use crate::cuts::FractionalColumn;
use crate::cuts::MemoryKind;
use crate::master::LpMaster;
use std::collections::BTreeSet;

mod capacity;
mod cleanup;
mod options;
mod preparation;
mod recourse;
mod registry;
mod relaxation;

pub(super) use cleanup::{dynamic_rows, protected_rows, remap_rows, supports_row_cleanup};
pub(crate) use options::KPathSeparation;
pub use options::{
    CapacityCutConfig, CutOptions, GeneralKPathCutConfig, KPathCutConfig, KnapsackCutConfig,
    RankOneIncidenceConfig,
};
#[cfg(test)]
use preparation::partition_rows;
pub(super) use preparation::prepare;
pub(super) use recourse::{recourse_theta, repair_theta_duals};
pub(super) use relaxation::tighten_selections;

/// An installed row's selected memory, shared cheaply by node checkpoints.
/// Compare borrowed registry memory before taking a new owned snapshot.
#[derive(Clone, Debug)]
enum CutMemory {
    Vertex(Arc<Vec<bool>>),
    Arc(Arc<std::collections::BTreeSet<i32>>),
}
impl CutMemory {
    fn capture(cut: &crate::cuts::RankOneCut, graph: i32) -> Self {
        match cut.memory_kind {
            MemoryKind::Vertex => Self::Vertex(Arc::new(cut.memory_for_graph(graph))),
            MemoryKind::Arc => Self::Arc(Arc::new(cut.arc_memory_for_graph(graph))),
        }
    }
    fn matches(&self, cut: &crate::cuts::RankOneCut, graph: i32) -> bool {
        match (self, cut.memory_kind) {
            (Self::Vertex(before), MemoryKind::Vertex) => match cut.memory_for_graph_ref(graph) {
                Some(memory) => before.as_slice() == memory,
                None => before.len() == cut.weights.len() && before.iter().all(|&v| !v),
            },
            (Self::Arc(before), MemoryKind::Arc) => match cut.arc_memory_for_graph_ref(graph) {
                Some(memory) => before.as_ref() == memory,
                None => before.is_empty(),
            },
            _ => false,
        }
    }
}

const CAPACITY_PRIORITY: f64 = 3.;
const RANK_ONE_PRIORITY: f64 = 1.;
/// Master-variable ID of `Theta_v` is this base plus the vertex index.
pub const THETA_VARIABLE_BASE: i32 = 1 << 30;

/// Exact route cost in excess of its arc costs (Tomazella, Munari and
/// Morabito 2026, eq. 31). Each interior vertex `j` gets a master variable
/// `Theta_j >= 0` of unit cost; an integral route `r` whose lowest vertex is
/// `j` and whose excess is positive receives the Theta optimality cut
/// `Theta_j / excess(r) - sum_{a in A(r)} x_a >= 1 - |A(r)|`,
/// binding only when every arc of `r` is used. Integral routes are separated
/// before any other cut, so an integral master solution pays its exact cost.
pub trait RouteRecourse: Send + Sync {
    /// Nonnegative excess of the route visiting `customers` (graph vertex
    /// indices, in visiting order, source and sink excluded).
    fn excess(&self, customers: &[usize]) -> Result<f64>;
}

/// A shared route-recourse oracle.
#[derive(Clone)]
pub struct Recourse(pub Arc<dyn RouteRecourse>);
impl std::fmt::Debug for Recourse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Recourse(..)")
    }
}

/// The Theta master variables of a one-network model, one per interior vertex.
pub(super) fn theta_variables<const D: usize>(problem: &Problem<D>) -> Result<Vec<MasterVariable>> {
    let [network] = problem.networks.as_slice() else {
        return Err(invalid(
            "route recourse requires exactly one pricing network",
        ));
    };
    let g = &network.graph;
    (0..g.vertices.len())
        .filter(|&v| v != g.source && v != g.sink)
        .map(|v| {
            Ok(MasterVariable {
                id: THETA_VARIABLE_BASE
                    .checked_add(i32::try_from(v).map_err(|_| invalid("Theta vertex"))?)
                    .ok_or_else(|| invalid("Theta vertex"))?,
                cost: 1.,
                bounds: crate::master::preprocessing::Bounds {
                    lower: 0.,
                    upper: f64::INFINITY,
                },
                integer: false,
                entries: vec![],
            })
        })
        .collect()
}

/// Cut families separated automatically during column generation.
#[derive(Clone, Debug, Default)]
pub struct SeparationOptions {
    /// Rank-one cuts (`enabled`) and the tailing-off controls of every family.
    pub rank_one: CutOptions,
    /// Optional explicit incidence for rank-one separation on unit shared rows.
    pub rank_one_incidence: Option<RankOneIncidenceConfig>,
    pub capacity: Option<CapacityCutConfig>,
    pub kpath: Option<KPathCutConfig>,
    pub general_kpath: Option<GeneralKPathCutConfig>,
    pub knapsack: Option<KnapsackCutConfig>,
    /// Separator priority of dynamic NG strengthening; 0 disables it.
    pub relaxation_improvement_priority: f64,
    /// Caller-supplied objective upper bound for the separation gap test.
    /// It must bound every integer solution of interest.
    pub upper_bound: Option<f64>,
    /// Route recourse imposed by Theta optimality cuts (fresh solves add the
    /// Theta master variables). Enumeration is disabled with recourse, since
    /// enumerated routes would be selected by their arc costs alone.
    pub route_recourse: Option<Recourse>,
}
impl SeparationOptions {
    pub fn is_active(&self) -> bool {
        self.rank_one.enabled
            || self.rank_one_incidence.is_some()
            || self.capacity.is_some()
            || self.kpath.is_some()
            || self.general_kpath.is_some()
            || self.knapsack.is_some()
            || self.relaxation_improvement_priority > 0.
            || self.route_recourse.is_some()
    }
    /// The master controls that separated cuts require: cut artificials cost
    /// `artificial_cost / 1.2` and the separator owns tailing off. The solver
    /// enables row cleanup only when the model supports row remapping.
    pub(super) fn configure(&self, cg: &mut cg::Options) {
        if !self.is_active() {
            return;
        }
        cg.remove_basic_cuts = false;
        cg.cut_artificial_cost = if cg.artificial_cost > 0. {
            cg.artificial_cost / 1.2
        } else {
            0.
        };
        cg.tailing_off_counter = 1_000_000;
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Separator {
    Capacity,
    KPath,
    Knapsack,
    RankOne,
    Relaxation,
}

#[derive(Clone)]
struct IncidenceRankOneState {
    config: std::sync::Arc<RankOneIncidenceConfig>,
    separator: crate::cuts::IncidenceCutSeparator,
    active: Vec<(usize, crate::cuts::separation::SeparatedCut)>,
    graph_ids: Vec<i32>,
    memory_type: i32,
    automatic_memory: bool,
    max_rank: i32,
}

/// Separation state retained by a node and inherited by its descendants.
#[derive(Clone)]
pub(super) struct CutState {
    pub(super) options: CutOptions,
    incidence_rank_one: Option<IncidenceRankOneState>,
    /// Memory mode chosen at the root when automatic rank-one memory search ran.
    pub(super) resolved_memory_type: Option<crate::cuts::MemoryType>,
    /// Whether this node's cut generation stopped at the lowest priority due to tailing off.
    pub(super) stopped_by_tailing_off: bool,
    /// Per network (oracle order): its vertex of each packing row. Several
    /// networks share rank-one cuts over the same packing rows.
    network_customers: Vec<Vec<usize>>,
    /// Per network: each of its vertices in the first network's vertex space
    /// (through the shared packing rows; source and sink map to the depot).
    lead_maps: Vec<Vec<Option<usize>>>,
    /// Registry cut index and shared row of separated rank-one/k-path cuts.
    rows: Vec<(usize, usize)>,
    /// Cut memory when the coefficients of `rows` were last written.
    memories: Vec<Vec<CutMemory>>,
    pub lp_before_cuts: f64,
    separation_lp: f64,
    rounds: usize,
    tailing: usize,
    capacity_separator: Option<CapacitySeparator>,
    capacity_priority: f64,
    capacity_rows: Vec<(CapacityKind, usize)>,
    kpath_separator: Option<KPathSeparation>,
    kpath_indices: HashSet<usize>,
    knapsack_separator: Option<ResourceKnapsackSeparator>,
    level: f64,
    relaxation_priority: f64,
    pub(super) upper_bound: f64,
    recourse: Option<Recourse>,
    /// Theta master-variable index by vertex.
    theta: Vec<Option<usize>>,
    /// Sorted, deduplicated arc IDs of each separated Theta cut route.
    theta_cuts: Vec<Vec<i32>>,
    /// Master columns to delete after a relaxation strengthening.
    pub removed_columns: Vec<usize>,
}

impl CutState {
    pub(crate) fn incidence_config(&self) -> Option<&RankOneIncidenceConfig> {
        self.incidence_rank_one
            .as_ref()
            .map(|incidence| incidence.config.as_ref())
    }
    pub(crate) fn incidence_history(&self) -> Option<crate::cuts::IncidenceCutSeparator> {
        self.incidence_rank_one
            .as_ref()
            .map(|incidence| incidence.separator.clone())
    }

    pub(crate) fn set_incidence_history(&mut self, history: &crate::cuts::IncidenceCutSeparator) {
        if let Some(incidence) = &mut self.incidence_rank_one {
            incidence.separator = history.clone();
        }
    }

    /// Continue separator search across automatic-memory checkpoint restores.
    pub(super) fn inherit_incidence_search(&mut self, other: &Self) {
        if let (Some(target), Some(source)) =
            (&mut self.incidence_rank_one, &other.incidence_rank_one)
        {
            target.separator = source.separator.clone();
        }
    }

    pub(super) fn automatic_incidence_memory(&self) -> bool {
        self.incidence_rank_one
            .as_ref()
            .is_some_and(|incidence| incidence.automatic_memory)
    }

    pub(super) fn resolve_rank_one_memory(&mut self, memory: crate::cuts::MemoryType) {
        self.resolved_memory_type = Some(memory);
        if let Some(incidence) = &mut self.incidence_rank_one {
            if incidence.automatic_memory {
                incidence.memory_type = match memory {
                    crate::cuts::MemoryType::Arc => 1,
                    crate::cuts::MemoryType::AllVertices => 2,
                    crate::cuts::MemoryType::Automatic | crate::cuts::MemoryType::Vertex => 0,
                };
            }
        }
    }

    pub(super) fn rank_one_cuts_present(&self) -> bool {
        self.rows
            .iter()
            .any(|(index, _)| !self.kpath_indices.contains(index))
    }
    fn separators(&self) -> Vec<(f64, Separator)> {
        let mut list = vec![];
        if self.capacity_separator.is_some() {
            list.push((self.capacity_priority, Separator::Capacity));
        }
        if self.kpath_separator.is_some() {
            list.push((RANK_ONE_PRIORITY, Separator::KPath));
        }
        if self.knapsack_separator.is_some() {
            list.push((RANK_ONE_PRIORITY, Separator::Knapsack));
        }
        if self.options.enabled {
            list.push((RANK_ONE_PRIORITY, Separator::RankOne));
        }
        if self.relaxation_priority > 0. {
            list.push((self.relaxation_priority, Separator::Relaxation));
        }
        // On a tie the relaxation improvement sorts after the cut families.
        list.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then((a.1 == Separator::Relaxation).cmp(&(b.1 == Separator::Relaxation)))
        });
        list
    }
    fn rank_one_active(&self) -> bool {
        (self.options.enabled || self.kpath_separator.is_some()) && self.level <= RANK_ONE_PRIORITY
    }
    fn next_level(&self) -> Option<f64> {
        self.separators()
            .into_iter()
            .map(|(p, _)| p)
            .find(|&p| p < self.level)
    }
    pub fn cut_count(&self) -> usize {
        self.rows.len() + self.capacity_rows.len() + self.theta_cuts.len()
    }
}

/// A validated integer point can guide ordinary cut separation at the root.
/// Recourse requires a separate exact objective check before using a witness.
pub(super) fn tracks_integer_witness<const D: usize>(state: &State<D>) -> bool {
    state
        .cuts
        .as_ref()
        .is_some_and(|cuts| cuts.recourse.is_none())
}

/// Each cut round first checks the incumbent gap (absolute 1e-6, relative 1e-9).
pub(super) fn separation_gap_closed(value: f64, incumbent: f64) -> bool {
    if !incumbent.is_finite() {
        return false;
    }
    let gap = incumbent - value;
    gap <= value.abs().max(incumbent.abs()) * 1e-10 + 1e-6 || gap / incumbent.abs() <= 1e-9
}

/// Root automatic rank-one memory decision rule (`BALDESrankOneCutsMemoryType = 0`).
/// Compares the vertex-memory pass (`node_bound`, `node_elapsed_secs`) against the
/// arc-memory pass (`arc_bound`, `arc_elapsed_secs`) relative to `incumbent` (or
/// `1e12` when nonfinite), returning `(prefer_arc, score)`.
pub(super) fn prefer_arc_memory(
    node_bound: f64,
    arc_bound: f64,
    incumbent: f64,
    node_elapsed_secs: f64,
    arc_elapsed_secs: f64,
) -> (bool, f64) {
    let upper = if incumbent.is_finite() {
        incumbent
    } else {
        1e12
    };
    let time_ratio = arc_elapsed_secs / node_elapsed_secs;
    let exponent = 10.0 * ((upper - arc_bound) / (upper - node_bound));
    let raw_score = (1024.0 / 2.0_f64.powf(exponent)) / time_ratio;
    let score = if raw_score.is_nan() { 0.0 } else { raw_score };
    let tol = node_bound.abs().max(arc_bound.abs()) * 1e-10 + 1e-6;
    let strictly_better = arc_bound - node_bound > tol;
    (strictly_better && score > 1.0, score)
}

fn interior(route: &Route) -> Vec<usize> {
    route.nodes[1..route.nodes.len() - 1]
        .iter()
        .map(|&v| v as usize)
        .collect()
}

fn physical<const D: usize>(oracle: &Oracle<D>, route: &Route) -> Result<Vec<(usize, usize, i32)>> {
    route
        .arcs
        .iter()
        .map(|id| {
            let arc = &oracle.network.graph.arcs[*oracle
                .index
                .get(id)
                .ok_or_else(|| invalid("unknown separated route arc"))?];
            Ok((arc.tail, arc.head, arc.id))
        })
        .collect()
}

/// Rows separated in one round, installed together after every separator ran.
struct NewRows {
    base_shared: usize,
    pending: crate::master::formulation::PendingRows,
    rows: Vec<Row>,
}
impl NewRows {
    /// Queue a row with original right-hand side `rhs` and master right-hand
    /// side `rhs - fixed`; returns its shared-row index.
    fn push(&mut self, sense: RowSense, rhs: f64, fixed: f64, entries: Vec<(usize, f64)>) -> usize {
        self.pending.push(sense, rhs - fixed, entries);
        self.rows.push(Row { sense, rhs });
        self.base_shared + self.rows.len() - 1
    }
}

struct Round<'a, const D: usize> {
    state: &'a mut State<D>,
    cuts: &'a mut CutState,
    /// (master column, route tag) of loaded generated columns.
    tagged: Vec<(usize, usize)>,
    values: Vec<f64>,
}

impl<'a, const D: usize> Round<'a, D> {
    fn new(
        state: &'a mut State<D>,
        cuts: &'a mut CutState,
        master: &ClpMaster,
        tags: &[i32],
    ) -> Self {
        let values = master.values().to_vec();
        let tagged = tags
            .iter()
            .enumerate()
            .filter(|(_, &t)| t >= 0)
            .map(|(i, &t)| (i, t as usize))
            .collect();
        Self {
            state,
            cuts,
            tagged,
            values,
        }
    }

    fn route(&self, tag: usize) -> &Route {
        &self.state.routes[tag].route
    }
    /// Sum of quantity times coefficient over the fixed routes.
    fn fixed_sum(&self, mut coefficient: impl FnMut(&Route) -> Result<f64>) -> Result<f64> {
        let mut sum = 0.;
        for fixed in &self.state.fixed_routes {
            sum += coefficient(&fixed.route.route)? * fixed.quantity;
        }
        if !sum.is_finite() {
            return Err(invalid("fixed-route contribution overflow"));
        }
        Ok(sum)
    }
    /// Graph ID of a network for separation; one network keeps `-1` (its own).
    fn graph_id(&self, network: i32) -> i32 {
        if self.state.oracles.len() == 1 {
            -1
        } else {
            network
        }
    }

    fn oracle_index(&self, network: i32) -> Result<usize> {
        self.state
            .oracles
            .iter()
            .position(|o| o.network.id == network)
            .ok_or_else(|| invalid("unknown separated route network"))
    }

    /// Vertices of `network` in the first network's vertex space.
    fn to_lead(&self, network: i32, vertices: &[usize]) -> Result<Vec<usize>> {
        let map = &self.cuts.lead_maps[self.oracle_index(network)?];
        vertices
            .iter()
            .map(|&v| {
                map.get(v)
                    .copied()
                    .flatten()
                    .ok_or_else(|| invalid("vertex outside the shared packing rows"))
            })
            .collect()
    }

    /// First-network vertices in network `k`'s own vertex space.
    fn map_lead_vertices(&self, k: usize, vertices: &[usize]) -> Result<Vec<usize>> {
        vertices
            .iter()
            .map(|&v| {
                let row = self.cuts.network_customers[0]
                    .iter()
                    .position(|&c| c == v)
                    .ok_or_else(|| invalid("cut vertex outside the shared packing rows"))?;
                Ok(self.cuts.network_customers[k][row])
            })
            .collect()
    }

    /// Interior vertices of a route in the first network's vertex space.
    fn lead_interior(&self, route: &NetworkRoute) -> Result<Vec<usize>> {
        self.to_lead(route.network, &interior(&route.route))
    }

    /// Fractional columns in the first network's vertex space, for the
    /// separators defined over one routing layout (capacity, strong k-path).
    fn lead_fractional(&self, fractional: &[FractionalColumn]) -> Result<Vec<FractionalColumn>> {
        fractional
            .iter()
            .map(|c| {
                let mut c = c.clone();
                if c.graph_id >= 0 {
                    c.vertices = self.to_lead(c.graph_id, &c.vertices)?;
                    c.graph_id = -1;
                }
                Ok(c)
            })
            .collect()
    }

    fn oracle_of(&self, network: i32) -> Result<&Oracle<D>> {
        self.state
            .oracles
            .iter()
            .find(|o| o.network.id == network)
            .ok_or_else(|| invalid("unknown separated route network"))
    }

    fn new_rows(&self, master: &ClpMaster) -> Result<NewRows> {
        let physical_rows = master.rhs().len();
        let base_shared = self.state.shared_rows.len();
        if self.state.shared_offset + base_shared != physical_rows {
            return Err(invalid("cut separation requires contiguous shared rows"));
        }
        Ok(NewRows {
            base_shared,
            pending: crate::master::formulation::PendingRows::new(physical_rows),
            rows: vec![],
        })
    }

    fn install(&mut self, master: &mut ClpMaster, rows: NewRows) -> Result<()> {
        rows.pending.install(master)?;
        let count = rows.rows.len();
        self.state.shared_rows.extend(rows.rows);
        self.state
            .curvature_rows
            .extend((0..count).map(|_| cg::CurvatureRow {
                class: cg::CurvatureRowClass::Dynamic,
                active: true,
            }));
        retirement::sync_rhs(self.state, master);
        Ok(())
    }

    fn run(&mut self, master: &mut ClpMaster, tags: &[i32]) -> Result<usize> {
        let value = master.objective();
        let rank_one_in_master = !self.cuts.rows.is_empty();
        // A solution using an improper route of a relaxed selection never
        // ends the node: tighten (or drop stale columns) before any stop test.
        if self.state.oracles[0].network.graph.selection_relaxed() && self.uses_improper_selection()
        {
            if !self.improve_relaxation(rank_one_in_master)? {
                self.cuts.removed_columns = self.forbidden_columns()?;
            }
            return Ok(1);
        }
        // Integral routes must pay their exact recourse before the node may
        // stop: Theta cuts precede every stopping and tailing-off test.
        if self.cuts.recourse.is_some() {
            let mut rows = self.new_rows(master)?;
            let theta = self.separate_theta(&mut rows, tags)?;
            self.install(master, rows)?;
            if theta > 0 {
                return Ok(theta);
            }
        }
        let depth = i32::try_from(self.state.node_depth).unwrap_or(i32::MAX);
        let stop = self.state.oracles[0]
            .solver
            .column_generation_terminated(0, depth)?;
        let incumbent = self
            .state
            .pricing_witness
            .as_ref()
            .map_or(f64::INFINITY, |w| w.0)
            .min(self.cuts.upper_bound);
        if self.cuts.rounds == 0 {
            self.cuts.lp_before_cuts = value;
        } else {
            // The gain is relative to the gap to the incumbent when that gap
            // is at most a tenth of the bound, else to a tenth of the bound.
            let previous = self.cuts.separation_lp;
            let upper = if incumbent.is_finite() {
                incumbent
            } else {
                1e12
            };
            let gap = upper - previous;
            let tenth = (0.1 * previous.abs()).max(1e-9);
            let denominator = if gap - (gap.abs().max(tenth) * 1e-10 + 1e-6) > tenth {
                tenth
            } else {
                gap
            };
            let gain = (value - previous) / denominator;
            let min_rounds = self.cuts.options.min_rounds_before_stop_by_sp;
            if self.cuts.rank_one_active() && stop && self.cuts.rounds >= min_rounds {
                return Ok(0);
            }
            let threshold = self.cuts.options.tailing_off_threshold as f32 as f64;
            if gain < threshold - (threshold.abs().max(gain.abs()) * 1e-10 + 1e-6) {
                let solver = &mut self.state.oracles[0].solver;
                if self.cuts.options.enabled
                    && self.cuts.level <= RANK_ONE_PRIORITY
                    && !solver.cuts.separation_phase(&solver.options)?.1
                {
                    solver.cuts.increase_phase(&solver.options)?;
                } else {
                    self.cuts.tailing += 1;
                }
                // Tailing off at a level moves to the next lower priority,
                // and stops cut generation at the lowest one.
                if self.cuts.tailing >= self.cuts.options.tailing_off_counter
                    && self.cuts.rounds >= min_rounds
                {
                    match self.cuts.next_level() {
                        Some(level) => {
                            self.cuts.level = level;
                            self.cuts.tailing = 0;
                        }
                        None => {
                            self.cuts.stopped_by_tailing_off = true;
                            return Ok(0);
                        }
                    }
                }
            }
        }
        self.cuts.separation_lp = value;
        if separation_gap_closed(value, incumbent) {
            return Ok(0);
        }
        // Separation sees the complete solution, including fixed routes.
        let mut fractional = vec![];
        for &(column, tag) in &self.tagged {
            if self.values[column] > 1e-9 {
                fractional.push(FractionalColumn {
                    vertices: interior(self.route(tag)),
                    arc_ids: Some(self.route(tag).arcs.clone()),
                    value: self.values[column],
                    graph_id: self.graph_id(self.state.routes[tag].network),
                    enumerated: self
                        .oracle_of(self.state.routes[tag].network)?
                        .is_enumerated(self.route(tag)),
                });
            }
        }
        for fixed in &self.state.fixed_routes {
            fractional.push(FractionalColumn {
                vertices: interior(&fixed.route.route),
                arc_ids: Some(fixed.route.route.arcs.clone()),
                value: fixed.quantity,
                graph_id: self.graph_id(fixed.route.network),
                enumerated: true,
            });
        }
        let mut rows = self.new_rows(master)?;
        let mut level = self.cuts.level;
        let mut added = 0;
        let mut success = false;
        for (priority, separator) in self.cuts.separators() {
            if priority < level {
                if success {
                    break;
                }
                level = priority;
            }
            let (count, changed) = match separator {
                Separator::Capacity => (self.separate_capacity(&mut rows, &fractional)?, false),
                Separator::KPath => self.separate_kpath(master, &mut rows, &fractional)?,
                Separator::Knapsack => (self.separate_knapsack(&mut rows)?, false),
                Separator::RankOne => self.separate_rank_one(master, &mut rows, &fractional)?,
                Separator::Relaxation => (0, self.improve_relaxation(rank_one_in_master)?),
            };
            added += count;
            success |= count > 0 || changed;
        }
        self.cuts.level = level;
        self.install(master, rows)?;
        if success {
            self.cuts.rounds += 1;
        }
        Ok(if added > 0 { added } else { success as usize })
    }
}

/// One separation round on the current master solution. Returns the number
/// of rows added, or 1 when only cut memories or the relaxation changed.
pub(super) fn separate<const D: usize>(
    state: &mut State<D>,
    master: &mut ClpMaster,
    tags: &[i32],
) -> Result<usize> {
    let Some(mut cuts) = state.cuts.take() else {
        return Ok(0);
    };
    let result = Round::new(state, &mut cuts, master, tags).run(master, tags);
    state.cuts = Some(cuts);
    result
}

/// Whether an integral route still needs its Theta cut. Such a solution
/// must be separated regardless of cut-round limits and tailing off.
pub(super) fn requires_separation<const D: usize>(
    state: &mut State<D>,
    master: &ClpMaster,
    tags: &[i32],
) -> Result<bool> {
    if master.solved() && relaxation::has_improper_selection(state, master, tags)? {
        return Ok(true);
    }
    if !master.solved() || state.cuts.as_ref().is_none_or(|c| c.recourse.is_none()) {
        return Ok(false);
    }
    let mut cuts = state.cuts.take().unwrap();
    let result = Round::new(state, &mut cuts, master, tags)
        .theta_violations(tags, false)
        .map(|v| !v.is_empty());
    state.cuts = Some(cuts);
    result
}

/// Whether automatic separation is installed (or a relaxed selection must
/// still be tightened before the node may end).
pub(super) fn separates<const D: usize>(state: &State<D>) -> bool {
    state
        .cuts
        .as_ref()
        .is_some_and(|cuts| !cuts.separators().is_empty() || cuts.recourse.is_some())
        || state
            .oracles
            .iter()
            .any(|o| o.network.graph.selection_relaxed())
}

/// Installed cut rows by enabled family, for progress logging.
pub(super) fn cut_counts<const D: usize>(state: &State<D>) -> Vec<(&'static str, usize)> {
    let Some(cuts) = state.cuts.as_ref() else {
        return vec![];
    };
    let mut counts = vec![];
    if cuts.options.enabled {
        let rank_one = cuts
            .rows
            .iter()
            .filter(|(index, _)| !cuts.kpath_indices.contains(index))
            .count();
        counts.push(("Rank1", rank_one));
    }
    if let Some(separator) = &cuts.capacity_separator {
        if separator.parameters.enabled {
            let two_path = cuts
                .capacity_rows
                .iter()
                .filter(|(kind, _)| *kind == CapacityKind::TwoPath)
                .count();
            counts.push(("Capacity", cuts.capacity_rows.len() - two_path));
            if separator.parameters.use_two_path {
                counts.push(("2Path", two_path));
            }
        }
    }
    if cuts.kpath_separator.is_some() {
        counts.push(("KPath", cuts.kpath_indices.len()));
    }
    if let Some(separator) = &cuts.knapsack_separator {
        let knapsack_cuts = &state.oracles[0].solver.cuts.knapsack_cuts;
        let fenchel = knapsack_cuts
            .iter()
            .filter(|cut| cut.cut.kind == KnapsackKind::Fenchel)
            .count();
        if separator.parameters.use_rounding || separator.parameters.max_one_k > 0 {
            counts.push(("Knapsack", knapsack_cuts.len() - fenchel));
        }
        if separator.parameters.fenchel.is_some() {
            counts.push(("Fenchel", fenchel));
        }
    }
    counts
}

#[cfg(test)]
#[path = "../../../../tests/unit/master/model/separation_tests.rs"]
mod tests;

#[cfg(test)]
pub(crate) use tests::mixed_arc_problem_and_config;
