//! Push-relabel minimum cut with gap relabelling, from the C++ reference
//! `native/separation/StrongKPathSeparation.h` (MinCutDigraph).

use std::collections::VecDeque;

#[derive(Clone, Debug, Default)]
pub struct MinCutDigraph {
    pub source: i32,
    pub sink: i32,
    dead_source_neighbours: Vec<i32>,
    zero_row: Vec<f64>,
    pub source_side: Vec<i32>,
    in_source_side: Vec<bool>,
    pub sink_side: Vec<i32>,
    in_sink_side: Vec<bool>,
    active: VecDeque<i32>,
    is_active: Vec<bool>,
    labels: Vec<i32>,
    pub excess: Vec<f64>,
    adjacency: Vec<Vec<i32>>,
    pub capacity: Vec<Vec<f64>>,
    residual: Vec<Vec<f64>>,
}
fn erase_value(v: &mut Vec<i32>, x: i32) {
    if let Some(i) = v.iter().position(|&y| y == x) {
        v.remove(i);
    }
}
impl MinCutDigraph {
    /// Links `i < j` in both adjacency lists when `cap[j][i] + cap[i][j] > 1e-6`.
    pub fn new(capacity: Vec<Vec<f64>>) -> Self {
        Self::new_with_terminals(capacity, -1, -1)
    }
    /// Retain all terminal edges, including zero capacities that fractional
    /// capacity separation later forces.
    pub fn new_with_terminals(capacity: Vec<Vec<f64>>, source: i32, sink: i32) -> Self {
        let n = capacity.len();
        let mut adjacency = vec![vec![]; n];
        for i in 0..n {
            for j in i + 1..capacity[i].len() {
                if capacity[j][i] + capacity[i][j] <= 1e-6
                    && i as i32 != source
                    && j as i32 != source
                    && i as i32 != sink
                    && j as i32 != sink
                {
                    continue;
                }
                adjacency[i].push(j as i32);
                adjacency[j].push(i as i32);
            }
        }
        Self {
            adjacency,
            zero_row: vec![0.; n],
            capacity,
            ..Default::default()
        }
    }
    /// Changes only a capacity; adjacency is not rebuilt.
    pub fn set_arc_value(&mut self, tail: i32, head: i32, value: f64) {
        self.capacity[tail as usize][head as usize] = value;
    }
    fn initialize(&mut self) {
        self.residual.clone_from(&self.capacity);
        let n = self.capacity.len();
        self.excess.resize(n, 0.);
        self.excess.fill(0.);
        self.source_side.clear();
        self.in_source_side.resize(n, false);
        self.in_source_side.fill(false);
        self.source_side.push(self.source);
        self.in_source_side[self.source as usize] = true;
        self.sink_side.clear();
        self.in_sink_side.resize(n, true);
        self.in_sink_side.fill(true);
        self.sink_side
            .extend((0..n as i32).filter(|&i| i != self.source));
        self.in_sink_side[self.source as usize] = false;
        self.is_active.resize(n, false);
        self.is_active.fill(false);
        self.active.clear();
        let s = self.source as usize;
        for idx in 0..self.adjacency[s].len() {
            let j = self.adjacency[s][idx];
            let uj = j as usize;
            let d = self.residual[s][uj];
            self.excess[s] -= d;
            self.excess[uj] += d;
            if j == self.sink || d <= 1e-6 {
                if self.capacity[uj] == self.zero_row {
                    self.dead_source_neighbours.push(j);
                }
            } else {
                self.active.push_back(j);
                self.is_active[uj] = true;
            }
            self.residual[s][uj] -= d;
            self.residual[uj][s] += d;
        }
        self.labels.resize(n, 1);
        self.labels.fill(1);
        self.labels[self.sink as usize] = 0;
    }
    fn sink_candidates(&self, u: usize) -> impl Iterator<Item = i32> + '_ {
        let use_adjacency = self.adjacency[u].len() < self.sink_side.len();
        let candidates = if use_adjacency {
            &self.adjacency[u]
        } else {
            &self.sink_side
        };
        candidates.iter().copied().filter(move |&w| {
            let v = w as usize;
            !use_adjacency || self.in_sink_side[v]
        })
    }

    fn relabel(&mut self, u: i32) {
        let uu = u as usize;
        if self
            .sink_side
            .iter()
            .any(|&v| v != u && self.labels[v as usize] == self.labels[uu])
        {
            let min_label = self
                .sink_candidates(uu)
                .filter(|&w| self.residual[uu][w as usize] > 1e-6)
                .map(|w| self.labels[w as usize])
                .min();
            if let Some(label) = min_label {
                self.labels[uu] = label + 1;
                return;
            }
            self.source_side.push(u);
            self.in_source_side[uu] = true;
            erase_value(&mut self.sink_side, u);
            self.in_sink_side[uu] = false;
            if self.is_active[uu] {
                self.active.pop_front();
                self.is_active[uu] = false;
            }
            return;
        }
        self.sink_side.retain(|&v| {
            let uv = v as usize;
            if self.labels[uv] < self.labels[uu] {
                return true;
            }
            self.source_side.push(v);
            self.in_source_side[uv] = true;
            self.in_sink_side[uv] = false;
            self.is_active[uv] = false;
            false
        });
        self.active.retain(|&v| self.is_active[v as usize]);
    }
    /// Discharges the first active node or relabels it; `sink_side` then holds
    /// the sink side of the cut.
    pub fn find_min_cut(&mut self, source: i32, sink: i32) {
        self.source = source;
        self.sink = sink;
        self.initialize();
        while let Some(&u) = self.active.front() {
            let a = u as usize;
            let head = self.sink_candidates(a).find(|&w| {
                self.labels[a] == self.labels[w as usize] + 1 && self.residual[a][w as usize] > 1e-6
            });
            let Some(h) = head else {
                self.relabel(u);
                continue;
            };
            let b = h as usize;
            let res = self.residual[a][b];
            let delta = if self.excess[a] <= res {
                self.excess[a]
            } else {
                res
            };
            self.excess[a] -= delta;
            self.excess[b] += delta;
            self.residual[a][b] -= delta;
            self.residual[b][a] += delta;
            if self.excess[a] == 0.0 {
                self.active.pop_front();
                self.is_active[a] = false;
            }
            if h != self.sink && self.excess[b] > 1e-6 && !self.is_active[b] {
                // Relabel only raises the first node. Insert after equal
                // labels to retain the stable discharge order.
                let pos = self
                    .active
                    .partition_point(|&v| self.labels[v as usize] >= self.labels[b]);
                self.active.insert(pos, h);
                self.is_active[b] = true;
            }
        }
        for v in std::mem::take(&mut self.dead_source_neighbours) {
            let uv = v as usize;
            if self.in_source_side[uv] {
                self.in_source_side[uv] = false;
                erase_value(&mut self.source_side, v);
            } else if v != self.sink {
                self.in_sink_side[uv] = false;
                erase_value(&mut self.sink_side, v);
            }
        }
    }
}
