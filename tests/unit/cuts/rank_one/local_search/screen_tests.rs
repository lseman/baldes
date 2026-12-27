use super::*;
use crate::cuts::rank_one::separation::{GraphData, Incidence, Parameters};
use crate::rng::Xoroshiro128Plus;

// Oracle from 1ddf59ec: scores every admissible swap without screening.
impl<const COVERING: bool> LocalSearch<COVERING> {
    #[allow(clippy::too_many_arguments)]
    fn exhaustive_local_search(
        &self,
        parent: &Separation,
        columns: &[ColumnInfo],
        rows: &mut Vec<i32>,
        multipliers: &mut Vec<i32>,
        denominator: i32,
        rhs: f64,
        max_state: i32,
        workspace: &mut SearchWorkspace,
    ) -> f64 {
        let max_rhs = Self::divide(max_state, denominator);
        let n = self.column_indices.len();
        let nbytes = n / 8 + (n & 7 != 0) as usize;
        let nwords = nbytes / 8 + (nbytes & 7 != 0) as usize;
        let row_count = self.num_rows.max(0) as usize;
        let max_multiplier = *multipliers.iter().max().unwrap();
        let max_change = self.max_count * max_multiplier;
        workspace.prepare::<COVERING>(max_state, max_change, denominator, row_count, nwords);
        let SearchWorkspace {
            increases,
            decreases,
            row_multipliers,
            states,
            increased,
            decreased,
            in_cut,
            active_rows,
            ..
        } = workspace;
        for (i, &r) in rows.iter().enumerate() {
            row_multipliers[r as usize] = multipliers[i];
        }
        compute_state_bitmap::<COVERING>(
            states,
            max_state,
            row_multipliers,
            columns,
            &self.column_indices,
            active_rows,
        );
        let byte_sum = |byte: usize, word: u64, j: usize| {
            self.byte_value_sums[byte][((word >> (8 * j)) & 0xff) as usize]
        };
        let mut lhs = 0.0f64;
        for s in 1..=max_state {
            let coefficient = Self::divide(s, denominator) as f64;
            let mut byte = 0;
            for &word in states[s as usize][..nwords].iter() {
                if byte >= nbytes {
                    continue;
                }
                let mut j = 0;
                while j < 8 && byte < nbytes {
                    lhs += byte_sum(byte, word, j) * coefficient;
                    j += 1;
                    byte += 1;
                }
            }
        }
        let use_neighbours = !COVERING && parent.packing_distances_defined;
        loop {
            in_cut.clear();
            in_cut.extend((0..self.num_rows as usize).filter(|&r| row_multipliers[r] > 0));
            if in_cut.is_empty() {
                break;
            }
            let mut best = 0.0f64;
            let (mut best_in, mut best_out) = (-1i32, -1i32);
            for &row_out in in_cut.iter() {
                let m_out = row_multipliers[row_out];
                let mut mask: Bits = [0; 16];
                if use_neighbours {
                    mask = [u64::MAX; 16];
                    for &r in in_cut.iter() {
                        if r != row_out {
                            for (m, n) in mask.iter_mut().zip(&parent.neighbours_208[r]) {
                                *m &= n;
                            }
                        }
                    }
                }
                for (row_in, &m_in) in row_multipliers[..self.num_rows as usize].iter().enumerate()
                {
                    if m_in == m_out || (m_in > 0 && row_out > row_in) {
                        continue;
                    }
                    if use_neighbours && !bit(&mask, row_in) {
                        continue;
                    }
                    for l in 0..=max_rhs.max(0) as usize {
                        increased[l].iter_mut().for_each(|w| *w = 0);
                        decreased[l].iter_mut().for_each(|w| *w = 0);
                    }
                    let delta = m_out - m_in;
                    let accumulate =
                        |from: usize,
                         to: usize,
                         step: i32,
                         changes: &Vec<Vec<(i32, i32)>>,
                         target: &mut Vec<Vec<u64>>| {
                            let cnt = self.row_max_count[from];
                            // An all-zero difference ORs nothing in.
                            if cnt <= 0 || !self.difference_nonzero[from * row_count + to] {
                                return;
                            }
                            for c in 1..=cnt {
                                let bits = self.difference(from, to, c as usize);
                                super::super::bitset::accumulate(
                                    bits,
                                    &changes[(c * step) as usize],
                                    states,
                                    target,
                                );
                            }
                        };
                    if delta > 0 {
                        accumulate(row_out, row_in, delta, decreases, decreased);
                        accumulate(row_in, row_out, delta, increases, increased);
                    } else {
                        accumulate(row_out, row_in, -delta, increases, increased);
                        accumulate(row_in, row_out, -delta, decreases, decreased);
                    }
                    let gain = super::super::gain::score(
                        &self.byte_value_sums,
                        increased,
                        decreased,
                        nbytes,
                        max_rhs,
                    );
                    let better = if COVERING {
                        best - 1e-6 > gain
                    } else {
                        gain > 1e-6 + best
                    };
                    if better {
                        best = gain;
                        best_in = row_in as i32;
                        best_out = row_out as i32;
                    }
                }
            }
            let stop = if COVERING { best > -1e-6 } else { 1e-6 > best };
            if stop {
                break;
            }
            row_multipliers.swap(best_out as usize, best_in as usize);
            compute_state_bitmap::<COVERING>(
                states,
                max_state,
                row_multipliers,
                columns,
                &self.column_indices,
                active_rows,
            );
            lhs += best;
        }
        rows.clear();
        multipliers.clear();
        for (r, &multiplier) in row_multipliers[..self.num_rows as usize].iter().enumerate() {
            if multiplier > 0 {
                rows.push(r as i32);
                multipliers.push(multiplier);
            }
        }
        if COVERING {
            rhs - lhs
        } else {
            lhs - rhs
        }
    }
}

/// Repeated visits, uneven values and optional neighbourhoods exercise ties,
/// several coefficient levels and swaps between rows already in the cut.
fn fixture(
    rows: usize,
    count: usize,
    neighbours: bool,
    seed: u64,
) -> (Separation, Vec<ColumnInfo>) {
    let mut parent = Separation::new(Parameters {
        max_num_rows: 8,
        ..Default::default()
    });
    let graph = GraphData {
        elem_set_count: rows as i32,
        packing_set_count: rows as i32,
        covering_set_count: rows as i32,
        packing_neighbourhood: if neighbours {
            (0..rows)
                .map(|i| (0..rows.min(9)).map(|d| ((i + d) % rows) as i32).collect())
                .collect()
        } else {
            vec![]
        },
        ..Default::default()
    };
    assert!(parent.prepare(&[&graph], vec![(0, Incidence::default())]));
    let mut rng = Xoroshiro128Plus::new(seed as i32);
    let columns = (0..count)
        .map(|k| {
            let mut counts = vec![0; rows];
            let mut sequence = vec![];
            for _ in 0..3 + rng.uniform_below(6) {
                let row = rng.uniform_below(rows as u64) as usize;
                if counts[row] < 1 + (k % 3) as i32 {
                    counts[row] += 1;
                    sequence.push(row as i32);
                }
            }
            ColumnInfo {
                // Equal fractions produce exact ties between swaps.
                value: [0.5, 0.25, 1. / 3., 0.1][(seed as usize + k) % 4],
                elementary: true,
                packing_set_count: counts.clone(),
                covering_set_count: counts,
                packing_set_sequence: sequence,
                ..Default::default()
            }
        })
        .collect();
    (parent, columns)
}

fn check<const COVERING: bool>() -> usize {
    let mut improved = 0;
    for (case, (rows, count, neighbours)) in [
        (12, 20, false),
        (30, 70, true),
        (30, 130, false),
        (17, 65, true),
    ]
    .into_iter()
    .enumerate()
    {
        let (parent, columns) = fixture(rows, count, neighbours, case as u64 + 3);
        let elementary: Vec<_> = (0..count as i32).collect();
        let search = LocalSearch::<COVERING>::new(&parent, &columns, &elementary);
        let mut rng = Xoroshiro128Plus::new(91);
        for (numerators, denominator) in [
            (&[1, 1, 1][..], 2),
            (&[2, 1, 1, 1], 3),
            (&[1, 1, 1, 1, 1], 3),
            (&[3, 2, 2, 1, 1], 5),
            (&[3, 3, 2, 2, 1, 1], 4),
        ] {
            for _ in 0..25 {
                let mut start: Vec<i32> = vec![];
                while start.len() < numerators.len() {
                    let row = rng.uniform_below(rows as u64) as i32;
                    if !start.contains(&row) {
                        start.push(row);
                    }
                }
                let max_state = search.compute_max_state(&columns, start.len(), numerators);
                let (mut rows_a, mut multipliers_a) = (start.clone(), numerators.to_vec());
                let (mut rows_b, mut multipliers_b) = (rows_a.clone(), multipliers_a.clone());
                let expected = search.exhaustive_local_search(
                    &parent,
                    &columns,
                    &mut rows_a,
                    &mut multipliers_a,
                    denominator,
                    1.,
                    max_state,
                    &mut SearchWorkspace::default(),
                );
                let actual = search.run_local_search(
                    &parent,
                    &columns,
                    &mut rows_b,
                    &mut multipliers_b,
                    denominator,
                    1.,
                    max_state,
                    &mut SearchWorkspace::default(),
                );
                assert_eq!(actual.to_bits(), expected.to_bits());
                assert_eq!((&rows_b, &multipliers_b), (&rows_a, &multipliers_a));
                start.sort();
                improved += usize::from(rows_a != start);
            }
        }
    }
    improved
}

#[test]
fn screened_search_matches_exhaustive_scoring_bit_for_bit() {
    assert!(check::<false>() > 100, "packing searches must accept swaps");
    assert!(check::<true>() > 100, "covering searches must accept swaps");
}
