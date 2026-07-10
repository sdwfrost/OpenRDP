//! Siscan (Gibbs, Armstrong & Gibbs 2000) pattern-counting and permutation
//! z-score kernels.

use pyo3::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::common::PAR_THRESHOLD;

fn add_pattern_count(counts: &mut [usize; 15], a: u8, b: u8, c: u8, d: u8) {
    let ab = a == b;
    let ac = a == c;
    let ad = a == d;
    let bc = b == c;
    let bd = b == d;
    let cd = c == d;
    if !ab && !ac && !ad && !bc && !bd && !cd {
        counts[0] += 1;
    }
    if ab && !ac && !ad && !cd {
        counts[1] += 1;
    }
    if ac && !ab && !ad && !bd {
        counts[2] += 1;
    }
    if ad && !ab && !ac && !bc {
        counts[3] += 1;
    }
    if bc && !ab && !bd && !ad {
        counts[4] += 1;
    }
    if bd && !ab && !bc && !ac {
        counts[5] += 1;
    }
    if cd && !bc && !ac && !ab {
        counts[6] += 1;
    }
    if ab && cd && !bc {
        counts[7] += 1;
    }
    if ac && bd && !bc {
        counts[8] += 1;
    }
    if ad && bc && !ab {
        counts[9] += 1;
    }
    if ab && bc && !ad {
        counts[10] += 1;
    }
    if ab && bd && !ac {
        counts[11] += 1;
    }
    if ac && cd && !ab {
        counts[12] += 1;
    }
    if bc && cd && !ab {
        counts[13] += 1;
    }
    if ab && bc && ad {
        counts[14] += 1;
    }
}

#[pyfunction]
pub fn siscan_count_patterns(a: &[u8], b: &[u8], c: &[u8], d: &[u8]) -> PyResult<Vec<usize>> {
    let len = a.len().min(b.len()).min(c.len()).min(d.len());
    let counts = if len >= PAR_THRESHOLD {
        (0..len)
            .into_par_iter()
            .fold(
                || [0usize; 15],
                |mut counts, i| {
                    add_pattern_count(&mut counts, a[i], b[i], c[i], d[i]);
                    counts
                },
            )
            .reduce(
                || [0usize; 15],
                |mut lhs, rhs| {
                    for i in 0..15 {
                        lhs[i] += rhs[i];
                    }
                    lhs
                },
            )
    } else {
        let mut counts = [0usize; 15];
        for i in 0..len {
            add_pattern_count(&mut counts, a[i], b[i], c[i], d[i]);
        }
        counts
    };
    Ok(counts.to_vec())
}

fn siscan_sum_pattern_counts(pat_counts: &[usize; 15]) -> [usize; 9] {
    [
        pat_counts[1] + pat_counts[6] + pat_counts[7],
        pat_counts[2] + pat_counts[5] + pat_counts[8],
        pat_counts[3] + pat_counts[4] + pat_counts[9],
        pat_counts[1] + pat_counts[7] + pat_counts[10] + pat_counts[11],
        pat_counts[2] + pat_counts[8] + pat_counts[10] + pat_counts[12],
        pat_counts[3] + pat_counts[9] + pat_counts[11] + pat_counts[12],
        pat_counts[4] + pat_counts[9] + pat_counts[10] + pat_counts[13],
        pat_counts[5] + pat_counts[8] + pat_counts[11] + pat_counts[13],
        pat_counts[6] + pat_counts[7] + pat_counts[12] + pat_counts[13],
    ]
}

#[pyfunction]
pub fn siscan_shuffle_zscore(
    parent1: &[u8],
    parent2: &[u8],
    recombinant: &[u8],
    out: &[u8],
    use_pattern: bool,
    index: usize,
    permutations: usize,
    seed: u64,
) -> PyResult<f64> {
    let len = parent1
        .len()
        .min(parent2.len())
        .min(recombinant.len())
        .min(out.len());
    if len == 0 || permutations == 0 {
        return Ok(f64::NAN);
    }
    let mut true_counts = [0usize; 15];
    for i in 0..len {
        add_pattern_count(
            &mut true_counts,
            parent1[i],
            parent2[i],
            recombinant[i],
            out[i],
        );
    }
    let true_value = if use_pattern {
        *true_counts.get(index).unwrap_or(&0) as f64
    } else {
        *siscan_sum_pattern_counts(&true_counts)
            .get(index)
            .unwrap_or(&0) as f64
    };

    let null_dist: Vec<f64> = (0..permutations)
        .into_par_iter()
        .map(|perm| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(perm as u64));
            let mut counts = [0usize; 15];
            for i in 0..len {
                let mut column = [parent1[i], parent2[i], recombinant[i], out[i]];
                for j in (1..4).rev() {
                    let k = rng.gen_range(0..=j);
                    column.swap(j, k);
                }
                add_pattern_count(&mut counts, column[0], column[1], column[2], column[3]);
            }
            if use_pattern {
                *counts.get(index).unwrap_or(&0) as f64
            } else {
                *siscan_sum_pattern_counts(&counts).get(index).unwrap_or(&0) as f64
            }
        })
        .collect();
    let mean = null_dist.iter().sum::<f64>() / null_dist.len() as f64;
    let variance = null_dist
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / null_dist.len() as f64;
    let sd = variance.sqrt();
    if sd == 0.0 {
        Ok(f64::NAN)
    } else {
        Ok((true_value - mean) / sd)
    }
}

#[pyfunction]
pub fn siscan_window_zscores(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    out: &[u8],
    align_len: usize,
    win_size: usize,
    step_size: usize,
    permutations: usize,
    seed: u64,
) -> PyResult<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    if align_len == 0 || win_size == 0 || step_size == 0 {
        return Ok((vec![], vec![]));
    }
    let seq_len = align_len
        .min(seq0.len())
        .min(seq1.len())
        .min(seq2.len())
        .min(out.len());
    let window_results: Vec<(usize, [f64; 15], [f64; 9])> = (0..seq_len)
        .step_by(step_size)
        .collect::<Vec<_>>()
        .into_par_iter()
        .filter_map(|window| {
            let win_end = (window + win_size).min(seq_len);
            let center = (window + window + win_size) / 2;
            if center >= align_len || window >= win_end {
                return None;
            }

            let mut true_counts = [0usize; 15];
            for idx in window..win_end {
                add_pattern_count(&mut true_counts, seq0[idx], seq1[idx], seq2[idx], out[idx]);
            }
            let true_sums = siscan_sum_pattern_counts(&true_counts);
            let mut pat_sum = [0.0; 15];
            let mut pat_sum_sq = [0.0; 15];
            let mut sum_sum = [0.0; 9];
            let mut sum_sum_sq = [0.0; 9];

            for perm in 0..permutations {
                let mut rng = ChaCha8Rng::seed_from_u64(
                    seed.wrapping_add((window as u64).wrapping_mul(1_000_003))
                        .wrapping_add(perm as u64),
                );
                let mut counts = [0usize; 15];
                for idx in window..win_end {
                    let mut column = [seq0[idx], seq1[idx], seq2[idx], out[idx]];
                    for j in (1..4).rev() {
                        let k = rng.gen_range(0..=j);
                        column.swap(j, k);
                    }
                    add_pattern_count(&mut counts, column[0], column[1], column[2], column[3]);
                }
                let sums = siscan_sum_pattern_counts(&counts);
                for i in 0..15 {
                    let value = counts[i] as f64;
                    pat_sum[i] += value;
                    pat_sum_sq[i] += value * value;
                }
                for i in 0..9 {
                    let value = sums[i] as f64;
                    sum_sum[i] += value;
                    sum_sum_sq[i] += value * value;
                }
            }

            let denom = permutations.max(1) as f64;
            let mut pat_z = [0.0; 15];
            let mut sum_z = [0.0; 9];
            for i in 0..15 {
                let mean = pat_sum[i] / denom;
                let variance = (pat_sum_sq[i] / denom) - mean * mean;
                let sd = variance.max(0.0).sqrt();
                if sd != 0.0 {
                    pat_z[i] = (true_counts[i] as f64 - mean) / sd;
                }
            }
            for i in 0..9 {
                let mean = sum_sum[i] / denom;
                let variance = (sum_sum_sq[i] / denom) - mean * mean;
                let sd = variance.max(0.0).sqrt();
                if sd != 0.0 {
                    sum_z[i] = (true_sums[i] as f64 - mean) / sd;
                }
            }
            Some((center, pat_z, sum_z))
        })
        .collect();

    let mut pattern_values = vec![vec![0.0; 15]; align_len];
    let mut sum_values = vec![vec![0.0; 9]; align_len];
    for (center, pat_z, sum_z) in window_results {
        pattern_values[center] = pat_z.to_vec();
        sum_values[center] = sum_z.to_vec();
    }
    Ok((pattern_values, sum_values))
}
