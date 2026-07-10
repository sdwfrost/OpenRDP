//! Shared sequence kernels and statistical helpers used across methods.

use pyo3::prelude::*;
use rayon::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};
use statrs::function::gamma::ln_gamma;

/// Below this length, parallel iteration overhead outweighs its benefit.
pub const PAR_THRESHOLD: usize = 4096;

pub fn is_acgt(b: u8) -> bool {
    matches!(b, b'A' | b'C' | b'G' | b'T')
}

#[pyfunction]
pub fn percent_diff_bytes(a: &[u8], b: &[u8]) -> PyResult<f64> {
    let len = a.len().min(b.len());
    let (diffs, valid) = if len >= PAR_THRESHOLD {
        (0..len)
            .into_par_iter()
            .fold(
                || (0usize, 0usize),
                |(diffs, valid), i| {
                    let x = a[i];
                    let y = b[i];
                    if is_acgt(x) && is_acgt(y) {
                        (diffs + usize::from(x != y), valid + 1)
                    } else {
                        (diffs, valid)
                    }
                },
            )
            .reduce(|| (0, 0), |lhs, rhs| (lhs.0 + rhs.0, lhs.1 + rhs.1))
    } else {
        let mut diffs = 0usize;
        let mut valid = 0usize;
        for i in 0..len {
            let x = a[i];
            let y = b[i];
            if is_acgt(x) && is_acgt(y) {
                valid += 1;
                if x != y {
                    diffs += 1;
                }
            }
        }
        (diffs, valid)
    };
    if valid == 0 {
        Ok(0.0)
    } else {
        Ok(diffs as f64 / valid as f64)
    }
}

#[pyfunction]
pub fn jc_distance_bytes(a: &[u8], b: &[u8]) -> PyResult<f64> {
    let p = percent_diff_bytes(a, b)?;
    if p >= 0.75 {
        Ok(1.0)
    } else if p == 0.0 {
        Ok(0.0)
    } else {
        Ok(-0.75 * (1.0 - (p * 4.0 / 3.0)).ln())
    }
}

pub fn count_matches(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    if len >= PAR_THRESHOLD {
        (0..len).into_par_iter().filter(|&i| a[i] == b[i]).count()
    } else {
        a.iter().zip(b.iter()).filter(|(x, y)| x == y).count()
    }
}

pub fn count_nonzero(values: &[u8]) -> usize {
    if values.len() >= PAR_THRESHOLD {
        values.par_iter().filter(|&&x| x != 0).count()
    } else {
        values.iter().filter(|&&x| x != 0).count()
    }
}

#[pyfunction]
pub fn pairwise_identity_bytes(
    ab0: &[u8],
    ab1: &[u8],
    bc0: &[u8],
    bc1: &[u8],
    ac0: &[u8],
    ac1: &[u8],
) -> PyResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let ab_len = ab0.len().min(ab1.len());
    let bc_len = bc0.len().min(bc1.len());
    let ac_len = ac0.len().min(ac1.len());
    let ab = (0..ab_len)
        .into_par_iter()
        .map(|i| u8::from(ab0[i] == ab1[i]))
        .collect();
    let bc = (0..bc_len)
        .into_par_iter()
        .map(|i| u8::from(bc0[i] == bc1[i]))
        .collect();
    let ac = (0..ac_len)
        .into_par_iter()
        .map(|i| u8::from(ac0[i] == ac1[i]))
        .collect();
    Ok((ab, bc, ac))
}

pub fn pair_identity_at_sites(a: &[u8], b: &[u8], sites: &[usize]) -> Vec<u8> {
    sites
        .par_iter()
        .map(|&site| u8::from(site < a.len() && site < b.len() && a[site] == b[site]))
        .collect()
}

pub fn percent_identity(identity: &[u8]) -> f64 {
    if identity.is_empty() {
        0.0
    } else {
        identity.iter().map(|&x| x as usize).sum::<usize>() as f64 / identity.len() as f64 * 100.0
    }
}

pub fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let len = x.len().min(y.len());
    if len == 0 {
        return f64::NAN;
    }
    let mean_x = x.iter().take(len).sum::<f64>() / len as f64;
    let mean_y = y.iter().take(len).sum::<f64>() / len as f64;
    let mut numerator = 0.0;
    let mut x_ss = 0.0;
    let mut y_ss = 0.0;
    for i in 0..len {
        let dx = x[i] - mean_x;
        let dy = y[i] - mean_y;
        numerator += dx * dy;
        x_ss += dx * dx;
        y_ss += dy * dy;
    }
    let denom = x_ss.sqrt() * y_ss.sqrt();
    if denom == 0.0 {
        f64::NAN
    } else {
        numerator / denom
    }
}

pub fn jc_distance_region(a: &[u8], b: &[u8], start: usize, end: usize) -> f64 {
    let end = end.min(a.len()).min(b.len());
    if start >= end {
        return 0.0;
    }
    let mut diffs = 0usize;
    let mut valid = 0usize;
    for i in start..end {
        if is_acgt(a[i]) && is_acgt(b[i]) {
            valid += 1;
            diffs += usize::from(a[i] != b[i]);
        }
    }
    if valid == 0 {
        0.0
    } else {
        let p = diffs as f64 / valid as f64;
        if p >= 0.75 {
            1.0
        } else if p == 0.0 {
            0.0
        } else {
            -0.75 * (1.0 - (p * 4.0 / 3.0)).ln()
        }
    }
}

pub fn jc_distance_sampled(a: &[u8], b: &[u8], indices: &[usize]) -> f64 {
    let mut diffs = 0usize;
    let mut valid = 0usize;
    for &idx in indices {
        if idx < a.len() && idx < b.len() && is_acgt(a[idx]) && is_acgt(b[idx]) {
            valid += 1;
            diffs += usize::from(a[idx] != b[idx]);
        }
    }
    if valid == 0 {
        0.0
    } else {
        let p = diffs as f64 / valid as f64;
        if p >= 0.75 {
            1.0
        } else if p == 0.0 {
            0.0
        } else {
            -0.75 * (1.0 - (p * 4.0 / 3.0)).ln()
        }
    }
}

pub fn all_equal(values: &[f64]) -> bool {
    values
        .first()
        .map(|first| values.iter().all(|value| value == first))
        .unwrap_or(true)
}

/// Identify the most likely recombinant among three sequences using the
/// PhPr method: the sequence whose upstream/downstream JC-distance profiles
/// to the other two are least correlated is the recombinant.
pub fn identify_recombinant_idx(
    seqs: [&[u8]; 3],
    left: usize,
    right: usize,
) -> (usize, Vec<usize>) {
    let seq_len = seqs.iter().map(|seq| seq.len()).min().unwrap_or(0);
    let left = left.min(seq_len);
    let right = right.min(seq_len);
    let mut upstream = vec![vec![], vec![], vec![]];
    let mut downstream = vec![vec![], vec![], vec![]];
    for i in 0..3 {
        for j in 0..3 {
            if i != j {
                upstream[i].push(jc_distance_region(seqs[i], seqs[j], 0, left));
                downstream[i].push(jc_distance_region(seqs[i], seqs[j], right, seq_len));
            }
        }
    }

    let mut r_coeff = vec![0.0, 0.0, 0.0];
    if all_equal(&upstream[0]) || all_equal(&downstream[0]) {
        r_coeff[0] = f64::NAN;
    } else if all_equal(&upstream[1]) || all_equal(&downstream[1]) {
        r_coeff[1] = f64::NAN;
    } else if all_equal(&upstream[2]) || all_equal(&downstream[2]) {
        r_coeff[2] = f64::NAN;
    } else {
        for i in 0..3 {
            r_coeff[i] = pearson(&upstream[i], &downstream[i]);
        }
    }

    let mut rec_idx = 0usize;
    for i in 1..3 {
        if r_coeff[i].is_nan() || (!r_coeff[rec_idx].is_nan() && r_coeff[i] < r_coeff[rec_idx]) {
            rec_idx = i;
        }
    }
    let parents = (0..3).filter(|&idx| idx != rec_idx).collect();
    (rec_idx, parents)
}

pub fn log_sum_exp(values: &[f64]) -> f64 {
    let max_value = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_value.is_finite() {
        return max_value;
    }
    max_value
        + values
            .iter()
            .map(|value| (value - max_value).exp())
            .sum::<f64>()
            .ln()
}

/// Log of the binomial survival function P(X >= m) computed in log-space to
/// avoid the underflow that a plain `1.0 - cdf(m - 1)` suffers for the tiny
/// tail probabilities these methods often produce.
pub fn binomial_logsf(m: usize, n: usize, p: f64) -> Option<f64> {
    if m == 0 {
        return Some(0.0);
    }
    if m > n || !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return None;
    }
    if p == 0.0 {
        return None;
    }
    if p == 1.0 {
        return Some(0.0);
    }
    let log_p = p.ln();
    let log_q = (1.0 - p).ln();
    let terms = (m..=n)
        .map(|i| {
            ln_gamma((n + 1) as f64) - ln_gamma((i + 1) as f64) - ln_gamma((n - i + 1) as f64)
                + i as f64 * log_p
                + (n - i) as f64 * log_q
        })
        .collect::<Vec<_>>();
    Some(log_sum_exp(&terms))
}

pub fn chi2_contingency(table: [[usize; 3]; 3]) -> Option<(f64, f64)> {
    if !((table[0][0] > 0 && table[0][1] > 0) || (table[1][0] > 0 && table[1][1] > 0)) {
        return None;
    }
    let total = table[2][2] as f64;
    if total == 0.0 {
        return None;
    }
    let mut chi2 = 0.0;
    for row in 0..3 {
        for col in 0..3 {
            let expected = table[row][2] as f64 * table[2][col] as f64 / total;
            if expected == 0.0 {
                return None;
            }
            let observed = table[row][col] as f64;
            chi2 += (observed - expected).powi(2) / expected;
        }
    }
    let dist = ChiSquared::new(4.0).ok()?;
    Some((chi2, 1.0 - dist.cdf(chi2)))
}

pub fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5).floor() as isize;
    let mut kernel = (-radius..=radius)
        .map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp())
        .collect::<Vec<_>>();
    let sum = kernel.iter().sum::<f64>();
    for value in &mut kernel {
        *value /= sum;
    }
    kernel
}

pub fn gaussian_filter_nearest(values: &[f64], sigma: f64) -> Vec<f64> {
    let kernel = gaussian_kernel(sigma);
    let radius = (kernel.len() / 2) as isize;
    (0..values.len())
        .into_par_iter()
        .map(|i| {
            kernel
                .iter()
                .enumerate()
                .map(|(k, weight)| {
                    let idx = (i as isize + k as isize - radius).clamp(0, values.len() as isize - 1)
                        as usize;
                    values[idx] * weight
                })
                .sum()
        })
        .collect()
}
