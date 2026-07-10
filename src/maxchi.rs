//! MaxChi recombination detection (Maynard Smith 1992) execution kernel.

use pyo3::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::common::{
    chi2_contingency, count_matches, gaussian_filter_nearest, identify_recombinant_idx,
};

#[pyfunction]
pub fn maxchi_table(
    a_right: &[u8],
    b_right: &[u8],
    a_left: &[u8],
    b_left: &[u8],
) -> PyResult<Vec<Vec<usize>>> {
    let left_matches = count_matches(a_left, b_left);
    let left_len = a_left.len().min(b_left.len());
    let right_matches = count_matches(a_right, b_right);
    let right_len = a_right.len().min(b_right.len());
    let left_mismatches = left_len - left_matches;
    let right_mismatches = right_len - right_matches;
    Ok(vec![
        vec![left_matches, left_mismatches, left_len],
        vec![right_matches, right_mismatches, right_len],
        vec![
            left_matches + right_matches,
            left_mismatches + right_mismatches,
            left_len + right_len,
        ],
    ])
}

pub fn maxchi_table_internal(
    a_right: &[u8],
    b_right: &[u8],
    a_left: &[u8],
    b_left: &[u8],
) -> [[usize; 3]; 3] {
    let left_matches = count_matches(a_left, b_left);
    let left_len = a_left.len().min(b_left.len());
    let right_matches = count_matches(a_right, b_right);
    let right_len = a_right.len().min(b_right.len());
    let left_mismatches = left_len - left_matches;
    let right_mismatches = right_len - right_matches;
    [
        [left_matches, left_mismatches, left_len],
        [right_matches, right_mismatches, right_len],
        [
            left_matches + right_matches,
            left_mismatches + right_mismatches,
            left_len + right_len,
        ],
    ]
}

#[pyfunction]
pub fn maxchi_execute(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    poly_sites: Vec<usize>,
    win_size: usize,
    fail_limit: usize,
) -> PyResult<Vec<(usize, Vec<usize>, usize, usize, f64)>> {
    let seqs = [seq0, seq1, seq2];
    let seq_len = seq0.len().min(seq1.len()).min(seq2.len());
    if win_size == 0 || poly_sites.len() <= win_size {
        return Ok(vec![]);
    }

    let pairs = [(0usize, 1usize), (1, 2), (2, 0)];
    let mut chi2_values = vec![vec![0.0; seq_len]; 3];
    let k2 = win_size / 2;
    let mut l_for_bonferroni = 0usize;
    for (pair_idx, (i, j)) in pairs.iter().enumerate() {
        let mut left = 0usize;
        let mut right = win_size;
        for k in (win_size / 2)..(poly_sites.len().saturating_sub(win_size / 2)) {
            l_for_bonferroni = left;
            if right > seq_len || k > seq_len {
                break;
            }
            let table = maxchi_table_internal(
                &seqs[*i][k..right],
                &seqs[*j][k..right],
                &seqs[*i][left..k],
                &seqs[*j][left..k],
            );
            if let Some((chi2, _)) = chi2_contingency(table) {
                let idx = k + k2;
                if idx < poly_sites.len() && poly_sites[idx] < seq_len {
                    chi2_values[pair_idx][poly_sites[idx]] = chi2;
                }
            }
            left += 1;
            right += 1;
        }
    }
    for values in &mut chi2_values {
        *values = gaussian_filter_nearest(values, 1.5);
    }

    let mut best_pair = 0usize;
    let mut best_chi = 0.0;
    let mut best_pos = 0usize;
    for (pair, values) in chi2_values.iter().enumerate() {
        for (pos, &chi) in values.iter().enumerate() {
            if chi > best_chi {
                best_pair = pair;
                best_chi = chi;
                best_pos = pos;
            }
        }
    }

    let bonferroni_denom = l_for_bonferroni.max(1) as f64;
    let dist = ChiSquared::new(1.0)
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
    if 1.0 - dist.cdf(best_chi) >= 0.05 / bonferroni_denom {
        return Ok(vec![]);
    }

    let (i, j) = pairs[best_pair];
    let seq_a = seqs[i];
    let seq_b = seqs[j];
    let mut left = best_pos.saturating_sub(win_size / 2);
    let mut right = (best_pos + win_size / 2).min(seq_len);
    let mut fail_count = 0usize;
    let mut best_score = 0.0;
    while fail_count < fail_limit {
        let mut candidates = vec![];
        if left > 0 && right < seq_len {
            let table = maxchi_table_internal(
                &seq_a[best_pos..right + 1],
                &seq_b[best_pos..right + 1],
                &seq_a[left - 1..best_pos],
                &seq_b[left - 1..best_pos],
            );
            if let Some((chi2, _)) = chi2_contingency(table) {
                candidates.push((0u8, chi2));
            }
        }
        if left < best_pos {
            let table = maxchi_table_internal(
                &seq_a[best_pos..right],
                &seq_b[best_pos..right],
                &seq_a[left + 1..best_pos],
                &seq_b[left + 1..best_pos],
            );
            if let Some((chi2, _)) = chi2_contingency(table) {
                candidates.push((1u8, chi2));
            }
        }
        if right > best_pos {
            let table = maxchi_table_internal(
                &seq_a[best_pos..right - 1],
                &seq_b[best_pos..right - 1],
                &seq_a[left..best_pos],
                &seq_b[left..best_pos],
            );
            if let Some((chi2, _)) = chi2_contingency(table) {
                candidates.push((2u8, chi2));
            }
        }
        if candidates.is_empty() {
            break;
        }
        let (best_move, best_move_chi) = candidates
            .into_iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        if best_move_chi > best_score {
            best_score = best_move_chi;
        } else {
            fail_count += 1;
        }
        match best_move {
            0 => {
                left -= 1;
                right += 1;
            }
            1 => left += 1,
            2 => right -= 1,
            _ => {}
        }
    }

    let left_peak = chi2_values[best_pair].get(left).copied().unwrap_or(0.0);
    let right_peak = chi2_values[best_pair].get(right).copied().unwrap_or(0.0);
    let midpoint = left + (right - left) / 2;
    let primary = if left_peak > right_peak {
        left
    } else {
        midpoint
    };
    let second = if primary == left { midpoint } else { right };
    if second <= primary {
        return Ok(vec![]);
    }
    let midpoint = primary + (second - primary) / 2;
    let table = maxchi_table_internal(
        &seq_a[midpoint..second],
        &seq_b[midpoint..second],
        &seq_a[primary..midpoint],
        &seq_b[primary..midpoint],
    );
    if let Some((chi2, _)) = chi2_contingency(table) {
        best_score = best_score.max(chi2);
    }
    let final_p = 1.0 - dist.cdf(best_score);
    let (rec_idx, parents) = identify_recombinant_idx(seqs, primary, second);
    Ok(vec![(rec_idx, parents, primary, second, final_p)])
}
