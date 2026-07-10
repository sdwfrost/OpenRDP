//! Chimaera recombination detection (Posada & Crandall 2001) execution kernel.

use pyo3::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::common::{chi2_contingency, count_nonzero, gaussian_filter_nearest};

#[pyfunction]
pub fn chimaera_table(
    left: &[u8],
    right: &[u8],
    half_win_size: usize,
) -> PyResult<Vec<Vec<usize>>> {
    let right_ones = count_nonzero(right);
    let left_ones = count_nonzero(left);
    let right_zeros = half_win_size.saturating_sub(right_ones);
    let left_zeros = half_win_size.saturating_sub(left_ones);
    Ok(vec![
        vec![right_ones, right_zeros, half_win_size],
        vec![left_ones, left_zeros, half_win_size],
        vec![
            right_ones + left_ones,
            right_zeros + left_zeros,
            half_win_size * 2,
        ],
    ])
}

fn chimaera_table_internal(left: &[u8], right: &[u8], half_win_size: usize) -> [[usize; 3]; 3] {
    let right_ones = count_nonzero(right);
    let left_ones = count_nonzero(left);
    let right_zeros = half_win_size.saturating_sub(right_ones);
    let left_zeros = half_win_size.saturating_sub(left_ones);
    [
        [right_ones, right_zeros, half_win_size],
        [left_ones, left_zeros, half_win_size],
        [
            right_ones + left_ones,
            right_zeros + left_zeros,
            half_win_size * 2,
        ],
    ]
}

fn chimaera_compress(
    rec: &[u8],
    parent_a: &[u8],
    parent_b: &[u8],
    info_sites: &[usize],
) -> Vec<u8> {
    info_sites
        .iter()
        .filter_map(|&site| {
            if site >= rec.len() || site >= parent_a.len() || site >= parent_b.len() {
                None
            } else if rec[site] == parent_a[site] {
                Some(0)
            } else if rec[site] == parent_b[site] {
                Some(1)
            } else {
                None
            }
        })
        .collect()
}

fn chimaera_refine(comp: &[u8], start: usize, end: usize) -> (usize, usize) {
    let mut adj = 0usize;
    let mut left_final = None;
    while start >= adj || start + adj < end {
        if start + adj < end && comp[start + adj] == 1 {
            left_final = Some(start + adj);
            break;
        }
        if start > adj && comp[start - adj] == 1 {
            left_final = Some(start - adj);
            break;
        }
        adj += 1;
        if adj > comp.len() {
            break;
        }
    }
    let left_final = left_final.unwrap_or(start);

    adj = 0;
    let mut right_final = None;
    while end > start + adj || end + adj < comp.len() {
        if end > start + adj && comp[end - adj] == 1 {
            right_final = Some(end - adj);
            break;
        }
        if end + adj < comp.len() && comp[end + adj] == 1 {
            right_final = Some(end + adj);
            break;
        }
        adj += 1;
        if adj > comp.len() {
            break;
        }
    }
    (left_final, right_final.unwrap_or(end))
}

#[pyfunction]
pub fn chimaera_execute(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    info_sites: Vec<usize>,
    poly_sites: Vec<usize>,
    win_size: usize,
    fail_limit: usize,
) -> PyResult<Vec<(usize, Vec<usize>, usize, usize, f64)>> {
    let seqs = [seq0, seq1, seq2];
    let seq_len = seq0.len().min(seq1.len()).min(seq2.len());
    if win_size == 0 || info_sites.len() <= win_size {
        return Ok(vec![]);
    }
    let combos = [(0usize, 1usize, 2usize), (1, 2, 0), (2, 1, 0)];
    let dist = ChiSquared::new(1.0)
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
    let mut results = vec![];

    for (rec_idx, p1_idx, p2_idx) in combos {
        let comp = chimaera_compress(seqs[rec_idx], seqs[p1_idx], seqs[p2_idx], &info_sites);
        if comp.len() <= win_size {
            continue;
        }
        let half = win_size / 2;
        let mut chi2_values = vec![0.0; seq_len];
        for k in 0..(comp.len() - win_size) {
            let table =
                chimaera_table_internal(&comp[k..k + half], &comp[k + half..k + win_size], half);
            if let Some((chi2, _)) = chi2_contingency(table) {
                let idx = k + half;
                if idx < poly_sites.len() && poly_sites[idx] < seq_len {
                    chi2_values[poly_sites[idx]] = chi2;
                }
            }
        }
        let chi2_values = gaussian_filter_nearest(&chi2_values, 1.5);
        let (best_pos, best_chi) = chi2_values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, &value)| (idx, value))
            .unwrap_or((0, 0.0));
        if 1.0 - dist.cdf(best_chi) >= 0.05 / (comp.len() as f64) - win_size as f64 {
            continue;
        }

        let mut left = best_pos
            .saturating_sub(win_size / 2)
            .min(comp.len().saturating_sub(1));
        let mut right = (best_pos + win_size / 2).min(comp.len());
        let k = best_pos.min(comp.len());
        let mut fail_count = 0usize;
        let mut best_score = 0.0;
        while fail_count < fail_limit {
            let mut candidates = vec![];
            let half_window = (right.saturating_sub(left)) / 2;
            if left > 0 && right < comp.len() && left - 1 <= k && k <= right + 1 {
                let table =
                    chimaera_table_internal(&comp[left - 1..k], &comp[k..right + 1], half_window);
                if let Some((chi2, _)) = chi2_contingency(table) {
                    candidates.push((0u8, chi2));
                }
            }
            if left < k && k <= right {
                let table =
                    chimaera_table_internal(&comp[left + 1..k], &comp[k..right], half_window);
                if let Some((chi2, _)) = chi2_contingency(table) {
                    candidates.push((1u8, chi2));
                }
            }
            if right > k && left <= k && right > 0 {
                let table =
                    chimaera_table_internal(&comp[left..k], &comp[k..right - 1], half_window);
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

        let left_peak = chi2_values.get(left).copied().unwrap_or(0.0);
        let right_peak = chi2_values.get(right).copied().unwrap_or(0.0);
        let midpoint = left + (right.saturating_sub(left)) / 2;
        let primary = if left_peak > right_peak {
            left
        } else {
            midpoint
        };
        let second = if primary == left { midpoint } else { right };
        if second <= primary || second > comp.len() {
            continue;
        }
        let midpoint = primary + (second - primary) / 2;
        let table = chimaera_table_internal(
            &comp[primary..midpoint],
            &comp[midpoint..second],
            (second - primary) / 2,
        );
        if let Some((chi2, _)) = chi2_contingency(table) {
            best_score = best_score.max(chi2);
        }
        let final_p = 1.0 - dist.cdf(best_score);
        let (start, end) = chimaera_refine(&comp, primary, second);
        results.push((rec_idx, vec![p1_idx, p2_idx], start, end, final_p));
    }

    Ok(results)
}
