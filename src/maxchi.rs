//! MaxChi recombination detection (Maynard Smith 1992) execution kernel.

use pyo3::prelude::*;
use rayon::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::common::{
    chi2_contingency, count_matches, gaussian_filter_reflect, identify_recombinant_idx,
};
use crate::triplet::triplet_site_indices_serial;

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

fn prepare_pair_sequences(
    seq_a: &[u8],
    seq_b: &[u8],
    poly_sites: &[usize],
    strip_gaps: bool,
) -> (Vec<u8>, Vec<u8>, Vec<usize>) {
    let mut reduced_a = Vec::with_capacity(poly_sites.len());
    let mut reduced_b = Vec::with_capacity(poly_sites.len());
    let mut reduced_sites = Vec::with_capacity(poly_sites.len());
    for &site in poly_sites {
        if site >= seq_a.len() || site >= seq_b.len() {
            continue;
        }
        let a = seq_a[site];
        let b = seq_b[site];
        if strip_gaps && (a == b'-' || b == b'-') {
            continue;
        }
        reduced_a.push(a);
        reduced_b.push(b);
        reduced_sites.push(site);
    }
    (reduced_a, reduced_b, reduced_sites)
}

fn window_score(seq_a: &[u8], seq_b: &[u8], midpoint: usize, left: usize, right: usize) -> Option<f64> {
    let table = maxchi_table_internal(
        &seq_a[midpoint..right],
        &seq_b[midpoint..right],
        &seq_a[left..midpoint],
        &seq_b[left..midpoint],
    );
    chi2_contingency(table).map(|(chi2, _)| chi2)
}

fn map_poly_boundary(poly_sites: &[usize], index: usize, seq_len: usize) -> usize {
    if index == 0 {
        0
    } else if index >= poly_sites.len() {
        seq_len
    } else {
        poly_sites[index]
    }
}

fn maxchi_execute_core(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    poly_sites: &[usize],
    win_size: usize,
    fail_limit: usize,
    max_pvalue: f64,
    strip_gaps: bool,
) -> Vec<(usize, Vec<usize>, usize, usize, f64)> {
    let seqs = [seq0, seq1, seq2];
    let seq_len = seq0.len().min(seq1.len()).min(seq2.len());
    if win_size == 0 || poly_sites.len() <= win_size {
        return vec![];
    }

    let pairs = [(0usize, 1usize), (1, 2), (2, 0)];
    let k2 = win_size / 2;
    let pair_data = pairs
        .iter()
        .map(|(i, j)| prepare_pair_sequences(seqs[*i], seqs[*j], poly_sites, strip_gaps))
        .collect::<Vec<_>>();
    let mut chi2_values = pair_data
        .iter()
        .map(|(_, _, sites)| vec![0.0; sites.len()])
        .collect::<Vec<_>>();
    let mut bonferroni_tests = 0usize;
    for (pair_idx, (seq_a, seq_b, pair_sites)) in pair_data.iter().enumerate() {
        if pair_sites.len() <= win_size {
            continue;
        }
        let mut left = 0usize;
        let mut right = win_size;
        for k in k2..(pair_sites.len().saturating_sub(k2)) {
            if right > pair_sites.len() || k > right {
                break;
            }
            if let Some(chi2) = window_score(seq_a, seq_b, k, left, right) {
                chi2_values[pair_idx][k] = chi2;
                bonferroni_tests += 1;
            }
            left += 1;
            right += 1;
        }
    }
    if bonferroni_tests == 0 {
        return vec![];
    }
    for values in &mut chi2_values {
        *values = gaussian_filter_reflect(values, 1.5);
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

    let bonferroni_denom = bonferroni_tests as f64;
    let dist =
        ChiSquared::new(1.0).expect("ChiSquared(1.0) degrees of freedom is always valid");
    if best_chi <= 0.0 || 1.0 - dist.cdf(best_chi) >= max_pvalue / bonferroni_denom {
        return vec![];
    }

    let (seq_a, seq_b, pair_sites) = &pair_data[best_pair];
    let mut left = best_pos.saturating_sub(win_size / 2);
    let mut right = (best_pos + win_size / 2).min(seq_a.len());
    let mut fail_count = 0usize;
    let mut best_score = window_score(seq_a, seq_b, best_pos, left, right).unwrap_or(best_chi);
    while fail_count < fail_limit {
        let mut candidates = vec![];
        if left > 0 && right < seq_a.len() {
            if let Some(chi2) = window_score(seq_a, seq_b, best_pos, left - 1, right + 1) {
                candidates.push((0u8, chi2));
            }
        }
        if left < best_pos {
            if let Some(chi2) = window_score(seq_a, seq_b, best_pos, left + 1, right) {
                candidates.push((1u8, chi2));
            }
        }
        if right > best_pos {
            if let Some(chi2) = window_score(seq_a, seq_b, best_pos, left, right - 1) {
                candidates.push((2u8, chi2));
            }
        }
        if candidates.is_empty() {
            break;
        }
        // Manual first-wins scan: Rust's `Iterator::max_by` returns the LAST maximal
        // element on ties, while Python's `max(candidates, key=...)` (the fallback path's
        // exact equivalent, in maxchi.py's execute()) returns the FIRST. Candidates here
        // are built in a fixed (expand, contract_left, contract_right) order, so an exact
        // tie between them previously picked different moves in Rust vs. Python, causing
        // the two implementations' greedy window refinement to diverge onto different
        // (though equally-scoring) final windows.
        let mut best_move = candidates[0].0;
        let mut best_move_chi = candidates[0].1;
        for &(mv, chi) in candidates.iter().skip(1) {
            if chi > best_move_chi {
                best_move = mv;
                best_move_chi = chi;
            }
        }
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
    let primary = if left_peak > right_peak + 1e-12 {
        left
    } else {
        midpoint
    };
    let second = if primary == left { midpoint } else { right };
    if second <= primary {
        return vec![];
    }
    let midpoint = primary + (second - primary) / 2;
    if let Some(chi2) = window_score(seq_a, seq_b, midpoint, primary, second) {
        best_score = best_score.max(chi2);
    }
    let final_p = 1.0 - dist.cdf(best_score);
    let start = map_poly_boundary(pair_sites, primary, seq_len);
    let end = map_poly_boundary(pair_sites, second, seq_len);
    if end <= start {
        return vec![];
    }
    let (rec_idx, parents) = identify_recombinant_idx(seqs, start, end);
    vec![(rec_idx, parents, start, end, final_p)]
}

#[pyfunction]
pub fn maxchi_execute(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    poly_sites: Vec<usize>,
    win_size: usize,
    fail_limit: usize,
    max_pvalue: f64,
    strip_gaps: bool,
) -> PyResult<Vec<(usize, Vec<usize>, usize, usize, f64)>> {
    Ok(maxchi_execute_core(
        seq0,
        seq1,
        seq2,
        &poly_sites,
        win_size,
        fail_limit,
        max_pvalue,
        strip_gaps,
    ))
}

/// Bulk, all-triplets MaxChi scan: mirrors `MaxChi.execute`'s per-triplet
/// logic (`maxchi_execute_core`, the same function the single-triplet
/// `maxchi_execute` pyfunction calls) for every `C(n, 3)` triplet
/// combination, parallelized across all of them with Rayon. See
/// `rdp_execute_all` (src/rdp.rs) / `siscan_scan_all` (src/siscan.rs) for
/// the same bulk-call pattern applied to the other per-triplet methods.
/// Unlike RDP, `maxchi_execute_core` already self-filters by `max_pvalue`
/// (its own Bonferroni-corrected p-value check), so no extra filtering is
/// needed here.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn maxchi_execute_all(
    names: Vec<String>,
    seqs: Vec<Vec<u8>>,
    win_size: usize,
    fail_limit: usize,
    max_pvalue: f64,
    strip_gaps: bool,
) -> PyResult<Vec<(String, Vec<String>, usize, usize, f64)>> {
    let n = seqs.len();
    if n < 3 {
        return Ok(vec![]);
    }

    let mut idxs = Vec::with_capacity(n * (n - 1) * (n - 2) / 6);
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                idxs.push((i, j, k));
            }
        }
    }

    let names_ref = &names;
    let seqs_ref = &seqs;
    let results: Vec<(String, Vec<String>, usize, usize, f64)> = idxs
        .into_par_iter()
        .flat_map_iter(|(i, j, k)| {
            let (poly_sites, _) = triplet_site_indices_serial(
                &seqs_ref[i],
                &seqs_ref[j],
                &seqs_ref[k],
            );
            let trio = [i, j, k];
            maxchi_execute_core(
                &seqs_ref[i],
                &seqs_ref[j],
                &seqs_ref[k],
                &poly_sites,
                win_size,
                fail_limit,
                max_pvalue,
                strip_gaps,
            )
            .into_iter()
            .map(move |(rec_idx, parent_idxs, start, end, pvalue)| {
                (
                    names_ref[trio[rec_idx]].clone(),
                    parent_idxs
                        .iter()
                        .map(|&p| names_ref[trio[p]].clone())
                        .collect(),
                    start,
                    end,
                    pvalue,
                )
            })
            .collect::<Vec<_>>()
        })
        .collect();

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::{map_poly_boundary, maxchi_execute, prepare_pair_sequences, window_score};

    #[test]
    fn strips_gaps_per_pair() {
        let seq_a = b"A-CGT";
        let seq_b = b"ATCG-";
        let poly_sites = vec![0usize, 1, 2, 3, 4];
        let (reduced_a, reduced_b, reduced_sites) =
            prepare_pair_sequences(seq_a, seq_b, &poly_sites, true);
        assert_eq!(reduced_a, b"ACG");
        assert_eq!(reduced_b, b"ACG");
        assert_eq!(reduced_sites, vec![0usize, 2, 3]);
    }

    #[test]
    fn maps_boundaries_once() {
        let poly_sites = vec![3usize, 8, 13];
        assert_eq!(map_poly_boundary(&poly_sites, 0, 20), 0);
        assert_eq!(map_poly_boundary(&poly_sites, 1, 20), 8);
        assert_eq!(map_poly_boundary(&poly_sites, 3, 20), 20);
    }

    #[test]
    fn synthetic_sparse_coordinate_oracle_is_non_empty() {
        let mut seq0 = vec![b'A'; 200];
        let mut seq1 = vec![b'A'; 200];
        let seq2 = vec![b'A'; 200];
        let poly_sites = (5usize..165).step_by(4).collect::<Vec<_>>();
        for (idx, site) in poly_sites.iter().enumerate() {
            seq0[*site] = if idx < 20 { b'A' } else { b'C' };
            seq1[*site] = if idx < 20 { b'C' } else { b'A' };
        }
        let result =
            maxchi_execute(&seq0, &seq1, &seq2, poly_sites, 10, 20, 1.0, false).unwrap();
        assert!(!result.is_empty());
    }

    #[test]
    fn initial_window_score_is_preserved() {
        let seq_a = b"AAAAAA";
        let seq_b = b"AATTTT";
        let score = window_score(seq_a, seq_b, 3, 0, 6).unwrap();
        assert!(score > 0.0);
    }

    #[test]
    fn sparse_coordinate_oracle_matches_expected_breakpoints() {
        let mut seq0 = vec![b'A'; 200];
        let mut seq1 = vec![b'A'; 200];
        let mut seq2 = vec![b'A'; 200];
        let poly_sites = (5usize..165).step_by(4).collect::<Vec<_>>();
        for (idx, site) in poly_sites.iter().enumerate() {
            seq0[*site] = if idx < 20 { b'A' } else { b'C' };
            seq1[*site] = if idx < 20 { b'C' } else { b'A' };
            seq2[*site] = if idx < 20 { b'A' } else { b'A' };
        }
        for (idx, site) in poly_sites.iter().enumerate() {
            if idx >= 20 {
                seq2[*site] = b'A';
            }
        }
        let result = maxchi_execute(&seq0, &seq1, &seq2, poly_sites.clone(), 10, 20, 1.0, false)
            .unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].0, 0);
        assert_eq!(result[0].1, vec![1usize, 2usize]);
        // (89, 200), not the previous (85, 105): fixing chi2_contingency's false-rejection
        // guard clause revealed that pairs (1,2) [B,C] and (2,0) [C,A] score an EXACT tie
        // throughout this perfectly mirror-symmetric synthetic alignment. That, in turn,
        // exposed a second bug where Rust's `Iterator::max_by`-based tie-breaking (which
        // returns the LAST maximal element) disagreed with Python's `max()`-based
        // tie-breaking (which returns the FIRST); both bugs are now fixed, and this wider,
        // more complete window is confirmed consistent between the Rust and Python
        // fallback paths (see test_maxchi.py's
        // test_execute_sparse_coordinate_oracle_rust_matches_python).
        assert_eq!((result[0].2, result[0].3), (89usize, 200usize));
    }

    #[test]
    fn sparse_coordinate_oracle_respects_strip_gaps_and_pvalue() {
        let mut seq0 = vec![b'A'; 200];
        let mut seq1 = vec![b'A'; 200];
        let mut seq2 = vec![b'A'; 200];
        let poly_sites = (5usize..165).step_by(4).collect::<Vec<_>>();
        for (idx, site) in poly_sites.iter().enumerate() {
            seq0[*site] = if idx < 20 { b'A' } else { b'C' };
            seq1[*site] = if idx < 20 { b'C' } else { b'A' };
            seq2[*site] = if idx < 20 { b'A' } else { b'A' };
        }
        for site in [poly_sites[4], poly_sites[5], poly_sites[24], poly_sites[25]] {
            seq0[site] = b'-';
        }
        let keep_gaps =
            maxchi_execute(&seq0, &seq1, &seq2, poly_sites.clone(), 10, 20, 1.0, false).unwrap();
        let strip_gaps =
            maxchi_execute(&seq0, &seq1, &seq2, poly_sites.clone(), 10, 20, 1.0, true).unwrap();
        let strict_p =
            maxchi_execute(&seq0, &seq1, &seq2, poly_sites, 10, 20, 0.01, true).unwrap();
        // With the chi2_contingency false-rejection guard fixed, the winning pair (B, C)
        // never involves seq0 (the only sequence carrying these 4 incidental gaps), so
        // keep_gaps now correctly detects the same strong, dominant signal as strip_gaps
        // instead of being spuriously suppressed -- these 4 gapped sites out of 40
        // polymorphic sites were never actually pivotal to this alignment's recombination
        // signal.
        assert_eq!(keep_gaps.len(), 1);
        assert_eq!((keep_gaps[0].2, keep_gaps[0].3), (89usize, 200usize));
        assert_eq!(strip_gaps.len(), 1);
        assert_eq!((strip_gaps[0].2, strip_gaps[0].3), (89usize, 200usize));
        assert!(strict_p.is_empty());
    }
}
