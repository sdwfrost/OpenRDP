//! Chimaera recombination detection (Posada & Crandall 2001) execution kernel.

use pyo3::prelude::*;
use rayon::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::common::{chi2_contingency, count_nonzero, gaussian_filter_reflect};
use crate::triplet::triplet_site_indices_serial;

#[pyfunction]
pub fn chimaera_table(
    left: &[u8],
    right: &[u8],
    half_win_size: usize,
) -> PyResult<Vec<Vec<usize>>> {
    let right_ones = count_nonzero(right);
    let left_ones = count_nonzero(left);
    let right_zeros = right_ones.abs_diff(half_win_size);
    let left_zeros = left_ones.abs_diff(half_win_size);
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
    let right_zeros = right_ones.abs_diff(half_win_size);
    let left_zeros = left_ones.abs_diff(half_win_size);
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

fn filter_info_sites(seqs: [&[u8]; 3], info_sites: &[usize], strip_gaps: bool) -> Vec<usize> {
    if !strip_gaps {
        return info_sites.to_vec();
    }

    let seq_len = seqs.iter().map(|seq| seq.len()).min().unwrap_or(0);
    info_sites
        .iter()
        .copied()
        .filter(|&site| site < seq_len && seqs.iter().all(|seq| seq[site] != b'-'))
        .collect()
}

fn chimaera_compress(
    rec: &[u8],
    parent_a: &[u8],
    parent_b: &[u8],
    info_sites: &[usize],
) -> (Vec<u8>, Vec<usize>) {
    let mut comp = Vec::with_capacity(info_sites.len());
    let mut comp_sites = Vec::with_capacity(info_sites.len());

    for &site in info_sites {
        if site >= rec.len() || site >= parent_a.len() || site >= parent_b.len() {
            continue;
        }
        if rec[site] == parent_a[site] {
            comp.push(0);
            comp_sites.push(site);
        } else if rec[site] == parent_b[site] {
            comp.push(1);
            comp_sites.push(site);
        }
    }

    (comp, comp_sites)
}

fn normalized_window_size(win_size: usize, num_sites: usize) -> usize {
    let mut window = win_size.min(num_sites);
    if window % 2 == 1 {
        window -= 1;
    }
    window
}

fn chimaera_refine(comp: &[u8], start: usize, end: usize) -> (usize, usize) {
    if comp.is_empty() {
        return (start, end);
    }

    let start = start.min(comp.len() - 1);
    let end = end.clamp(start, comp.len() - 1);

    let mut adj = 0usize;
    let mut left_final = None;
    while start >= adj || start + adj < end {
        if start + adj < end && comp[start + adj] == 1 {
            left_final = Some(start + adj);
            break;
        }
        if start >= adj && comp[start - adj] == 1 {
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

fn map_breakpoints(comp_sites: &[usize], start: usize, end: usize) -> (usize, usize) {
    if comp_sites.is_empty() {
        return (start, end);
    }

    let start_idx = start.min(comp_sites.len() - 1);
    let end_idx = end.clamp(start_idx, comp_sites.len() - 1);
    (comp_sites[start_idx], comp_sites[end_idx])
}

fn chimaera_execute_core(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    info_sites: &[usize],
    win_size: usize,
    max_pvalue: f64,
    strip_gaps: bool,
    fail_limit: usize,
) -> Vec<(usize, Vec<usize>, usize, usize, f64)> {
    let seqs = [seq0, seq1, seq2];
    let filtered_info_sites = filter_info_sites(seqs, info_sites, strip_gaps);
    let combos = [(0usize, 1usize, 2usize), (1, 2, 0), (2, 1, 0)];
    let dist = ChiSquared::new(1.0).expect("ChiSquared(1.0) degrees of freedom is always valid");
    let mut results = vec![];

    for (rec_idx, p1_idx, p2_idx) in combos {
        let (comp, comp_sites) = chimaera_compress(
            seqs[rec_idx],
            seqs[p1_idx],
            seqs[p2_idx],
            &filtered_info_sites,
        );
        let window = normalized_window_size(win_size, comp.len());
        if window <= 1 || comp.len() <= window {
            continue;
        }

        let half = window / 2;
        let mut chi2_values = vec![0.0; comp.len()];
        let mut tested_windows = 0usize;
        for k in 0..=(comp.len() - window) {
            let table =
                chimaera_table_internal(&comp[k..k + half], &comp[k + half..k + window], half);
            tested_windows += 1;
            if let Some((chi2, _)) = chi2_contingency(table) {
                chi2_values[k + half] = chi2;
            }
        }
        if tested_windows == 0 {
            continue;
        }

        let chi2_values = gaussian_filter_reflect(&chi2_values, 1.5);
        // Manual first-wins scan, matching chimaera.py's fallback `for i, value in
        // enumerate(chi2_values): if value > best[0]: best = (value, i)` (initial best is
        // (0, 0), and only a *strictly* greater value ever replaces it). Rust's
        // `Iterator::max_by` returns the LAST maximal element on ties rather than the
        // first, which previously made Rust and Python pick different peak positions
        // whenever two or more positions tied exactly (e.g. perfectly symmetric
        // synthetic/degenerate inputs).
        let mut best_pos = 0usize;
        let mut best_chi = 0.0f64;
        for (idx, &value) in chi2_values.iter().enumerate() {
            if value > best_chi {
                best_chi = value;
                best_pos = idx;
            }
        }

        if 1.0 - dist.cdf(best_chi) >= max_pvalue / tested_windows as f64 {
            continue;
        }

        let mut left = best_pos.saturating_sub(window / 2);
        let mut right = (best_pos + window / 2).min(comp.len());
        if left >= best_pos || right <= best_pos {
            continue;
        }

        let mut fail_count = 0usize;
        let mut best_score = best_chi;
        while fail_count < fail_limit {
            let mut candidates = vec![];

            if left > 0 && right < comp.len() {
                let next_left = left - 1;
                let next_right = right + 1;
                let half_window = (next_right - next_left) / 2;
                let table = chimaera_table_internal(
                    &comp[next_left..best_pos],
                    &comp[best_pos..next_right],
                    half_window,
                );
                if let Some((chi2, _)) = chi2_contingency(table) {
                    candidates.push((0u8, chi2));
                }
            }

            if left < best_pos {
                let next_left = left + 1;
                let half_window = (right - next_left) / 2;
                if half_window > 0 {
                    let table = chimaera_table_internal(
                        &comp[next_left..best_pos],
                        &comp[best_pos..right],
                        half_window,
                    );
                    if let Some((chi2, _)) = chi2_contingency(table) {
                        candidates.push((1u8, chi2));
                    }
                }
            }

            if right > best_pos + 1 {
                let next_right = right - 1;
                let half_window = (next_right - left) / 2;
                if half_window > 0 {
                    let table = chimaera_table_internal(
                        &comp[left..best_pos],
                        &comp[best_pos..next_right],
                        half_window,
                    );
                    if let Some((chi2, _)) = chi2_contingency(table) {
                        candidates.push((2u8, chi2));
                    }
                }
            }

            if candidates.is_empty() {
                break;
            }

            // First-wins scan (see the analogous fix in maxchi.rs / above in this file):
            // matches chimaera.py's fallback `max(candidates, key=lambda x: x[1])`, which
            // returns the first of any tied candidates, not the last.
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

        let left_peak = chi2_values.get(left).copied().unwrap_or(0.0);
        let right_peak = chi2_values
            .get(right.min(chi2_values.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0.0);
        let midpoint = left + (right - left) / 2;
        let primary = if left_peak > right_peak {
            left
        } else {
            midpoint
        };
        let second = if primary == left { midpoint } else { right };
        if second <= primary {
            continue;
        }

        // Matches chimaera.py's `second_break - (second_break - primary_breakpoint)//2`
        // exactly. This is NOT equivalent to `primary + (second - primary) / 2` when
        // `second - primary` is odd (integer division rounds differently depending on
        // which end you subtract the half-difference from), so the "start + diff/2" form
        // used above for the *first* midpoint (matching chimaera.py's own `left + (right
        // - left)//2`) must not be reused here.
        let midpoint = second - (second - primary) / 2;
        if midpoint <= primary || midpoint >= second {
            continue;
        }
        let table = chimaera_table_internal(
            &comp[primary..midpoint],
            &comp[midpoint..second],
            (second - primary) / 2,
        );
        if let Some((chi2, _)) = chi2_contingency(table) {
            best_score = best_score.max(chi2);
        }

        let final_p = 1.0 - dist.cdf(best_score);
        let (start, end) = chimaera_refine(&comp, primary, second.saturating_sub(1));
        let (start, end) = map_breakpoints(&comp_sites, start, end);
        results.push((rec_idx, vec![p1_idx, p2_idx], start, end, final_p));
    }

    results
}

#[pyfunction]
pub fn chimaera_execute(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    info_sites: Vec<usize>,
    win_size: usize,
    max_pvalue: f64,
    strip_gaps: bool,
    fail_limit: usize,
) -> PyResult<Vec<(usize, Vec<usize>, usize, usize, f64)>> {
    Ok(chimaera_execute_core(
        seq0,
        seq1,
        seq2,
        &info_sites,
        win_size,
        max_pvalue,
        strip_gaps,
        fail_limit,
    ))
}

/// Bulk, all-triplets Chimaera scan: mirrors `Chimaera.execute`'s
/// per-triplet logic (`chimaera_execute_core`, the same function the
/// single-triplet `chimaera_execute` pyfunction calls) for every `C(n, 3)`
/// triplet combination, parallelized across all of them with Rayon. See
/// `rdp_execute_all` (src/rdp.rs) / `siscan_scan_all` (src/siscan.rs) for
/// the same bulk-call pattern applied to the other per-triplet methods.
/// Like MaxChi, `chimaera_execute_core` already self-filters by
/// `max_pvalue` per combo, so no extra filtering is needed here.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn chimaera_execute_all(
    names: Vec<String>,
    seqs: Vec<Vec<u8>>,
    win_size: usize,
    max_pvalue: f64,
    strip_gaps: bool,
    fail_limit: usize,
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
            let (_, info_sites) =
                triplet_site_indices_serial(&seqs_ref[i], &seqs_ref[j], &seqs_ref[k]);
            let trio = [i, j, k];
            chimaera_execute_core(
                &seqs_ref[i],
                &seqs_ref[j],
                &seqs_ref[k],
                &info_sites,
                win_size,
                max_pvalue,
                strip_gaps,
                fail_limit,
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
    use super::*;

    #[test]
    fn compress_tracks_original_sites() {
        let rec = b"AAGG";
        let parent_a = b"AAAA";
        let parent_b = b"GGGG";
        let (comp, comp_sites) = chimaera_compress(rec, parent_a, parent_b, &[2, 3]);
        assert_eq!(vec![1, 1], comp);
        assert_eq!(vec![2, 3], comp_sites);
    }

    #[test]
    fn execute_finds_synthetic_event() {
        let rec = b"AAAAAAAAGGGGGGGG";
        let parent_a = b"AAAAAAAAAAAAAAAA";
        let parent_b = b"GGGGGGGGGGGGGGGG";
        let results = chimaera_execute(
            rec,
            parent_a,
            parent_b,
            (0..16).collect(),
            10,
            1.0,
            false,
            10,
        )
        .unwrap();

        assert!(!results.is_empty());
        assert!(results
            .iter()
            .any(|(rec_idx, parents, start, end, pvalue)| {
                *rec_idx == 0
                    && parents == &vec![1, 2]
                    && *start <= 8
                    && *end >= 8
                    && *pvalue >= 0.0
                    && *pvalue <= 1.0
            }));
    }

    #[test]
    fn strip_gaps_matches_gapless_sites() {
        let gapped_results = chimaera_execute(
            b"AAAAAAAAGGGGGG--",
            b"AAAAAAAAAAAAAA--",
            b"GGGGGGGGGGGGGGGG",
            (0..16).collect(),
            10,
            1.0,
            true,
            10,
        )
        .unwrap();
        let gapless_results = chimaera_execute(
            b"AAAAAAAAGGGGGG",
            b"AAAAAAAAAAAAAA",
            b"GGGGGGGGGGGGGG",
            (0..14).collect(),
            10,
            1.0,
            false,
            10,
        )
        .unwrap();

        assert!(!gapped_results.is_empty());
        assert_eq!(gapped_results.len(), gapless_results.len());
        assert_eq!(gapped_results[0].0, gapless_results[0].0);
        assert_eq!(gapped_results[0].1, gapless_results[0].1);
        assert_eq!(gapped_results[0].2, gapless_results[0].2);
        assert_eq!(gapped_results[0].3, gapless_results[0].3);
    }
}
