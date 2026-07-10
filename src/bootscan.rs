//! Bootscan (Salminen et al. 1995 / RDP5 RECSCAN) bootstrap distance kernels.

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::common::{binomial_logsf, jc_distance_sampled};

fn bootscan_distances_internal(
    query_rows: &[Vec<u8>],
    ref_rows: &[Vec<u8>],
    indices: &[usize],
) -> Vec<f64> {
    if !ref_rows.is_empty() {
        let pairs = query_rows
            .iter()
            .flat_map(|query| ref_rows.iter().map(move |reference| (query, reference)))
            .collect::<Vec<_>>();
        pairs
            .into_par_iter()
            .map(|(query, reference)| jc_distance_sampled(query, reference, indices))
            .collect()
    } else {
        let mut pairs = vec![];
        for i in 0..query_rows.len() {
            for j in (i + 1)..query_rows.len() {
                pairs.push((i, j));
            }
        }
        pairs
            .into_par_iter()
            .map(|(i, j)| jc_distance_sampled(&query_rows[i], &query_rows[j], indices))
            .collect()
    }
}

#[pyfunction]
pub fn bootscan_distances(
    query_rows: Vec<Vec<u8>>,
    ref_rows: Vec<Vec<u8>>,
    indices: Vec<usize>,
) -> PyResult<Vec<f64>> {
    Ok(bootscan_distances_internal(
        &query_rows,
        &ref_rows,
        &indices,
    ))
}

#[pyfunction]
pub fn bootscan_distance_replicates(
    query_rows: Vec<Vec<u8>>,
    ref_rows: Vec<Vec<u8>>,
    index_sets: Vec<Vec<usize>>,
) -> PyResult<(Vec<f64>, usize, usize)> {
    let num_replicates = index_sets.len();
    let num_pairs = if !ref_rows.is_empty() {
        query_rows.len() * ref_rows.len()
    } else {
        query_rows.len() * query_rows.len().saturating_sub(1) / 2
    };
    let flat = index_sets
        .into_par_iter()
        .map(|indices| bootscan_distances_internal(&query_rows, &ref_rows, &indices))
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect();
    Ok((flat, num_replicates, num_pairs))
}

/// Reinterprets a native-endian byte buffer (as produced by
/// `numpy_array.astype(np.float32).tobytes()` on the Python side) as a
/// `Vec<f32>`. `.astype(np.float32)` is an exact, lossless upcast from the
/// `float16` bootstrap-distance arrays `Bootscan._compute_dists` actually
/// produces (every `f16` value is exactly representable in `f32`), and
/// transferring bytes this way avoids PyO3 having to box every one of the
/// (potentially hundreds of millions of) individual floats as a Python
/// object, which a plain `Vec<f64>` FFI parameter would require.
fn f32_bytes_to_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Index of pair `(i, j)` (`i < j`) in a condensed (upper-triangular,
/// row-major) pairwise distance matrix over `n` items -- the same ordering
/// `scipy.spatial.distance.pdist`/`Bootscan.execute_in_memory`'s
/// `ab_idx`/`bc_idx`/`ac_idx` formulas use.
fn condensed_pair_index(n: usize, i: usize, j: usize) -> usize {
    i * (n - 1) - i * (i - 1) / 2 + j - i - 1
}

/// argmin over exactly 3 values, returning the FIRST index on ties --
/// matches `numpy.argmin`'s tie-breaking behavior, which
/// `Bootscan._compute_support` relies on (see its docstring).
fn argmin3(values: [f32; 3]) -> usize {
    let mut best = 0;
    for i in 1..3 {
        if values[i] < values[best] {
            best = i;
        }
    }
    best
}

/// argmax over exactly 3 values, returning the FIRST index on ties --
/// matches `numpy.argmax`'s tie-breaking behavior.
fn argmax3(values: [f64; 3]) -> usize {
    let mut best = 0;
    for i in 1..3 {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}

/// Port of `Bootscan._compute_support` for a single triplet: for every
/// window's already-computed `(num_replicates, num_pairs)` bootstrap
/// distance matrix, counts how often each of the 3 pairs (ab/bc/ac) "wins"
/// (has the smallest distance) across all replicates, batched exactly like
/// the numpy `argmin`/`bincount`-per-window original.
fn bootscan_support_for_triplet(
    windows: &[Vec<f32>],
    num_replicates: usize,
    ab_idx: usize,
    bc_idx: usize,
    ac_idx: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let num_windows = windows.len();
    let mut ab_support = vec![0.0f64; num_windows];
    let mut bc_support = vec![0.0f64; num_windows];
    let mut ac_support = vec![0.0f64; num_windows];
    let denom = num_replicates.max(1) as f64;
    for w in 0..num_windows {
        let matrix = &windows[w];
        if num_replicates == 0 {
            continue;
        }
        let num_pairs = matrix.len() / num_replicates;
        let (mut ab_wins, mut bc_wins, mut ac_wins) = (0usize, 0usize, 0usize);
        for r in 0..num_replicates {
            let base = r * num_pairs;
            match argmin3([
                matrix[base + ab_idx],
                matrix[base + bc_idx],
                matrix[base + ac_idx],
            ]) {
                0 => ab_wins += 1,
                1 => bc_wins += 1,
                _ => ac_wins += 1,
            }
        }
        ab_support[w] = ab_wins as f64 / denom;
        bc_support[w] = bc_wins as f64 / denom;
        ac_support[w] = ac_wins as f64 / denom;
    }
    (ab_support, bc_support, ac_support)
}

/// Counts alignment columns in `[start, end)` where `seqs[recomb_candidate]`
/// agrees with EITHER of the other two triplet members -- the `m`/`p`
/// computation in `Bootscan._execute_core`
/// (`np.sum(np.any(recomb_region_cand == other_seqs, axis=0))`).
fn count_any_match(seqs: [&[u8]; 3], recomb_candidate: usize, start: usize, end: usize) -> usize {
    let cand = seqs[recomb_candidate];
    let others: Vec<usize> = (0..3).filter(|&i| i != recomb_candidate).collect();
    let end = end.min(cand.len());
    if start >= end {
        return 0;
    }
    (start..end)
        .filter(|&pos| {
            others
                .iter()
                .any(|&o| pos < seqs[o].len() && seqs[o][pos] == cand[pos])
        })
        .count()
}

/// Port of `Bootscan._execute_core` for a single (non-reference-mode)
/// triplet: builds bootstrap-support arrays, finds alternating-support
/// transition windows, derives candidate recombinant regions, and computes
/// each region's binomial-tail p-value. Mirrors the Python method exactly,
/// including its window-index bookkeeping and tie-breaking.
#[allow(clippy::too_many_arguments)]
fn bootscan_execute_core(
    seqs: [&[u8]; 3],
    windows: &[Vec<f32>],
    num_replicates: usize,
    ab_idx: usize,
    bc_idx: usize,
    ac_idx: usize,
    win_size: usize,
    step_size: usize,
    cutoff: f64,
    align_len: usize,
) -> Vec<(usize, Vec<usize>, usize, usize, f64)> {
    let num_windows = windows.len();
    if num_windows == 0 || step_size == 0 {
        return vec![];
    }
    let (ab_support, bc_support, ac_support) =
        bootscan_support_for_triplet(windows, num_replicates, ab_idx, bc_idx, ac_idx);

    let mut supports_max = vec![0usize; num_windows];
    let mut thresh = [
        vec![false; num_windows],
        vec![false; num_windows],
        vec![false; num_windows],
    ];
    for w in 0..num_windows {
        let vals = [ab_support[w], bc_support[w], ac_support[w]];
        supports_max[w] = argmax3(vals);
        for (p, thresh_p) in thresh.iter_mut().enumerate() {
            thresh_p[w] = vals[p] > cutoff;
        }
    }

    // Identify areas where the bootstrap support alternates between two
    // different sequence pairs (`Bootscan._execute_core`'s
    // `transition_window_locations` loop).
    let mut transitions: Vec<usize> = vec![];
    let upper = num_windows.saturating_sub(step_size);
    for i in 1..upper {
        let any_thresh = (0..3).any(|p| thresh[p][i]);
        if !any_thresh {
            continue;
        }
        let max1 = (0..3).find(|&p| thresh[p][i]).unwrap();
        if thresh[max1][i + 1] {
            continue;
        }
        for j in 1..step_size {
            let max2 = supports_max[i + j];
            if max2 != max1 && thresh[max2][i + j] {
                transitions.push(i);
                transitions.push(i + j);
                break;
            }
        }
    }

    let mut twl = Vec::with_capacity(transitions.len() + 2);
    twl.push(0usize);
    twl.extend(transitions);
    twl.push(num_windows - 1);

    // groupings[rec_pot] lists which winning pair (0=ab, 1=bc, 2=ac) is
    // consistent with triplet member `rec_pot` being the recombinant.
    let groupings: [[usize; 2]; 3] = [[0, 2], [0, 1], [1, 2]];
    let mut possible_regions: Vec<(usize, (usize, usize))> = vec![];
    for (rec_pot, group) in groupings.iter().enumerate() {
        for w in 0..twl.len().saturating_sub(1) {
            let begin = twl[w];
            let end = twl[w + 1];
            let pair = supports_max[begin];
            let all_thresh = (begin..=end).all(|idx| thresh[pair][idx]);
            if all_thresh && group.contains(&pair) {
                let region_start = begin * step_size + win_size / 2;
                let region_end = end * step_size + win_size / 2;
                possible_regions.push((rec_pot, (region_start, region_end)));
            }
        }
    }

    let mut results = vec![];
    for (recomb_candidate, (start, end)) in possible_regions {
        if end <= start {
            continue;
        }
        let n = end - start;
        let m = count_any_match(seqs, recomb_candidate, start, end);
        let m_full = count_any_match(seqs, recomb_candidate, 0, align_len);
        let p = if align_len == 0 {
            0.0
        } else {
            m_full as f64 / align_len as f64
        };
        // RDP sums the binomial tail from m through n inclusive.
        let val = binomial_logsf(m, n, p).map_or(0.0, f64::exp);
        if val != 0.0 {
            let parents = (0..3).filter(|&i| i != recomb_candidate).collect();
            results.push((recomb_candidate, parents, start, end, val));
        }
    }
    results
}

/// Bulk, all-triplets Bootscan scan: mirrors `Bootscan.execute_in_memory`'s
/// per-triplet logic (`_compute_support` + `_execute_core`) for every
/// `C(n, 3)` triplet combination, parallelized across all of them with
/// Rayon, instead of paying Python `Triplet` construction plus
/// `_compute_support`'s per-window numpy fancy-indexing (`matrix[:,
/// (ab_idx, bc_idx, ac_idx)]`) once per triplet from a Python loop --
/// measured ~2.17ms/triplet on a real 40-sequence/9880-triplet benchmark
/// subset (worse than RDP/MaxChi/Chimaera's PRE-bulk-port per-triplet
/// costs), extrapolating to ~1.24 HOURS on a real 232-sequence/2.05-million
/// triplet alignment -- making Bootscan the dominant remaining per-triplet
/// bottleneck once those other three methods were bulk-ported.
///
/// Unlike RDP/MaxChi/Chimaera, this does NOT re-derive its inputs from raw
/// sequences alone: `dists_by_window` must be precomputed by the Python
/// caller via `Bootscan.scan_in_memory` (one call per window, unchanged --
/// that computation is already Rust/Rayon-accelerated via
/// `bootscan_distance_replicates` and does not scale with triplet count,
/// so it was not the bottleneck) and passed in as one native-endian
/// `float32` byte buffer per window (see `f32_bytes_to_vec`'s doc comment
/// for why bytes rather than a nested `Vec<f64>`). This function then
/// extracts each triplet's 3 relevant pair-columns from those
/// already-in-Rust-memory matrices directly, instead of Python
/// fancy-indexing them out one triplet at a time.
///
/// Only implements the plain (non-reference-alignment) triplet structure;
/// reference-alignment mode has a different `ab_idx`/`ac_idx` derivation
/// (`Bootscan.execute_in_memory`'s `is_ref` branch) and is not covered
/// here, matching the `not ref_file` gating every other bulk path uses.
///
/// Returns raw (unfiltered, unmerged) results exactly like
/// `execute_in_memory` -- `max_pvalue` filtering happens afterward in
/// `Bootscan.merge_breakpoints`, applied to the aggregate merged regions,
/// not per-triplet, so it is intentionally not a parameter here.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn bootscan_execute_all(
    names: Vec<String>,
    seqs: Vec<Vec<u8>>,
    dists_by_window: Vec<Vec<u8>>,
    num_replicates: usize,
    win_size: usize,
    step_size: usize,
    cutoff: f64,
) -> PyResult<Vec<(String, Vec<String>, usize, usize, f64)>> {
    let n = seqs.len();
    if n < 3 || step_size == 0 {
        return Ok(vec![]);
    }
    let align_len = seqs.iter().map(|s| s.len()).min().unwrap_or(0);
    let windows: Vec<Vec<f32>> = dists_by_window
        .par_iter()
        .map(|bytes| f32_bytes_to_vec(bytes))
        .collect();

    let mut idxs = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                idxs.push((i, j, k));
            }
        }
    }

    let names_ref = &names;
    let seqs_ref = &seqs;
    let windows_ref = &windows;
    let results: Vec<(String, Vec<String>, usize, usize, f64)> = idxs
        .into_par_iter()
        .flat_map_iter(|(i, j, k)| {
            let ab_idx = condensed_pair_index(n, i, j);
            let bc_idx = condensed_pair_index(n, j, k);
            let ac_idx = condensed_pair_index(n, i, k);
            let trio = [i, j, k];
            bootscan_execute_core(
                [&seqs_ref[i], &seqs_ref[j], &seqs_ref[k]],
                windows_ref,
                num_replicates,
                ab_idx,
                bc_idx,
                ac_idx,
                win_size,
                step_size,
                cutoff,
                align_len,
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
    use super::{argmax3, argmin3, condensed_pair_index};

    #[test]
    fn argmin3_returns_first_index_on_ties() {
        assert_eq!(argmin3([1.0, 1.0, 2.0]), 0);
        assert_eq!(argmin3([2.0, 1.0, 1.0]), 1);
        assert_eq!(argmin3([3.0, 2.0, 1.0]), 2);
    }

    #[test]
    fn argmax3_returns_first_index_on_ties() {
        assert_eq!(argmax3([1.0, 1.0, 0.5]), 0);
        assert_eq!(argmax3([0.5, 1.0, 1.0]), 1);
        assert_eq!(argmax3([0.1, 0.2, 0.3]), 2);
    }

    #[test]
    fn condensed_pair_index_matches_scipy_pdist_ordering() {
        // For n=4, pdist order is (0,1),(0,2),(0,3),(1,2),(1,3),(2,3) -> indices 0..5.
        let n = 4;
        assert_eq!(condensed_pair_index(n, 0, 1), 0);
        assert_eq!(condensed_pair_index(n, 0, 2), 1);
        assert_eq!(condensed_pair_index(n, 0, 3), 2);
        assert_eq!(condensed_pair_index(n, 1, 2), 3);
        assert_eq!(condensed_pair_index(n, 1, 3), 4);
        assert_eq!(condensed_pair_index(n, 2, 3), 5);
    }
}
