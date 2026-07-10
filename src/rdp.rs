//! RDP recombination detection (Martin & Rybicki 2000) execution kernel.

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::common::{
    binomial_logsf, identify_recombinant_idx, pair_identity_at_sites, percent_identity,
};
use crate::triplet::triplet_site_indices_serial;

fn region_pvalue(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    left: usize,
    right: usize,
    total_triplets: usize,
) -> Option<f64> {
    let seq_len = seq0.len().min(seq1.len()).min(seq2.len());
    let left = left.min(seq_len);
    let right = right.min(seq_len).max(left);
    let n = right - left;
    if n == 0 || seq_len == 0 {
        return None;
    }

    let common_at = |i: usize| seq0[i] == seq2[i] || seq1[i] == seq2[i];
    let common = (0..seq_len).filter(|&i| common_at(i)).count();
    let m = (left..right).filter(|&i| common_at(i)).count();
    let p = common as f64 / seq_len as f64;
    let log_sf = binomial_logsf(m, n, p)?;
    let correction = total_triplets.max(1) as f64 * seq_len as f64 / n as f64;
    Some((correction.ln() + log_sf).exp().min(1.0))
}

fn rdp_execute_core(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    info_sites: &[usize],
    win_size: usize,
    min_id: f64,
    max_id: f64,
    total_triplets: usize,
) -> Vec<(usize, Vec<usize>, usize, usize, f64)> {
    if win_size == 0 || info_sites.len() <= win_size {
        return vec![];
    }

    let ab_id = pair_identity_at_sites(seq0, seq1, info_sites);
    let bc_id = pair_identity_at_sites(seq1, seq2, info_sites);
    let ac_id = pair_identity_at_sites(seq0, seq2, info_sites);
    let percent_ident = [
        percent_identity(&ab_id),
        percent_identity(&bc_id),
        percent_identity(&ac_id),
    ];
    let min_percent = percent_ident.iter().copied().fold(f64::INFINITY, f64::min);
    let max_percent = percent_ident
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if min_percent <= min_id || max_percent >= max_id {
        return vec![];
    }

    let mut regions = vec![];
    let mut run_start = None;
    for i in 0..(info_sites.len() - win_size) {
        let pid = |identity: &[u8]| {
            identity[i..i + win_size]
                .iter()
                .map(|&x| x as usize)
                .sum::<usize>() as f64
                / win_size as f64
                * 100.0
        };
        let is_region = pid(&ac_id) > pid(&ab_id) || pid(&bc_id) > pid(&ab_id);
        match (run_start, is_region) {
            (None, true) => run_start = Some(i),
            (Some(start), false) => {
                regions.push((start, i));
                run_start = None;
            }
            _ => {}
        }
    }
    if let Some(start) = run_start {
        regions.push((start, info_sites.len() - win_size));
    }

    let seqs = [seq0, seq1, seq2];
    let mut results = vec![];
    for (start, end) in regions {
        if end == 0 || start >= info_sites.len() || end - 1 >= info_sites.len() {
            continue;
        }
        let left = info_sites[start];
        let right = info_sites[end - 1];
        let Some(pvalue) = region_pvalue(seq0, seq1, seq2, left, right, total_triplets) else {
            continue;
        };
        let (rec_idx, parents) = identify_recombinant_idx(seqs, left, right);
        results.push((rec_idx, parents, left, right, pvalue));
    }

    results
}

#[pyfunction]
pub fn rdp_execute(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
    info_sites: Vec<usize>,
    win_size: usize,
    min_id: f64,
    max_id: f64,
    total_triplets: usize,
) -> PyResult<Vec<(usize, Vec<usize>, usize, usize, f64)>> {
    Ok(rdp_execute_core(
        seq0,
        seq1,
        seq2,
        &info_sites,
        win_size,
        min_id,
        max_id,
        total_triplets,
    ))
}

/// Bulk, all-triplets RDP scan: mirrors `RdpMethod.execute`'s per-triplet
/// logic (`rdp_execute_core`, the same function the single-triplet
/// `rdp_execute` pyfunction calls) for every `C(n, 3)` triplet combination
/// in the alignment, parallelized across all of them with Rayon, instead
/// of paying the Python `TripletGenerator`/`Triplet` construction cost
/// (itself an FFI round trip into `triplet_site_indices`) plus a separate
/// `rdp_execute` FFI call, once per triplet, from a Python loop -- see
/// `siscan_scan_all` in src/siscan.rs for the original version of this
/// bulk-call pattern. `max_pvalues` replicates the extra filter
/// `RdpMethod.execute` applies to `rdp_execute`'s raw output
/// (`result[4] <= self.max_pvalues`) since, unlike `maxchi_execute`/
/// `chimaera_execute`, `rdp_execute_core` does not already filter by
/// p-value itself.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn rdp_execute_all(
    names: Vec<String>,
    seqs: Vec<Vec<u8>>,
    win_size: usize,
    min_id: f64,
    max_id: f64,
    max_pvalues: f64,
) -> PyResult<Vec<(String, Vec<String>, usize, usize, f64)>> {
    let n = seqs.len();
    if n < 3 {
        return Ok(vec![]);
    }
    let total_triplets = n * (n - 1) * (n - 2) / 6;

    let mut idxs = Vec::with_capacity(total_triplets);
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
            let (_, info_sites) = triplet_site_indices_serial(
                &seqs_ref[i],
                &seqs_ref[j],
                &seqs_ref[k],
            );
            let trio = [i, j, k];
            rdp_execute_core(
                &seqs_ref[i],
                &seqs_ref[j],
                &seqs_ref[k],
                &info_sites,
                win_size,
                min_id,
                max_id,
                total_triplets,
            )
            .into_iter()
            .filter(move |&(_, _, _, _, pvalue)| pvalue <= max_pvalues)
            .map(move |(rec_idx, parent_idxs, left, right, pvalue)| {
                (
                    names_ref[trio[rec_idx]].clone(),
                    parent_idxs
                        .iter()
                        .map(|&p| names_ref[trio[p]].clone())
                        .collect(),
                    left,
                    right,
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
    use super::region_pvalue;

    #[test]
    fn region_pvalue_uses_called_region_and_full_background() {
        // Whole-alignment common-match prevalence is 4/10, while every
        // position in the called [6,10) interval is common. The exact tail
        // is 0.4^4 and the multiplicity factor is 10*10/4, yielding 0.64.
        let p = region_pvalue(b"AAAAAAAAAA", b"CCCCCCCCCC", b"GGGGGGAAAA", 6, 10, 10)
            .unwrap();
        assert!((p - 0.64).abs() < 1e-12, "got {p}");
    }

    #[test]
    fn region_pvalue_is_a_probability() {
        let p = region_pvalue(b"AAAAAAAAAA", b"CCCCCCCCCC", b"AAAAAAAAAA", 1, 2, 100)
            .unwrap();
        assert!((0.0..=1.0).contains(&p), "got {p}");
    }
}
