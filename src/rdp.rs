//! RDP recombination detection (Martin & Rybicki 2000) execution kernel.

use pyo3::prelude::*;

use crate::common::{
    binomial_logsf, identify_recombinant_idx, pair_identity_at_sites, percent_identity,
};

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
    if win_size == 0 || info_sites.len() <= win_size {
        return Ok(vec![]);
    }

    let ab_id = pair_identity_at_sites(seq0, seq1, &info_sites);
    let bc_id = pair_identity_at_sites(seq1, seq2, &info_sites);
    let ac_id = pair_identity_at_sites(seq0, seq2, &info_sites);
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
        return Ok(vec![]);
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
    let seq_len = seq0.len().min(seq1.len()).min(seq2.len());
    let mut results = vec![];
    for (start, end) in regions {
        if end == 0 || start >= info_sites.len() || end - 1 >= info_sites.len() {
            continue;
        }
        let left = info_sites[start];
        let right = info_sites[end - 1];
        let n = right.saturating_sub(left);
        if n == 0 {
            continue;
        }
        let mut m = 0usize;
        let mut common = 0usize;
        for i in 0..n.min(seq_len) {
            if seq0[i] == seq2[i] || seq1[i] == seq2[i] {
                common += 1;
                if i >= left && i < right {
                    m += 1;
                }
            }
        }
        let p = common as f64 / seq_len as f64;
        if !p.is_finite() || p < 0.0 || p > 1.0 {
            continue;
        }
        let Some(log_sf) = binomial_logsf(m, n, p) else {
            continue;
        };
        let pvalue =
            ((total_triplets as f64).ln() + (seq_len as f64).ln() - (n as f64).ln() + log_sf).exp();
        if pvalue != 0.0 {
            let (rec_idx, parents) = identify_recombinant_idx(seqs, left, right);
            results.push((rec_idx, parents, left, right, pvalue));
        }
    }

    Ok(results)
}
