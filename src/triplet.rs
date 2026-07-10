//! Triplet monomorphic/informative/uninformative site classification.

use pyo3::prelude::*;
use rayon::prelude::*;

#[pyfunction]
pub fn triplet_site_indices(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
) -> PyResult<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let len = seq0.len().min(seq1.len()).min(seq2.len());
    let poly_sites = (0..len)
        .into_par_iter()
        .filter(|&i| !(seq0[i] == seq1[i] && seq0[i] == seq2[i]))
        .collect();
    let info_sites = (0..len)
        .into_par_iter()
        .filter(|&i| {
            !(seq0[i] == seq1[i] && seq0[i] == seq2[i])
                && (seq0[i] == seq1[i] || seq0[i] == seq2[i] || seq1[i] == seq2[i])
        })
        .collect();
    let uninfo_sites = (0..len)
        .into_par_iter()
        .filter(|&i| {
            (seq0[i] == seq1[i] && seq0[i] == seq2[i])
                || (seq0[i] != seq1[i] && seq0[i] != seq2[i] && seq1[i] != seq2[i])
        })
        .collect();
    Ok((poly_sites, info_sites, uninfo_sites))
}
