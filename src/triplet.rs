//! Triplet monomorphic/informative/uninformative site classification.

use pyo3::prelude::*;
use rayon::prelude::*;

/// Serial (non-Rayon) equivalent of `triplet_site_indices`'s `poly_sites`/
/// `info_sites` computation, for use INSIDE an outer Rayon-parallel loop
/// over all `C(n, 3)` triplets (see `rdp_execute_all`/`maxchi_execute_all`/
/// `chimaera_execute_all`). Nesting a second layer of Rayon parallel
/// iterators inside that outer per-triplet loop would spawn 3 parallel
/// iterators over the whole alignment length on every one of the (up to
/// millions of) triplets; for a typical alignment length of a few thousand
/// columns, the fixed per-spawn overhead of nested parallelism outweighs
/// any benefit, so a single sequential pass is used instead -- the outer
/// loop already supplies all the parallelism that matters. `uninfo_sites`
/// is omitted since none of the bulk callers need it (unlike the
/// single-triplet Python `Triplet` object, which keeps it only for
/// `remove_uninformative_sites`'s public return signature).
pub fn triplet_site_indices_serial(
    seq0: &[u8],
    seq1: &[u8],
    seq2: &[u8],
) -> (Vec<usize>, Vec<usize>) {
    let len = seq0.len().min(seq1.len()).min(seq2.len());
    let mut poly_sites = Vec::new();
    let mut info_sites = Vec::new();
    for i in 0..len {
        let (a, b, c) = (seq0[i], seq1[i], seq2[i]);
        if a == b && a == c {
            continue;
        }
        poly_sites.push(i);
        if a == b || a == c || b == c {
            info_sites.push(i);
        }
    }
    (poly_sites, info_sites)
}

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

#[cfg(test)]
mod tests {
    use super::{triplet_site_indices, triplet_site_indices_serial};

    #[test]
    fn serial_matches_parallel_site_indices() {
        let seq0 = b"AAGGCTAN-A";
        let seq1 = b"AAGCCTGN-C";
        let seq2 = b"AGGCATAN-G";
        let (poly, info) = triplet_site_indices_serial(seq0, seq1, seq2);
        let (poly_par, info_par, _uninfo_par) =
            triplet_site_indices(seq0, seq1, seq2).unwrap();
        assert_eq!(poly, poly_par);
        assert_eq!(info, info_par);
    }
}
