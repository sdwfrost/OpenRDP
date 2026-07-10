//! Bootscan (Salminen et al. 1995 / RDP5 RECSCAN) bootstrap distance kernels.

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::common::jc_distance_sampled;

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
