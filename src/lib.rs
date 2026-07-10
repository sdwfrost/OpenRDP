//! PyO3 extension module entry point. Each recombination-detection method's
//! Rust kernels live in their own module; this file only wires them into the
//! `_rust` Python module.

#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::useless_conversion
)]

use pyo3::prelude::*;

mod bootscan;
mod chimaera;
mod common;
mod geneconv;
mod maxchi;
mod merge;
mod pyrandom;
mod rdp;
mod siscan;
mod threeseq;
mod triplet;

#[pyfunction]
fn rayon_num_threads() -> PyResult<usize> {
    Ok(rayon::current_num_threads())
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(common::percent_diff_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(common::jc_distance_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(common::pairwise_identity_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(common::upgma_hamming_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(maxchi::maxchi_table, m)?)?;
    m.add_function(wrap_pyfunction!(maxchi::maxchi_execute, m)?)?;
    m.add_function(wrap_pyfunction!(maxchi::maxchi_execute_all, m)?)?;
    m.add_function(wrap_pyfunction!(chimaera::chimaera_table, m)?)?;
    m.add_function(wrap_pyfunction!(chimaera::chimaera_execute, m)?)?;
    m.add_function(wrap_pyfunction!(chimaera::chimaera_execute_all, m)?)?;
    m.add_function(wrap_pyfunction!(rdp::rdp_execute, m)?)?;
    m.add_function(wrap_pyfunction!(rdp::rdp_execute_all, m)?)?;
    m.add_function(wrap_pyfunction!(siscan::siscan_count_patterns, m)?)?;
    m.add_function(wrap_pyfunction!(siscan::siscan_shuffle_zscore, m)?)?;
    m.add_function(wrap_pyfunction!(siscan::siscan_window_zscores, m)?)?;
    m.add_function(wrap_pyfunction!(siscan::siscan_scan_all, m)?)?;
    m.add_function(wrap_pyfunction!(bootscan::bootscan_distances, m)?)?;
    m.add_function(wrap_pyfunction!(bootscan::bootscan_distance_replicates, m)?)?;
    m.add_function(wrap_pyfunction!(bootscan::bootscan_execute_all, m)?)?;
    m.add_function(wrap_pyfunction!(triplet::triplet_site_indices, m)?)?;
    m.add_function(wrap_pyfunction!(merge::merge_breakpoints_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(geneconv::geneconv_scan, m)?)?;
    m.add_function(wrap_pyfunction!(threeseq::threeseq_scan, m)?)?;
    m.add_function(wrap_pyfunction!(threeseq::threeseq_hgrw_exact_tail, m)?)?;
    m.add_function(wrap_pyfunction!(rayon_num_threads, m)?)?;
    Ok(())
}
