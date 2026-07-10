//! Generic numeric breakpoint interval merging shared by internal methods.

use pyo3::prelude::*;
use std::collections::BTreeMap;

type ResultTuple = (String, Vec<String>, usize, usize, f64);

#[pyfunction]
pub fn merge_breakpoints_numeric(raw_results: Vec<ResultTuple>) -> PyResult<Vec<ResultTuple>> {
    let mut grouped: BTreeMap<(String, Vec<String>), Vec<(usize, usize, f64)>> = BTreeMap::new();
    let mut sorted = raw_results;
    sorted.sort_by(|a, b| {
        (&a.0, &a.1, a.2, a.3)
            .partial_cmp(&(&b.0, &b.1, b.2, b.3))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    for (rec_name, mut parents, start, end, pvalue) in sorted {
        parents.sort();
        grouped
            .entry((rec_name, parents))
            .or_default()
            .push((start, end, pvalue));
    }

    let mut merged_results = vec![];
    for ((rec_name, parents), mut regions) in grouped {
        regions.sort_by_key(|region| (region.0, region.1));
        let mut merged_regions: Vec<(usize, usize, f64)> = vec![];
        for (start, end, pvalue) in regions {
            if let Some(last) = merged_regions.last_mut() {
                if start <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            merged_regions.push((start, end, pvalue));
        }
        for (start, end, pvalue) in merged_regions {
            merged_results.push((rec_name.clone(), parents.clone(), start, end, pvalue));
        }
    }
    Ok(merged_results)
}
