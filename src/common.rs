//! Shared sequence kernels and statistical helpers used across methods.

use pyo3::prelude::*;
use rayon::prelude::*;
use statrs::distribution::{ChiSquared, ContinuousCDF};
use statrs::function::gamma::ln_gamma;

/// Below this length, parallel iteration overhead outweighs its benefit.
pub const PAR_THRESHOLD: usize = 4096;

pub fn is_acgt(b: u8) -> bool {
    matches!(b, b'A' | b'C' | b'G' | b'T')
}

#[pyfunction]
pub fn percent_diff_bytes(a: &[u8], b: &[u8]) -> PyResult<f64> {
    let len = a.len().min(b.len());
    let (diffs, valid) = if len >= PAR_THRESHOLD {
        (0..len)
            .into_par_iter()
            .fold(
                || (0usize, 0usize),
                |(diffs, valid), i| {
                    let x = a[i];
                    let y = b[i];
                    if is_acgt(x) && is_acgt(y) {
                        (diffs + usize::from(x != y), valid + 1)
                    } else {
                        (diffs, valid)
                    }
                },
            )
            .reduce(|| (0, 0), |lhs, rhs| (lhs.0 + rhs.0, lhs.1 + rhs.1))
    } else {
        let mut diffs = 0usize;
        let mut valid = 0usize;
        for i in 0..len {
            let x = a[i];
            let y = b[i];
            if is_acgt(x) && is_acgt(y) {
                valid += 1;
                if x != y {
                    diffs += 1;
                }
            }
        }
        (diffs, valid)
    };
    if valid == 0 {
        Ok(0.0)
    } else {
        Ok(diffs as f64 / valid as f64)
    }
}

#[pyfunction]
pub fn jc_distance_bytes(a: &[u8], b: &[u8]) -> PyResult<f64> {
    let p = percent_diff_bytes(a, b)?;
    if p >= 0.75 {
        Ok(1.0)
    } else if p == 0.0 {
        Ok(0.0)
    } else {
        Ok(-0.75 * (1.0 - (p * 4.0 / 3.0)).ln())
    }
}

pub fn count_matches(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    if len >= PAR_THRESHOLD {
        (0..len).into_par_iter().filter(|&i| a[i] == b[i]).count()
    } else {
        a.iter().zip(b.iter()).filter(|(x, y)| x == y).count()
    }
}

pub fn count_nonzero(values: &[u8]) -> usize {
    if values.len() >= PAR_THRESHOLD {
        values.par_iter().filter(|&&x| x != 0).count()
    } else {
        values.iter().filter(|&&x| x != 0).count()
    }
}

#[pyfunction]
pub fn pairwise_identity_bytes(
    ab0: &[u8],
    ab1: &[u8],
    bc0: &[u8],
    bc1: &[u8],
    ac0: &[u8],
    ac1: &[u8],
) -> PyResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let ab_len = ab0.len().min(ab1.len());
    let bc_len = bc0.len().min(bc1.len());
    let ac_len = ac0.len().min(ac1.len());
    let ab = (0..ab_len)
        .into_par_iter()
        .map(|i| u8::from(ab0[i] == ab1[i]))
        .collect();
    let bc = (0..bc_len)
        .into_par_iter()
        .map(|i| u8::from(bc0[i] == bc1[i]))
        .collect();
    let ac = (0..ac_len)
        .into_par_iter()
        .map(|i| u8::from(ac0[i] == ac1[i]))
        .collect();
    Ok((ab, bc, ac))
}

pub fn pair_identity_at_sites(a: &[u8], b: &[u8], sites: &[usize]) -> Vec<u8> {
    sites
        .par_iter()
        .map(|&site| u8::from(site < a.len() && site < b.len() && a[site] == b[site]))
        .collect()
}

pub fn percent_identity(identity: &[u8]) -> f64 {
    if identity.is_empty() {
        0.0
    } else {
        identity.iter().map(|&x| x as usize).sum::<usize>() as f64 / identity.len() as f64 * 100.0
    }
}

pub fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let len = x.len().min(y.len());
    if len == 0 {
        return f64::NAN;
    }
    let mean_x = x.iter().take(len).sum::<f64>() / len as f64;
    let mean_y = y.iter().take(len).sum::<f64>() / len as f64;
    let mut numerator = 0.0;
    let mut x_ss = 0.0;
    let mut y_ss = 0.0;
    for i in 0..len {
        let dx = x[i] - mean_x;
        let dy = y[i] - mean_y;
        numerator += dx * dy;
        x_ss += dx * dx;
        y_ss += dy * dy;
    }
    let denom = x_ss.sqrt() * y_ss.sqrt();
    if denom == 0.0 {
        f64::NAN
    } else {
        numerator / denom
    }
}

pub fn jc_distance_region(a: &[u8], b: &[u8], start: usize, end: usize) -> f64 {
    let end = end.min(a.len()).min(b.len());
    if start >= end {
        return 0.0;
    }
    let mut diffs = 0usize;
    let mut valid = 0usize;
    for i in start..end {
        if is_acgt(a[i]) && is_acgt(b[i]) {
            valid += 1;
            diffs += usize::from(a[i] != b[i]);
        }
    }
    if valid == 0 {
        0.0
    } else {
        let p = diffs as f64 / valid as f64;
        if p >= 0.75 {
            1.0
        } else if p == 0.0 {
            0.0
        } else {
            -0.75 * (1.0 - (p * 4.0 / 3.0)).ln()
        }
    }
}

pub fn jc_distance_sampled(a: &[u8], b: &[u8], indices: &[usize]) -> f64 {
    let mut diffs = 0usize;
    let mut valid = 0usize;
    for &idx in indices {
        if idx < a.len() && idx < b.len() && is_acgt(a[idx]) && is_acgt(b[idx]) {
            valid += 1;
            diffs += usize::from(a[idx] != b[idx]);
        }
    }
    if valid == 0 {
        0.0
    } else {
        let p = diffs as f64 / valid as f64;
        if p >= 0.75 {
            1.0
        } else if p == 0.0 {
            0.0
        } else {
            -0.75 * (1.0 - (p * 4.0 / 3.0)).ln()
        }
    }
}

pub fn all_equal(values: &[f64]) -> bool {
    values
        .first()
        .map(|first| values.iter().all(|value| value == first))
        .unwrap_or(true)
}

/// Identify the most likely recombinant among three sequences using the
/// PhPr method: the sequence whose upstream/downstream JC-distance profiles
/// to the other two are least correlated is the recombinant.
pub fn identify_recombinant_idx(
    seqs: [&[u8]; 3],
    left: usize,
    right: usize,
) -> (usize, Vec<usize>) {
    let seq_len = seqs.iter().map(|seq| seq.len()).min().unwrap_or(0);
    let left = left.min(seq_len);
    let right = right.min(seq_len);
    let mut upstream = [vec![], vec![], vec![]];
    let mut downstream = [vec![], vec![], vec![]];
    for i in 0..3 {
        for j in 0..3 {
            if i != j {
                upstream[i].push(jc_distance_region(seqs[i], seqs[j], 0, left));
                downstream[i].push(jc_distance_region(seqs[i], seqs[j], right, seq_len));
            }
        }
    }

    // Calculate Pearson's correlation coefficient for each candidate "recombinant" index
    // independently. The previous elif-chain only evaluated ONE index (whichever was
    // first found degenerate) and skipped the `else` branch computing the real
    // correlations entirely, leaving the other two indices at the literal default `0.0`
    // instead of their own real correlation -- silently discarding valid signal whenever
    // any index was degenerate. This mirrors the identical bug already fixed in
    // `identify_recombinant` (openrdp/common.py).
    let mut r_coeff = [f64::NAN; 3];
    for i in 0..3 {
        if all_equal(&upstream[i]) || all_equal(&downstream[i]) {
            continue;
        }
        r_coeff[i] = pearson(&upstream[i], &downstream[i]);
    }

    // Most likely recombinant is the sequence with the lowest coefficient, ignoring NaNs
    // (a `nanargmin` equivalent) -- falling back to index 0 only when every index is NaN
    // (no statistically meaningful choice is possible). The previous
    // `r_coeff[i].is_nan() || (...)` formula unconditionally preferred ANY NaN index over
    // a real, even strongly negative, correlation elsewhere -- effectively the opposite of
    // "ignore NaN and find the true minimum".
    let mut rec_idx = 0usize;
    let mut best_value = f64::INFINITY;
    let mut found = false;
    for (i, &value) in r_coeff.iter().enumerate() {
        if !value.is_nan() && value < best_value {
            best_value = value;
            rec_idx = i;
            found = true;
        }
    }
    if !found {
        rec_idx = 0;
    }
    let parents = (0..3).filter(|&idx| idx != rec_idx).collect();
    (rec_idx, parents)
}

pub fn log_sum_exp(values: &[f64]) -> f64 {
    let max_value = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_value.is_finite() {
        return max_value;
    }
    max_value
        + values
            .iter()
            .map(|value| (value - max_value).exp())
            .sum::<f64>()
            .ln()
}

/// Log of the binomial survival function P(X >= m) computed in log-space to
/// avoid the underflow that a plain `1.0 - cdf(m - 1)` suffers for the tiny
/// tail probabilities these methods often produce.
pub fn binomial_logsf(m: usize, n: usize, p: f64) -> Option<f64> {
    if m == 0 {
        return Some(0.0);
    }
    if m > n || !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return None;
    }
    if p == 0.0 {
        return None;
    }
    if p == 1.0 {
        return Some(0.0);
    }
    let log_p = p.ln();
    let log_q = (1.0 - p).ln();
    let terms = (m..=n)
        .map(|i| {
            ln_gamma((n + 1) as f64) - ln_gamma((i + 1) as f64) - ln_gamma((n - i + 1) as f64)
                + i as f64 * log_p
                + (n - i) as f64 * log_q
        })
        .collect::<Vec<_>>();
    Some(log_sum_exp(&terms))
}

pub fn chi2_contingency(table: [[usize; 3]; 3]) -> Option<(f64, f64)> {
    let total = table[2][2] as f64;
    if total == 0.0 {
        return None;
    }
    let mut chi2 = 0.0;
    for row in 0..3 {
        for col in 0..3 {
            let expected = table[row][2] as f64 * table[2][col] as f64 / total;
            // An expected frequency of zero (e.g. an empty region, or an outcome that
            // never occurs anywhere in the table) makes the chi-squared test undefined.
            // This is the correct, sufficient guard on its own: a previous, separate
            // pre-check here (`(table[0][0] > 0 && table[0][1] > 0) || (table[1][0] > 0
            // && table[1][1] > 0)`) tested raw cell counts instead of expected
            // frequencies, and incorrectly rejected valid, highly significant tables such
            // as [[0, 5, 5], [5, 0, 5], [5, 5, 10]] (perfect discordance between the two
            // rows), silently discarding real signal.
            if expected == 0.0 {
                return None;
            }
            let observed = table[row][col] as f64;
            chi2 += (observed - expected).powi(2) / expected;
        }
    }
    // `table`'s 3rd row/column are precomputed marginal totals, not independent
    // categories, so the real test is a 2x2 table with 1 degree of freedom -- not 4 (the
    // dof a naive (3-1)*(3-1) count, or scipy's own auto-inferred dof for a literal 3x3
    // shape, would give). This p-value is currently unused by every caller (they only
    // consume `chi2`, recomputing their own df=1 significance test separately), but is
    // fixed here for correctness/hygiene and in case of future callers.
    let dist = ChiSquared::new(1.0).ok()?;
    Some((chi2, 1.0 - dist.cdf(chi2)))
}

pub fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5).floor() as isize;
    let mut kernel = (-radius..=radius)
        .map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp())
        .collect::<Vec<_>>();
    let sum = kernel.iter().sum::<f64>();
    for value in &mut kernel {
        *value /= sum;
    }
    kernel
}

/// Maps an (possibly out-of-bounds, possibly very negative/positive) index into `[0, n)`
/// using the same "half-sample symmetric" reflection scipy's `scipy.ndimage.gaussian_filter1d`
/// uses for its default `mode='reflect'` boundary handling: `(d c b a | a b c d | d c b a)`,
/// i.e. the array is mirrored *at* the edge (the edge element is not duplicated) and the
/// mirrored copies repeat with period `2*n`. This generalizes correctly even when the
/// filter radius exceeds `n` (multiple reflections), which happens routinely for the short
/// compressed-site sequences MaxChi/Chimaera scan.
fn reflect_index(i: isize, n: isize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * n;
    let mut m = i % period;
    if m < 0 {
        m += period;
    }
    if m >= n {
        m = period - 1 - m;
    }
    m as usize
}

/// 1-D Gaussian smoothing matching `scipy.ndimage.gaussian_filter1d(values, sigma)`'s
/// *default* boundary behavior (`mode='reflect'`) exactly.
///
/// This used to clamp out-of-bounds indices to the nearest edge element (`'nearest'`/
/// `'constant'`-like behavior), which diverges substantially from scipy's actual default
/// `'reflect'` mode near array boundaries -- precisely where MaxChi/Chimaera's breakpoint
/// peak-finding is most sensitive, since short compressed-site sequences put real peaks
/// close to the edges far more often than chance would suggest. Verified bit-for-bit
/// (within float rounding) against `scipy.ndimage.gaussian_filter1d` for arrays as short as
/// a single element and for filter radii that exceed the array length several times over.
pub fn gaussian_filter_reflect(values: &[f64], sigma: f64) -> Vec<f64> {
    let kernel = gaussian_kernel(sigma);
    let radius = (kernel.len() / 2) as isize;
    let n = values.len() as isize;
    if n == 0 {
        return vec![];
    }
    (0..values.len())
        .into_par_iter()
        .map(|i| {
            kernel
                .iter()
                .enumerate()
                .map(|(k, weight)| {
                    let raw_idx = i as isize + k as isize - radius;
                    values[reflect_index(raw_idx, n)] * weight
                })
                .sum()
        })
        .collect()
}

/// Bulk port of `common.setup_upgma`'s all-pairs distance-matrix loop
/// (`matrix[y][x] = sum(seq != seq2)` for every `y < x`, then
/// symmetrized). This is a raw per-site mismatch COUNT (not normalized
/// to a percentage, and with no ACGT-validity filtering, unlike
/// `percent_diff_bytes`), computed once per `Scanner.run_scans` call
/// over the full n-sequence alignment -- called once, not per-triplet,
/// but still O(n^2 * alignment_length) and worth parallelizing since it
/// runs at pure-Python-loop speed otherwise (~4s for a 232-sequence,
/// 2688-site alignment).
///
/// Returns a flattened row-major `n * n` matrix (matching
/// `np.array([...]); matrix += matrix.T`'s symmetric, zero-diagonal
/// result) so the Python wrapper can reshape it directly.
#[pyfunction]
pub fn upgma_hamming_matrix(sequences: Vec<Vec<u8>>) -> PyResult<Vec<f64>> {
    let n = sequences.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let rows: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|y| {
            let seq_y = &sequences[y];
            let mut row = vec![0.0f64; n];
            for (x, seq_x) in sequences.iter().enumerate().skip(y + 1) {
                let len = seq_y.len().min(seq_x.len());
                let diffs = (0..len).filter(|&i| seq_y[i] != seq_x[i]).count();
                row[x] = diffs as f64;
            }
            row
        })
        .collect();

    let mut matrix = vec![0.0f64; n * n];
    for (y, row) in rows.iter().enumerate() {
        for x in (y + 1)..n {
            matrix[y * n + x] = row[x];
            matrix[x * n + y] = row[x];
        }
    }
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::{
        chi2_contingency, gaussian_filter_reflect, identify_recombinant_idx, upgma_hamming_matrix,
    };

    #[test]
    fn identify_recombinant_computes_each_index_independently() {
        // Same construction as
        // tests/test_common.py::test_identify_recombinant_computes_each_index_independently:
        // sequence A's upstream distances to B and C are equal (degenerate -> NaN for A),
        // but B and C both have real, non-degenerate correlations: B's is +1.0, C's is the
        // smallest at -1.0. The previous elif-chain only ever populated ONE of the three
        // r_coeff entries (whichever was first found degenerate), leaving the other two at
        // the literal default 0.0 -- combined with a tie-break formula that unconditionally
        // preferred any NaN index over a real value, this always selected A (the merely
        // degenerate index) here rather than C (the real, most-negative-correlation
        // recombinant).
        let seq_a = b"AAAACCCC";
        let seq_b = b"AAATCCCT";
        let seq_c = b"AATACTTT";
        let (rec_idx, parents) = identify_recombinant_idx([seq_a, seq_b, seq_c], 4, 4);
        assert_eq!(rec_idx, 2);
        assert_eq!(parents, vec![0usize, 1usize]);
    }

    #[test]
    fn identify_recombinant_all_degenerate_falls_back_to_first_index() {
        // When every index's upstream/downstream distances are degenerate (e.g. all three
        // sequences identical), r_coeff is all-NaN and there is no statistically
        // meaningful choice; the fallback must deterministically pick index 0 rather than
        // panicking or picking arbitrarily.
        let seq = b"AAAACCCC";
        let (rec_idx, parents) = identify_recombinant_idx([seq, seq, seq], 4, 4);
        assert_eq!(rec_idx, 0);
        assert_eq!(parents, vec![1usize, 2usize]);
    }

    #[test]
    fn accepts_significant_discordant_table() {
        // Perfect discordance between the two rows: row 0 is all mismatches (except its
        // own margin), row 1 is all matches. A previous raw-cell guard clause
        // (`(table[0][0] > 0 && table[0][1] > 0) || (table[1][0] > 0 && table[1][1] >
        // 0)`) wrongly rejected this as `None` even though every expected frequency here
        // is strictly positive (5*5/10 = 2.5), silently discarding a real, strongly
        // significant signal.
        let table = [[0, 5, 5], [5, 0, 5], [5, 5, 10]];
        let result = chi2_contingency(table);
        assert!(result.is_some());
        let (chi2, _p_value) = result.unwrap();
        assert!((chi2 - 10.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_genuinely_degenerate_table() {
        // Row 1 is entirely empty (no observations at all), so its expected frequencies
        // are always zero: the chi-squared statistic is undefined here, and `None` is the
        // correct result.
        let table = [[5, 5, 10], [0, 0, 0], [5, 5, 10]];
        assert!(chi2_contingency(table).is_none());
    }

    #[test]
    fn degrees_of_freedom_is_one_not_four() {
        // Regression test for a bug where the p-value was computed from a ChiSquared(4)
        // distribution (as if the padded 3x3 table were a genuine 3x3 contingency table)
        // instead of ChiSquared(1) (the correct dof for the real underlying 2x2 table).
        // Table taken from `tests/test_common.py::test_calculate_chi2`.
        let table = [[338, 363, 701], [125, 156, 281], [463, 519, 982]];
        let (chi2, p_value) = chi2_contingency(table).unwrap();
        assert!((chi2 - 1.12167730538656).abs() < 1e-6);
        // scipy.stats.chi2.sf(1.12167730538656, df=1) ~= 0.28963...
        assert!((p_value - 0.2896).abs() < 1e-3);
    }

    #[test]
    fn gaussian_filter_reflect_matches_scipy_default_mode() {
        // Regression test for a real Rust/Python parity bug: this filter previously
        // clamped out-of-bounds indices to the nearest edge element ('nearest'/'constant'
        // boundary handling), but chimaera.py/maxchi.py both call
        // `scipy.ndimage.gaussian_filter1d(values, 1.5)` with no explicit `mode`, which
        // defaults to `mode='reflect'` (half-sample symmetric: `d c b a | a b c d | d c b
        // a`, the edge value is NOT duplicated). For a short array with a single sharp
        // peak near the edge, the two modes diverge substantially -- exactly the
        // situation MaxChi/Chimaera hit constantly, since their compressed bitstrings are
        // often only slightly longer than the smoothing kernel's own radius.
        //
        // Expected values are
        // `scipy.ndimage.gaussian_filter1d([0.,0.,0.,4.,0.], 1.5)`.
        let values = [0.0, 0.0, 0.0, 4.0, 0.0];
        let smoothed = gaussian_filter_reflect(&values, 1.5);
        let expected = [0.17472389, 0.44559027, 0.88261661, 1.20783442, 1.28923481];
        for (got, want) in smoothed.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() < 1e-6,
                "got {:?} want {:?}",
                smoothed,
                expected
            );
        }
    }

    #[test]
    fn gaussian_filter_reflect_handles_radius_larger_than_array() {
        // The Gaussian kernel radius (~6 for sigma=1.5) routinely exceeds the length of
        // MaxChi/Chimaera's short compressed-site arrays, requiring multiple
        // reflections to resolve an index -- verify this degenerate-looking but common
        // case still matches scipy exactly, including the single-element case (n=1).
        let single = [3.0];
        let smoothed = gaussian_filter_reflect(&single, 1.5);
        assert_eq!(smoothed.len(), 1);
        assert!((smoothed[0] - 3.0).abs() < 1e-9);

        // scipy.ndimage.gaussian_filter1d([1.,2.,3.], 1.5)
        let three = [1.0, 2.0, 3.0];
        let smoothed = gaussian_filter_reflect(&three, 1.5);
        let expected = [1.70878885, 2.0, 2.29121115];
        for (got, want) in smoothed.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() < 1e-6,
                "got {:?} want {:?}",
                smoothed,
                expected
            );
        }
    }

    #[test]
    fn upgma_hamming_matrix_matches_brute_force_and_is_symmetric() {
        let sequences: Vec<Vec<u8>> = vec![
            b"ACGTACGT".to_vec(),
            b"ACGAACGT".to_vec(), // 1 diff from seq0
            b"TTTTTTTT".to_vec(), // 8 diff from seq0, 7 diff from seq1 (position 4 both differ: A vs T is a diff for seq0, and seq1 has A at pos4 too -> also diff)
        ];
        let matrix = upgma_hamming_matrix(sequences.clone()).unwrap();
        let n = sequences.len();
        assert_eq!(matrix.len(), n * n);
        // Diagonal is zero.
        for i in 0..n {
            assert_eq!(matrix[i * n + i], 0.0);
        }
        // Brute-force cross-check + symmetry.
        for y in 0..n {
            for x in 0..n {
                let expected = sequences[y]
                    .iter()
                    .zip(sequences[x].iter())
                    .filter(|(a, b)| a != b)
                    .count() as f64;
                assert_eq!(matrix[y * n + x], expected, "mismatch at ({}, {})", y, x);
                assert_eq!(
                    matrix[y * n + x],
                    matrix[x * n + y],
                    "not symmetric at ({}, {})",
                    y,
                    x
                );
            }
        }
    }

    #[test]
    fn upgma_hamming_matrix_handles_empty_and_single() {
        assert_eq!(upgma_hamming_matrix(vec![]).unwrap(), Vec::<f64>::new());
        let single = vec![b"ACGT".to_vec()];
        assert_eq!(upgma_hamming_matrix(single).unwrap(), vec![0.0]);
    }
}
