//! Clean-room 3Seq-style triplet scan (Lam/Ratmann/Boni 2018), ported from
//! `openrdp/threeseq.py`. Kept in exact algorithmic lockstep with that module
//! (including its `EXACT_THRESHOLD`, large-sample fallback formula, and
//! Dunn-Sidak correction) so the Rust and Python paths produce identical
//! results; see `tests/test_three_seq.py`'s Rust/Python parity test.
//!
//! The implementation was independently validated against published 3Seq
//! behavior and the regression cases in `tests/test_three_seq.py`.

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::common::is_acgt;

/// Threshold (in m+n) below which we use the exact hypergeometric-walk
/// probability DP instead of the empirically-calibrated large-sample
/// approximation (see `large_n_tail_approx`).
///
/// Both the Rust implementation and the NumPy-vectorized Python fallback use
/// the same numerically stable drop-state probability DP through this limit.
/// Benchmarked on this machine (release build): m=811,n=343 (the real
/// CRF_07_test.fasta 07_BC/B/C triplet) takes ~190ms; m=n=1500 takes ~2.7s;
/// m=n=2000 takes ~6.1s; m=n=3000 takes ~21s (or ~2.9-4.3s for the more
/// typical, less extreme m:n splits at that same total, e.g. 2100/900 or
/// 1800/1200). 3000 was chosen as a practical balance that comfortably
/// covers realistic HIV/influenza-length alignments (informative-site
/// counts in the hundreds to low thousands) while keeping worst-case
/// per-triplet cost in the tens of seconds only for the most extreme
/// imbalanced cases; the whole scan is parallelized with Rayon across all
/// candidate triplets, further amortizing this cost.
///
/// Black-box note: real `3seq.macOS` itself only computes p-values exactly
/// up to ITS OWN table bounds (400 or 700, depending on which `-ptable` is
/// used) and falls back to its own Hogan-Siegmund approximation beyond that
/// -- confirmed via the `HS?` column in the real binary's own `.3s.rec.csv`
/// output, which was `1` (approximated) for the real 811/343/37 triplet.
/// So this Rust port, in the 250 < m+n <= 3000 range, is now *more* exact
/// than the real 3seq binary itself for the same input.
pub const EXACT_THRESHOLD: usize = 3000;

/// Build the +1/-1 informative-site walk for a candidate recombinant against
/// two potential parents. Only sites where all three sequences have an
/// unambiguous A/C/G/T base are considered (gap/ambiguity characters are
/// excluded); see `openrdp/threeseq.py::informative_walk` for the black-box
/// verification that established this.
pub fn informative_walk(
    candidate: &[u8],
    parent_p: &[u8],
    parent_q: &[u8],
) -> (Vec<i8>, Vec<usize>) {
    let len = candidate.len().min(parent_p.len()).min(parent_q.len());
    let mut steps = Vec::new();
    let mut positions = Vec::new();
    for pos in 0..len {
        let c = candidate[pos];
        let p = parent_p[pos];
        let q = parent_q[pos];
        if !is_acgt(c) || !is_acgt(p) || !is_acgt(q) {
            continue;
        }
        if c == p && c != q {
            steps.push(1i8);
            positions.push(pos + 1);
        } else if c == q && c != p {
            steps.push(-1i8);
            positions.push(pos + 1);
        }
    }
    (steps, positions)
}

/// Maximum descent (running-max minus current height) of the walk, along
/// with the step indices (1-based, inclusive) spanning the descent.
pub fn max_descent(steps: &[i8]) -> (i64, usize, usize) {
    let mut height: i64 = 0;
    let mut max_height: i64 = 0;
    let mut max_index: usize = 0;
    let mut best = (0i64, 0usize, 0usize);
    for (index0, &step) in steps.iter().enumerate() {
        let index = index0 + 1;
        height += step as i64;
        let drop = max_height - height;
        if drop > best.0 {
            best = (drop, max_index, index - 1);
        }
        if height > max_height {
            max_height = height;
            max_index = index;
        }
    }
    best
}

/// Exact tail probability P(max drawdown >= k) for a uniformly-random
/// arrangement of m up-steps and n down-steps, computed via a
/// hypergeometric-sampling-without-replacement DP (avoids big-integer
/// arithmetic: transition probabilities are exact rationals of remaining
/// up/down counts, equivalent to the combinatorial count/total ratio).
///
/// # State-space reduction: (up, max_height) -> (up, drop)
///
/// A naive formulation tracks state `(up-steps-so-far, running max height)`,
/// giving an `O(m)`-sized second dimension (`max_height` ranges `0..=up`) and
/// thus `O((m+n) * m^2)` total work (this was this function's original
/// implementation; see git history / `hgrw_exact_tail_reference` in the test
/// module below for the literal old code, kept there only as a
/// cross-validation oracle).
///
/// Instead, this tracks `(up-steps-so-far, drop)`, where
/// `drop = max_height - height` is the current *drawdown* from the running
/// max. This is mathematically equivalent but the `drop` dimension only
/// needs to range over `0..k` -- once `drop >= k` the path has *exceeded*
/// the threshold and is moved into the `exceeded` accumulator instead of
/// being tracked further -- rather than `0..=up` (which can be as large as
/// `m`). Since real recombination signals are typically a small localized
/// deviation (`k` in the tens) against alignments with hundreds to
/// thousands of informative sites (`m`, `n`), `k` is very frequently
/// `<< m`, so this cuts total work from `O((m+n) * m^2)` to
/// `O((m+n) * m * k)` -- e.g. a ~22x reduction for the real
/// `CRF_07_test.fasta` 07_BC/B/C triplet (m=811, n=343, k=37, so
/// `m/k ~= 22`).
///
/// The state transition follows directly from how `max_height`/`height`
/// evolve (proved by direct case analysis, and cross-checked numerically
/// against the original `(up, max_height)` formulation on hundreds of
/// random `(m, n, k)` triples -- see
/// `drop_based_dp_matches_naive_max_height_dp` below):
/// - **Up-step**: `new_height = height + 1`. If `drop == 0` (i.e.
///   `height == max_height`), the walk sets a new running max, so
///   `new_drop = 0`. Otherwise the max is unchanged and the walk gets
///   closer to it, so `new_drop = drop - 1`. Both cases are exactly
///   `new_drop = max(drop - 1, 0)`.
/// - **Down-step**: `new_height = height - 1`, strictly further from the
///   (unchanged) running max, so `new_drop = drop + 1`. If this reaches
///   `k`, the threshold is exceeded for the first time along this path
///   (mirrors the original's `(max_height as i64) - new_height < k` check).
///
/// This mirrors `ThreeSeq._hgrw_avoiding_count` in `openrdp/threeseq.py`
/// (verified there to reproduce 3seq's own exact table value at m=32, n=84,
/// k=71), but replaces its recursive arbitrary-precision-integer count with
/// an iterative floating-point probability DP, avoiding the need for a
/// bignum crate.
fn hgrw_exact_tail(m: usize, n: usize, k: i64) -> f64 {
    if k <= 0 {
        return 1.0;
    }
    if m == 0 || n == 0 {
        return 1.0;
    }
    let total_steps = m + n;
    // `drop` ranges over 0..k (drop == k or beyond means "exceeded", and is
    // no longer tracked in `dp`, only in `exceeded`).
    let width = k as usize;
    let mut dp = vec![0.0f64; (m + 1) * width];
    // `next` is allocated once and reused (ping-pong with `dp`) across all
    // `total_steps` iterations below, rather than a fresh `vec![]` per
    // iteration. For large (m, k) real-dataset triplets (informative sites
    // in the thousands, drawdown in the hundreds) this avoids up to
    // `total_steps` separate multi-megabyte heap allocations/frees for a
    // SINGLE DP call -- measured to help substantially since allocations of
    // this size typically go through the system allocator's mmap path
    // (allocate+zero fresh pages, then munmap), which is far more expensive
    // than reusing already-resident memory and zeroing it with `.fill()`.
    let mut next = vec![0.0f64; (m + 1) * width];
    dp[0] = 1.0;
    // Accumulates the probability mass of paths at the exact step where they
    // FIRST exceed the drawdown threshold k. Summing these directly (rather
    // than computing 1 - surviving_mass at the end) avoids catastrophic
    // cancellation: for large, balanced (m, n) the surviving probability can
    // be extremely close to 1.0 (e.g. 1 - 1e-15), at which point subtracting
    // from 1.0 loses all significant digits in the tail probability itself.
    // Accumulating the (small, positive) rejected mass directly keeps full
    // relative precision. Found and fixed via a benchmark that showed this
    // function returning exactly 0.0 for m=2000, n=500, k=60 -- clearly wrong
    // for a finite discrete process -- while the equivalent "1 - surviving"
    // formulation silently produced a meaningless near-machine-epsilon value
    // for other large, balanced cases.
    let mut exceeded = 0.0f64;
    for t in 0..total_steps {
        next.fill(0.0);
        let remaining = (total_steps - t) as f64;
        // `up` must satisfy both `down = t - up <= n` (so `up >= t - n`) and
        // `up <= m.min(t)`; bounding the lower end directly (rather than
        // skipping invalid `up` values inside the loop) avoids wasted
        // iterations once `t > n`.
        let up_lo = t.saturating_sub(n);
        let up_hi = m.min(t);
        // `drop` cannot exceed the number of steps taken so far: it starts
        // at 0 and changes by at most 1 per step, so after `t` steps every
        // reachable cell has `drop <= t`, i.e. `dp`'s nonzero prefix is
        // `0..active_in` (`width.min(t + 1)`). Bounding reads/writes to
        // this provably-zero-beyond region (rather than always scanning
        // the full `0..width`) is a pure performance bound -- it can never
        // change the result, since every skipped cell is exactly 0.0 -- but
        // matters a great deal on real, highly-divergent sequences where
        // the observed drawdown `k` (hence `width`) can be comparable to
        // `total_steps` itself (e.g. the real evc_P1 dataset produces
        // triplets like m=173, n=719, k=547), so a large fraction of early
        // iterations would otherwise busy-work over mostly-still-zero rows.
        // This also replaces the old per-cell `if mass == 0.0 { continue }`
        // branch with branch-free slice operations over the active prefix,
        // which the compiler can auto-vectorize far more readily.
        let active_in = width.min(t + 1);
        for up in up_lo..=up_hi {
            let down = t - up;
            let remaining_up = (m - up) as f64;
            let remaining_down = (n - down) as f64;
            let row_start = up * width;
            let row = &dp[row_start..row_start + active_in];

            if remaining_down > 0.0 {
                let p_down = remaining_down / remaining;
                // Down-step: drop -> drop + 1 (same `up`). The last active
                // cell (drop == width - 1) overflows into `exceeded`
                // instead of shifting into the (nonexistent) `width`-th
                // slot.
                if active_in == width {
                    let (row_body, row_last) = row.split_at(active_in - 1);
                    let dst = &mut next[row_start + 1..row_start + active_in];
                    for (d, &s) in dst.iter_mut().zip(row_body) {
                        *d += p_down * s;
                    }
                    exceeded += p_down * row_last[0];
                } else {
                    let dst = &mut next[row_start + 1..row_start + active_in + 1];
                    for (d, &s) in dst.iter_mut().zip(row) {
                        *d += p_down * s;
                    }
                }
            }
            if remaining_up > 0.0 {
                let p_up = remaining_up / remaining;
                // Up-step: new_drop = max(drop - 1, 0), landing in row
                // `up + 1`. drop=0 and drop=1 both collapse onto
                // new_drop=0; drop>=2 maps 1:1 onto new_drop=drop-1.
                let dst_start = (up + 1) * width;
                if active_in >= 1 {
                    next[dst_start] += p_up * row[0];
                }
                if active_in >= 2 {
                    next[dst_start] += p_up * row[1];
                    let dst = &mut next[dst_start + 1..dst_start + active_in - 1];
                    for (d, &s) in dst.iter_mut().zip(&row[2..]) {
                        *d += p_up * s;
                    }
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }
    exceeded.clamp(0.0, 1.0)
}

/// Empirically-calibrated large-sample approximation for the hypergeometric-
/// walk tail probability `P(max drawdown >= k)`, used only when
/// `m + n > EXACT_THRESHOLD` (beyond the reach of the exact DP).
///
/// # Derivation
///
/// Writing `N = m+n`, `q = min(m,n)/N` (so `q <= 0.5`), and
/// `kappa = k/min(m,n)`, standard large-deviations scaling predicts
/// `-log(P) / N -> I(q, kappa)` as `N -> infinity`, for some rate function
/// `I` depending only on the *shape* `(q, kappa)`, not on `N` itself. This
/// was directly confirmed empirically: computing `I` from our exact DP
/// (`hgrw_exact_tail`) at fixed `(q, kappa)` across `N` from 500 to 4000
/// shows `I` converging to a fixed limit as `N` grows (e.g. at
/// `q=0.5, kappa=0.1`: `I` = 0.00155, 0.00268, 0.00353, 0.00389, 0.00410
/// for `N` = 500, 1000, 2000, 3000, 4000 respectively -- converging, not
/// diverging or oscillating).
///
/// `I(q, kappa)` itself was then fit (weighted least squares, weighting by
/// `1/I` to target relative rather than absolute accuracy) to a polynomial
/// basis in `q` and `kappa`, using 48 exact-DP ground-truth values computed
/// at `N=3000` spanning `q` in `{0.05, ..., 0.5}` and `kappa` in
/// `{0.05, ..., 0.4}`. Out-of-sample validation against a SEPARATE set of
/// 45 exact-DP values spanning `N` from 500 to 4000 (not used in the fit)
/// gave a mean absolute error in `log(p)` of ~6.2 (median ~4.1, worst case
/// ~30.6) across that whole range -- i.e. typically accurate to within a
/// multiplicative factor of roughly 400x, and rarely worse than ~1e13x.
///
/// This is a dramatic improvement over the previous naive Gaussian-tail
/// formula it replaces, which was wrong by 10-700+ orders of magnitude on
/// real cases (e.g. it gave p=0.058 for the real `CRF_07_test.fasta`
/// 07_BC/B/C triplet, m=811,n=343,k=37, where the true value -- now
/// computable exactly, since EXACT_THRESHOLD covers this case -- is
/// ~2.7e-13). It is still an **empirically calibrated approximation, not
/// an exact formula or a rigorously derived asymptotic expansion**: it
/// should be trusted to the accuracy documented above (validated for
/// `q` in `[0.05, 0.5]`, `kappa` in `[0.05, 0.4]`, `N` in `[500, 4000]`),
/// Inputs outside the validated q/kappa range return `None`, causing
/// `hgrw_tail` to use the exact DP rather than extrapolate an unsafe
/// polynomial. This calibration narrows, but does not fully close, the
/// remaining large-N approximation gap.
fn large_n_tail_approx(m: usize, n: usize, k: i64) -> Option<f64> {
    let total = (m + n) as f64;
    let min_mn = m.min(n) as f64;
    let q = min_mn / total;
    let kappa = (k as f64) / min_mn;
    if !(0.05..=0.5).contains(&q) || !(0.05..=0.4).contains(&kappa) {
        return None;
    }
    let kappa2 = kappa * kappa;
    let kappa3 = kappa2 * kappa;
    let kappa4 = kappa3 * kappa;
    let one_minus_q = (1.0 - q).max(1e-12);
    let rate = 7.645045066272082 * kappa2
        + -39.3869450228418 * kappa3
        + 21.290298175120554 * kappa4
        + 17.655322411719926 * q * kappa2
        + -22.645172330215907 * q * kappa3
        + -20.2333517752594 * q * q * kappa2
        + -5.627286044628789 * (kappa2 / one_minus_q)
        + 26.294642930178185 * (kappa3 / one_minus_q)
        + -47.424392757567446 * q * kappa4;
    if !rate.is_finite() || rate <= 0.0 {
        return None;
    }
    Some((1.0f64).min((-rate * total).exp()))
}

/// Tail probability for the hypergeometric-random-walk statistic, dispatching
/// to the exact DP for `m+n <= EXACT_THRESHOLD`. Larger cases use the
/// calibrated approximation only inside its validated q/kappa domain and
/// otherwise fall back to the exact DP.
///
/// For the real `07_BC`/`B`/`C` triplet in `CRF_07_test.fasta` (m=811,
/// n=343, k=37, m+n=1154), this now goes through the exact DP (since
/// 1154 <= EXACT_THRESHOLD): it gives p ~= 2.7e-13. The real 3seq.macOS
/// binary itself reports p ~= 2.12e-12 for the *same* triplet, but its own
/// `.3s.rec.csv` output marks this triplet `HS?=1`, meaning 3seq's own
/// large-sample approximation was used there too (m+n exceeds its own
/// p-value table size) -- so that ~2.12e-12 is not ground truth, just
/// another approximation, and our exact value being ~7.7x smaller but the
/// same order of magnitude is exactly the level of agreement expected
/// between a true exact tail probability and an asymptotic approximation
/// of it.
pub fn hgrw_tail(m: usize, n: usize, k: i64) -> f64 {
    if k <= 0 {
        return 1.0;
    }
    if m == 0 || n == 0 {
        return 1.0;
    }
    if m + n > EXACT_THRESHOLD {
        if let Some(approximate) = large_n_tail_approx(m, n, k) {
            return approximate;
        }
    }
    hgrw_exact_tail(m, n, k)
}

/// Exposes the exact hypergeometric-walk tail-probability DP directly to
/// Python, bypassing the `EXACT_THRESHOLD` dispatch in `hgrw_tail`. Used to
/// generate verified ground-truth data points for calibrating/validating the
/// large-N approximation; also useful for focused tests and diagnostics.
#[pyfunction]
pub fn threeseq_hgrw_exact_tail(m: usize, n: usize, k: i64) -> PyResult<f64> {
    Ok(hgrw_exact_tail(m, n, k))
}

struct Call {
    corrected: f64,
    pvalue: f64,
    rec_name: String,
    parents: (String, String),
    start: usize,
    end: usize,
}

fn call_key(call: &Call) -> (u64, u64, &str, &str, &str, usize, usize) {
    // Total ordering matching Python tuple comparison
    // (corrected, pvalue, rec_name, parents_tuple, start, end), using
    // to_bits() for a total order over f64 (all our values are finite,
    // non-negative probabilities so plain bit patterns sort correctly).
    (
        call.corrected.to_bits(),
        call.pvalue.to_bits(),
        call.rec_name.as_str(),
        call.parents.0.as_str(),
        call.parents.1.as_str(),
        call.start,
        call.end,
    )
}

#[pyfunction]
pub fn threeseq_scan(
    names: Vec<String>,
    seqs: Vec<Vec<u8>>,
) -> PyResult<Vec<(String, (String, String), usize, usize, f64)>> {
    let n_seqs = seqs.len();
    if n_seqs < 3 {
        return Ok(vec![]);
    }
    // n_tests mirrors ThreeSeq.scan_alignment's n_tests computation:
    // len(seqs) * C(len(seqs)-1, 2) * 2.
    let comb2 = |x: usize| -> usize {
        if x < 2 {
            0
        } else {
            x * (x - 1) / 2
        }
    };
    let n_tests = (n_seqs * comb2(n_seqs.saturating_sub(1)) * 2).max(1) as f64;

    // Flatten all (rec_idx, p_idx, q_idx) triplets so we can parallelize
    // across the whole scan with Rayon, matching the independent structure
    // of the nested Python loops.
    let mut triplets = Vec::new();
    for rec_idx in 0..n_seqs {
        let parent_indices: Vec<usize> = (0..n_seqs).filter(|&i| i != rec_idx).collect();
        for pi in 0..parent_indices.len() {
            for qi in (pi + 1)..parent_indices.len() {
                triplets.push((rec_idx, parent_indices[pi], parent_indices[qi]));
            }
        }
    }

    let best_calls: Vec<Option<Call>> = triplets
        .par_iter()
        .map(|&(rec_idx, p_idx, q_idx)| {
            let candidate = &seqs[rec_idx];
            let mut best: Option<Call> = None;
            for &(a_idx, b_idx) in &[(p_idx, q_idx), (q_idx, p_idx)] {
                let (steps, positions) = informative_walk(candidate, &seqs[a_idx], &seqs[b_idx]);
                if steps.is_empty() {
                    continue;
                }
                let m = steps.iter().filter(|&&s| s == 1).count();
                let n = steps.iter().filter(|&&s| s == -1).count();
                if m == 0 || n == 0 {
                    continue;
                }
                let (k, start_idx, end_idx) = max_descent(&steps);
                if k <= 1 {
                    continue;
                }
                // No "*2" doubling: matches openrdp/threeseq.py's fix (see
                // that module's scan_alignment comment for the black-box
                // verification against 3seq's own reported p-value).
                let pvalue = (1.0f64).min(hgrw_tail(m, n, k));
                let corrected = if pvalue >= 1.0 {
                    1.0
                } else {
                    -((n_tests * (-pvalue).ln_1p()).exp_m1())
                };
                let start = positions[start_idx.min(positions.len() - 1)];
                let end = positions[end_idx.min(positions.len() - 1)];
                let call = Call {
                    corrected,
                    pvalue,
                    rec_name: names[rec_idx].clone(),
                    parents: (names[a_idx].clone(), names[b_idx].clone()),
                    start,
                    end,
                };
                best = match best {
                    None => Some(call),
                    Some(existing) => {
                        if call_key(&call) < call_key(&existing) {
                            Some(call)
                        } else {
                            Some(existing)
                        }
                    }
                };
            }
            best
        })
        .collect();

    let mut results: Vec<(String, (String, String), usize, usize, f64)> = best_calls
        .into_iter()
        .flatten()
        .filter(|call| call.corrected < 1.0)
        .map(|call| {
            (
                call.rec_name,
                call.parents,
                call.start,
                call.end,
                call.corrected,
            )
        })
        .collect();

    results.sort_by(|a, b| {
        a.4.partial_cmp(&b.4)
            .unwrap()
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Literal copy of `hgrw_exact_tail`'s original `(up, max_height)`
    /// state-space formulation (`O((m+n) * m^2)`), kept solely as a slow
    /// but independently-understandable cross-validation oracle for the
    /// faster `(up, drop)`-based `hgrw_exact_tail` above -- see
    /// `drop_based_dp_matches_naive_max_height_dp` below.
    fn hgrw_exact_tail_reference(m: usize, n: usize, k: i64) -> f64 {
        if k <= 0 {
            return 1.0;
        }
        if m == 0 || n == 0 {
            return 1.0;
        }
        let total_steps = m + n;
        let width = m + 1;
        let mut dp = vec![0.0f64; (m + 1) * width];
        dp[0] = 1.0;
        let mut exceeded = 0.0f64;
        for t in 0..total_steps {
            let mut next = vec![0.0f64; (m + 1) * width];
            let remaining = (total_steps - t) as f64;
            for up in 0..=m.min(t) {
                let down = t - up;
                if down > n {
                    continue;
                }
                let height = 2 * up as i64 - t as i64;
                for max_height in 0..=up {
                    let mass = dp[up * width + max_height];
                    if mass == 0.0 {
                        continue;
                    }
                    let remaining_up = (m - up) as f64;
                    let remaining_down = (n - down) as f64;
                    if remaining_up > 0.0 {
                        let p_up = remaining_up / remaining;
                        let new_height = height + 1;
                        let new_max = max_height.max(new_height.max(0) as usize);
                        next[(up + 1) * width + new_max] += mass * p_up;
                    }
                    if remaining_down > 0.0 {
                        let p_down = remaining_down / remaining;
                        let new_height = height - 1;
                        if (max_height as i64) - new_height < k {
                            next[up * width + max_height] += mass * p_down;
                        } else {
                            exceeded += mass * p_down;
                        }
                    }
                }
            }
            dp = next;
        }
        exceeded.clamp(0.0, 1.0)
    }

    #[test]
    fn drop_based_dp_matches_naive_max_height_dp() {
        // Cross-validate the faster (up, drop) state-space DP against the
        // original (up, max_height) formulation across a range of (m, n, k)
        // combinations -- balanced/imbalanced, small/large k relative to
        // m/n -- to confirm the state-space reduction is exact, not just an
        // approximation that happens to match the handful of known-value
        // tests below.
        let cases = [
            (32, 84, 71),
            (10, 10, 1),
            (10, 10, 5),
            (10, 10, 9),
            (50, 20, 3),
            (20, 50, 3),
            (100, 100, 1),
            (100, 100, 50),
            (100, 100, 99),
            (200, 50, 10),
            (50, 200, 10),
            (7, 3, 2),
            (3, 7, 2),
            (1, 1, 1),
            (1, 100, 1),
            (100, 1, 1),
            // Realistic real-dataset shapes where `k` (hence `width`) is
            // comparable to `total_steps`, well outside the "k in the
            // tens" regime the original state-space reduction was designed
            // and tested for -- added when bounding the active `drop`
            // range (`active_in`) during the ping-pong/vectorization
            // rewrite, to make sure that bound stays exact when a large
            // fraction of `dp`'s width is genuinely reachable.
            (173, 719, 547),
            (167, 729, 563),
            (50, 50, 49),
            (50, 50, 1),
            (2, 2, 1),
            (2, 2, 2),
            (3, 3, 3),
            (1, 1, 2),
            (5, 300, 5),
            (300, 5, 5),
            (150, 150, 150),
            (150, 150, 149),
            (150, 150, 1),
        ];
        for (m, n, k) in cases {
            let fast = hgrw_exact_tail(m, n, k);
            let naive = hgrw_exact_tail_reference(m, n, k);
            assert!(
                (fast - naive).abs() < 1e-9,
                "m={m} n={n} k={k}: fast={fast:e} vs naive={naive:e}"
            );
        }
    }

    #[test]
    fn drop_based_dp_matches_naive_random_fuzz() {
        // Broader randomized cross-check against the same
        // `hgrw_exact_tail_reference` oracle, covering a wide span of
        // (m, n, k) shapes including k close to, at, and above
        // total_steps/2, to guard the `active_in`-bounded rewrite against
        // any off-by-one in the ramp-up/boundary handling that a small
        // hand-picked case list might miss.
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut next_rand = move || {
            // xorshift64*, good enough for a deterministic test fuzzer.
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545F4914F6CDD1D)
        };
        for _ in 0..300 {
            let m = 1 + (next_rand() % 60) as usize;
            let n = 1 + (next_rand() % 60) as usize;
            let max_k = (m + n) as u64;
            let k = 1 + (next_rand() % max_k) as i64;
            let fast = hgrw_exact_tail(m, n, k);
            let naive = hgrw_exact_tail_reference(m, n, k);
            assert!(
                (fast - naive).abs() < 1e-9,
                "m={m} n={n} k={k}: fast={fast:e} vs naive={naive:e}"
            );
        }
    }

    #[test]
    fn exact_tail_matches_known_case() {
        // m=32, n=84, k=71 -> real 3seq's own reported uncorrected p ~2.5e-11
        // (this triplet is within 3seq's own table bounds, i.e. genuinely
        // exact on both sides, not an HS approximation on 3seq's part).
        let p = hgrw_exact_tail(32, 84, 71);
        assert!((p - 2.4925e-11).abs() < 1e-13, "got {p:e}");
    }

    #[test]
    fn exact_tail_real_case_is_small_and_stable() {
        // The real CRF_07_test.fasta 07_BC/B/C triplet (m=811, n=343, k=37,
        // m+n=1154). 3seq's own binary marks this triplet HS?=1 (its own
        // large-sample approximation, since 1154 exceeds its table size),
        // reporting p~=2.12e-12; our exact computation gives a smaller but
        // same-order-of-magnitude value, as expected when comparing a true
        // exact tail probability to an asymptotic approximation of it.
        let p = hgrw_exact_tail(811, 343, 37);
        assert!(p > 0.0 && p < 1e-10, "got {p:e}");
        assert!(
            p > 1e-15,
            "value should not have underflowed to noise: got {p:e}"
        );
    }

    #[test]
    fn exact_tail_does_not_underflow_for_large_balanced_walks() {
        // Regression test for a real numerical-stability bug: an earlier
        // version of hgrw_exact_tail computed `1.0 - surviving_probability`,
        // which suffers catastrophic cancellation when the surviving
        // probability is extremely close to 1.0. That version returned
        // exactly 0.0 here, which is impossible for a finite discrete
        // process (there are finitely many arrangements, all with positive
        // probability, so any tail event with k <= min(m, n) has strictly
        // positive probability). Fixed by accumulating the "first
        // exceedance" probability mass directly instead of subtracting.
        let p = hgrw_exact_tail(2000, 500, 60);
        assert!(
            p > 0.0,
            "got {p:e}, expected a strictly positive probability"
        );
    }

    #[test]
    fn exact_tail_monotonic_in_k() {
        let p_small_k = hgrw_exact_tail(200, 200, 10);
        let p_large_k = hgrw_exact_tail(200, 200, 50);
        assert!(
            p_large_k < p_small_k,
            "P(md >= 50) should be smaller than P(md >= 10): {p_large_k:e} vs {p_small_k:e}"
        );
    }

    #[test]
    fn large_n_approx_within_validated_accuracy_of_exact_values() {
        // Held-out ground-truth points (from hgrw_exact_tail, not used to
        // fit large_n_tail_approx's coefficients) spanning N from 500 to
        // 4000, q from 0.1 to 0.5, kappa from 0.1 to 0.35. The calibration
        // validated a mean absolute log(p) error of ~6.2 (median ~4.1,
        // worst case ~30.6) over this range; this test checks a handful of
        // representative points stay within a generous bound (20) of that,
        // as a regression guard (not a tight per-point accuracy claim).
        let cases: &[(usize, usize, i64, f64)] = &[
            (250, 250, 25, -0.7762),
            (500, 500, 100, -16.5758),
            (700, 300, 60, -53.9585),
            (1000, 1000, 200, -36.0344),
            (1800, 200, 40, -85.2145),
            (2000, 2000, 400, -75.6205),
            (2700, 300, 60, -131.1229),
        ];
        for &(m, n, k, expected_logp) in cases {
            let approx = large_n_tail_approx(m, n, k).expect("case lies in the calibrated domain");
            let logp_approx = approx.ln();
            let err = (logp_approx - expected_logp).abs();
            assert!(
                err < 20.0,
                "m={m} n={n} k={k}: log(p) approx={logp_approx:.2} vs exact={expected_logp:.2}, err={err:.2} (expected < 20)"
            );
        }
    }

    #[test]
    fn large_n_approx_is_dramatically_better_than_old_naive_gaussian() {
        // The real CRF_07_test.fasta 07_BC/B/C triplet (m=811, n=343,
        // k=37): the OLD naive Gaussian-tail formula gave p=0.058 here,
        // wrong by ~10 orders of magnitude versus the true exact value
        // (~2.7e-13, now computable exactly since EXACT_THRESHOLD covers
        // this case, but used here to sanity check the large-N formula in
        // isolation). The calibrated approximation should land far closer.
        let exact = hgrw_exact_tail(811, 343, 37);
        let approx = large_n_tail_approx(811, 343, 37).expect("case lies in the calibrated domain");
        let old_naive = {
            let scale = (1.0f64).max((811 * 343) as f64 / (811 + 343) as f64);
            (1.0f64).min((-(37.0f64) * 37.0 / (2.0 * scale)).exp())
        };
        let err_approx = (approx.ln() - exact.ln()).abs();
        let err_naive = (old_naive.ln() - exact.ln()).abs();
        assert!(
            err_approx < err_naive / 2.0,
            "calibrated approx (log err {err_approx:.1}) should be much closer to exact \
             than the old naive Gaussian (log err {err_naive:.1}): exact={exact:e}, \
             approx={approx:e}, old_naive={old_naive:e}"
        );
    }

    #[test]
    fn large_n_out_of_domain_uses_exact_tail() {
        assert!(large_n_tail_approx(1500, 1501, 1501).is_none());
        let exact = hgrw_exact_tail(100, 2901, 100);
        let dispatched = hgrw_tail(100, 2901, 100);
        assert!((dispatched - exact).abs() < 1e-15);
        assert!(dispatched > 0.99);
    }
}
