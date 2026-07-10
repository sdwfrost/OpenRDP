//! Clean-room GENECONV-style inner-fragment scan and permutation p-values,
//! with a Karlin-Altschul-style significance correction.
//!
//! Monomorphic sites are excluded; every pair of sequences is scanned for
//! high-scoring fragments (matches +1, discordant polymorphic sites
//! penalized by a pair-specific mismatch penalty). This mirrors the public
//! description of GENECONV's fragment-finding procedure in Sawyer's own
//! documentation (<https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html>),
//! not GENECONV's source code, which was intentionally not consulted.
//!
//! # Significance
//!
//! GENECONV's documentation describes assigning each fragment two kinds of
//! p-value: a permutation p-value, and a faster Karlin-Altschul (KA)
//! p-value of the form `1 - exp(-exp(-BLAST_score))` (a standard Gumbel
//! survival function), with a "global"/Bonferroni-corrected version equal
//! to the pairwise KA p-value multiplied by the number of sequence pairs.
//! We follow that same overall *structure*, but our BLAST-score
//! normalization and Karlin-Altschul parameters are derived independently
//! from public statistical theory (Karlin & Altschul, PNAS 1990; standard
//! Cramer-Lundberg/renewal-theory results for two-valued random walks, e.g.
//! Embrechts, Kluppelberg & Mikosch, "Modelling Extremal Events"), not from
//! GENECONV's implementation:
//!
//! - Each fragment's raw score is a sum of i.i.d. +1 (match) / -`penalty`
//!   (mismatch) steps. For a pair with match probability `p`, the unique
//!   positive root `lambda` of `p*e^lambda + (1-p)*e^(-lambda*penalty) = 1`
//!   is the exact Karlin-Altschul rate parameter for that pair (this
//!   equation, and its unique positive root under a negative-drift
//!   condition, is classical large-deviations / Cramer-Lundberg theory).
//!   Because column permutation preserves each pair's total match/mismatch
//!   counts (only *which* site holds which allele changes, not how many
//!   sites are concordant for any given pair), `lambda` is the same for the
//!   observed alignment and every permutation, so it is computed once.
//! - `lambda * raw_score` is Karlin-Altschul's "BLAST score" normalization
//!   for a *given pair*: it puts that pair's own score onto a scale where
//!   the limiting distribution of its own permutation-null maximum is a
//!   standard Gumbel(0,1) shifted by an unknown pair-specific location
//!   `mu_pair` (a function of that pair's own Karlin-Altschul "K"
//!   pre-factor, sequence length, etc.). We estimate `mu_pair` via the
//!   method of moments from that *same pair's own* permutation-null samples
//!   (`mu_hat = mean - Euler's gamma`, since a standard Gumbel has mean
//!   `location + gamma`), rather than deriving "K" analytically (which
//!   requires an infinite renewal series we did not want to derive from
//!   memory and risk getting subtly wrong). Crucially, `mu_pair` is fit
//!   separately for each pair, from that pair's own null scores only:
//!   different pairs can have very different diversity/lambda, so pooling
//!   scores across pairs before fitting a single shared location silently
//!   assumes they share the same K, which they generally don't.
//! - The pairwise KA p-value is the standard Gumbel survival function using
//!   that pair's own `lambda`/`mu_pair`, and the global (Bonferroni-style)
//!   p-value multiplies it by the number of sequence pairs, exactly as
//!   GENECONV's documentation describes.
//!
//! This is an independent derivation intended to get *closer* in spirit and
//! magnitude to GENECONV's own KA p-values (and, unlike a pure permutation
//! count, it does not floor out at `1/(permutations + 1)`), not a
//! byte-for-bit reproduction of GENECONV's own numbers.

use pyo3::prelude::*;
use rayon::prelude::*;

use crate::pyrandom::PyRandom;

/// Euler-Mascheroni constant: the mean of a standard Gumbel(0, 1)
/// distribution is `location + EULER_GAMMA`.
const EULER_GAMMA: f64 = 0.5772156649015329;

fn polymorphic_sites(seqs: &[Vec<u8>], ignore_indels: bool) -> Vec<usize> {
    if seqs.is_empty() {
        return vec![];
    }
    let len = seqs.iter().map(|seq| seq.len()).min().unwrap_or(0);
    (0..len)
        .filter(|&pos| {
            let first = seqs[0][pos];
            let mut has_gap = false;
            let mut all_same = true;
            for seq in seqs {
                let c = seq[pos];
                has_gap |= c == b'-';
                all_same &= c == first;
            }
            if ignore_indels && has_gap {
                return false;
            }
            !all_same
        })
        .collect()
}

fn project_to_sites(seqs: &[Vec<u8>], sites: &[usize]) -> Vec<Vec<u8>> {
    seqs.iter()
        .map(|seq| sites.iter().map(|&pos| seq[pos]).collect())
        .collect()
}

/// Number of polymorphic sites and number of them that differ between `a`
/// and `b`. Invariant under whole-column permutation, since a permutation
/// only reassigns which site position holds a given column, never changes
/// which sequences agree within that column.
fn pair_diff_stats(a: &[u8], b: &[u8]) -> (usize, usize) {
    let n = a.len().min(b.len());
    let diffs = (0..n).filter(|&i| a[i] != b[i]).count();
    (n, diffs)
}

/// A pair-specific mismatch penalty: `gscale` scaled by the ratio of total
/// polymorphic sites to observed differences, rounded *up* to the nearest
/// integer, or `num_sites + 1` when the pair is identical at every
/// polymorphic site (avoiding division by zero).
///
/// The ceiling is not a detail we guessed at: it is exactly what GENECONV's
/// own binary reports as its "MisM Pen." column, and matches the mismatch
/// penalty formula given in its public documentation ("MM = Mismatch
/// penalty = Npoly * Gscale / Ndiff", "MM is rounded up to the nearest
/// integer"; <https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html>).
/// We verified this against `geneconv.macOS` on a small hand-constructed
/// alignment (black-box only; GENECONV's source was not read): using the
/// raw (un-rounded) penalty produced different fragment boundaries than the
/// real binary, while the ceiling-rounded penalty reproduced the exact same
/// fragment start/end/score triples that the real binary reported.
fn mismatch_penalty(n: usize, diffs: usize, gscale: f64) -> f64 {
    if diffs > 0 {
        (gscale * (n as f64 / diffs as f64)).ceil()
    } else {
        n as f64 + 1.0
    }
}

/// The unique positive root of `p*e^lambda + (1-p)*e^(-lambda*penalty) = 1`,
/// found by bisection. This is the exact Karlin-Altschul/Cramer-Lundberg
/// rate parameter for a two-valued (+1 / -penalty) i.i.d. random walk with
/// match probability `p`. Returns `None` when no positive root exists
/// (requires negative drift: `p < penalty / (1 + penalty)`, equivalently
/// `p - (1-p)*penalty < 0`) or when the inputs are degenerate.
///
/// `p_match` must be strictly between 0 and 1: at `p_match == 0` (a pair
/// that differs at every site) the `+1` term vanishes and `f(lambda) < 0`
/// for every `lambda > 0`, so there is no positive root to bracket (the
/// only root is the trivial `lambda == 0`); the bracket-expansion loop
/// below would otherwise double `hi` for all 200 iterations without ever
/// finding a sign change.
fn solve_lambda(p_match: f64, penalty: f64) -> Option<f64> {
    if !(0.0..1.0).contains(&p_match) || p_match <= 0.0 || penalty <= 0.0 || !penalty.is_finite() {
        return None;
    }
    let p_mismatch = 1.0 - p_match;
    let drift = p_match - p_mismatch * penalty;
    if drift >= 0.0 {
        return None;
    }
    let f = |lambda: f64| p_match * lambda.exp() + p_mismatch * (-lambda * penalty).exp() - 1.0;

    let mut lo = 1e-9;
    let mut hi = 1.0;
    let mut expand_iters = 0;
    while f(hi) < 0.0 {
        hi *= 2.0;
        expand_iters += 1;
        if expand_iters > 200 || !hi.is_finite() {
            return None;
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lambda = 0.5 * (lo + hi);
    if lambda.is_finite() && lambda > 0.0 {
        Some(lambda)
    } else {
        None
    }
}

/// All maximal-scoring fragments given a per-site match/mismatch pattern, as
/// `(score, start_1based, end_1based)`, sorted by descending score then by
/// ascending start/end (matching the Python fallback's sort key). Shared by
/// both inner (pairwise) and outer-sequence fragment finding: `matches[idx]`
/// is `true` for a "match" (agreement for inner fragments; a unique base for
/// outer-sequence fragments) and `false` otherwise.
fn scored_fragments(
    matches: impl IntoIterator<Item = bool>,
    sites: &[usize],
    penalty: f64,
    min_score: f64,
    min_poly: usize,
    min_length: usize,
) -> Vec<(f64, usize, usize)> {
    let n = sites.len();
    if n == 0 {
        return vec![];
    }
    let mut fragments = vec![];
    let mut best_score = 0.0f64;
    let mut start_idx = 0usize;
    for (idx, is_match) in matches.into_iter().take(n).enumerate() {
        let score = if is_match { 1.0 } else { -penalty };
        if best_score <= 0.0 {
            best_score = score;
            start_idx = idx;
        } else {
            best_score += score;
        }
        if best_score >= min_score {
            let frag_len = idx - start_idx + 1;
            let start = sites[start_idx] + 1;
            let end = sites[idx] + 1;
            if frag_len >= min_poly && end.saturating_sub(start) + 1 >= min_length {
                fragments.push((best_score, start, end));
            }
        }
    }
    fragments.sort_by(|lhs, rhs| {
        rhs.0
            .partial_cmp(&lhs.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(lhs.1.cmp(&rhs.1))
            .then(lhs.2.cmp(&rhs.2))
    });
    fragments
}

/// The single highest qualifying fragment score given a per-site
/// match/mismatch pattern, computed without allocating the full fragment
/// list. Shared by both inner and outer-sequence best-score computation.
fn best_scored_fragment(
    matches: impl IntoIterator<Item = bool>,
    sites: &[usize],
    penalty: f64,
    min_score: f64,
    min_poly: usize,
    min_length: usize,
) -> f64 {
    let n = sites.len();
    if n == 0 {
        return 0.0;
    }
    let mut best_score = 0.0f64;
    let mut start_idx = 0usize;
    let mut max_qualifying = 0.0f64;
    for (idx, is_match) in matches.into_iter().take(n).enumerate() {
        let score = if is_match { 1.0 } else { -penalty };
        if best_score <= 0.0 {
            best_score = score;
            start_idx = idx;
        } else {
            best_score += score;
        }
        if best_score >= min_score {
            let frag_len = idx - start_idx + 1;
            let start = sites[start_idx] + 1;
            let end = sites[idx] + 1;
            if frag_len >= min_poly
                && end.saturating_sub(start) + 1 >= min_length
                && best_score > max_qualifying
            {
                max_qualifying = best_score;
            }
        }
    }
    max_qualifying
}

/// All maximal-scoring fragments for one pair, as
/// `(score, start_1based, end_1based)`, sorted by descending score then by
/// ascending start/end (matching the Python fallback's sort key).
fn pair_fragments(
    a: &[u8],
    b: &[u8],
    sites: &[usize],
    penalty: f64,
    min_score: f64,
    min_poly: usize,
    min_length: usize,
) -> Vec<(f64, usize, usize)> {
    scored_fragments(
        a.iter().zip(b).map(|(&x, &y)| x == y),
        sites,
        penalty,
        min_score,
        min_poly,
        min_length,
    )
}

/// For sequence `seq_idx`, returns a per-site boolean marking whether that
/// sequence has a base UNIQUE among all sequences at that polymorphic site
/// (true), or shares its base with at least one other sequence (false).
/// This is the "match"/"mismatch" criterion for outer-sequence fragments per
/// GENECONV's public documentation
/// (<https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html>,
/// "OUTER SEQUENCE FRAGMENTS": "a maximal segment in which a single
/// sequence has a unique base at all polymorphic sites... 'Mismatches' are
/// polymorphic sites at which the sequence agrees with at least one other
/// sequence in the alignment.").
fn seq_uniqueness(site_chars: &[Vec<u8>], seq_idx: usize) -> Vec<bool> {
    let n = site_chars[seq_idx].len();
    let mut unique = vec![true; n];
    for pos in 0..n {
        let base = site_chars[seq_idx][pos];
        for (k, row) in site_chars.iter().enumerate() {
            if k != seq_idx && row[pos] == base {
                unique[pos] = false;
                break;
            }
        }
    }
    unique
}

/// Per-pair statistics needed for both the fragment scan and the
/// Karlin-Altschul normalization: the (permutation-invariant) mismatch
/// penalty and, when a valid negative-drift root exists, its rate `lambda`.
#[derive(Clone, Copy)]
struct PairStats {
    penalty: f64,
    lambda: Option<f64>,
}

fn compute_pair_stats(site_chars: &[Vec<u8>], gscale: f64) -> Vec<Vec<Option<PairStats>>> {
    let n = site_chars.len();
    let mut stats = vec![vec![None; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let (num_sites, diffs) = pair_diff_stats(&site_chars[i], &site_chars[j]);
            let penalty = mismatch_penalty(num_sites, diffs, gscale);
            let p_match = if num_sites > 0 {
                (num_sites - diffs) as f64 / num_sites as f64
            } else {
                0.0
            };
            let lambda = solve_lambda(p_match, penalty);
            stats[i][j] = Some(PairStats { penalty, lambda });
        }
    }
    stats
}

/// Per-sequence (penalty, lambda) statistics for outer-sequence fragments,
/// analogous to `compute_pair_stats` but with "Ndiff" defined (per
/// GENECONV's public docs) as the number of polymorphic sites at which the
/// sequence agrees with at least one other sequence (i.e. is NOT unique),
/// rather than the number of sites at which a specific pair of sequences
/// differ. Like the pairwise statistics, this is invariant under
/// whole-column permutation.
fn compute_outer_seq_stats(unique_by_seq: &[Vec<bool>], gscale: f64) -> Vec<PairStats> {
    let num_sites = unique_by_seq.first().map_or(0, Vec::len);
    unique_by_seq
        .iter()
        .map(|unique| {
            let diffs = unique.iter().filter(|&&u| !u).count();
            let penalty = mismatch_penalty(num_sites, diffs, gscale);
            let p_match = if num_sites > 0 {
                (num_sites - diffs) as f64 / num_sites as f64
            } else {
                0.0
            };
            let lambda = solve_lambda(p_match, penalty);
            PairStats { penalty, lambda }
        })
        .collect()
}

/// Per-pair (penalty, lambda) statistics for outer-pair fragments,
/// analogous to `compute_pair_stats` but with "Ndiff" defined (per
/// GENECONV's public docs) as the number of polymorphic sites at which the
/// pair AGREES (mismatches, in outer-pair terms), rather than the number
/// of sites at which they differ.
fn compute_outer_pair_stats(site_chars: &[Vec<u8>], gscale: f64) -> Vec<Vec<Option<PairStats>>> {
    let n = site_chars.len();
    let mut stats = vec![vec![None; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let (num_sites, diffs) = pair_diff_stats(&site_chars[i], &site_chars[j]);
            let agrees = num_sites - diffs;
            let penalty = mismatch_penalty(num_sites, agrees, gscale);
            let p_match = if num_sites > 0 {
                agrees as f64 / num_sites as f64
            } else {
                0.0
            };
            let lambda = solve_lambda(p_match, penalty);
            stats[i][j] = Some(PairStats { penalty, lambda });
        }
    }
    stats
}

/// All maximal-scoring outer-pair fragments for one pair: sites where the
/// two sequences DIFFER score +1 ("match", the mirror image of an inner
/// fragment's agreement criterion), sites where they agree score -penalty.
fn outer_pair_fragments(
    a: &[u8],
    b: &[u8],
    sites: &[usize],
    penalty: f64,
    min_score: f64,
    min_poly: usize,
    min_length: usize,
) -> Vec<(f64, usize, usize)> {
    scored_fragments(
        a.iter().zip(b).map(|(&x, &y)| x != y),
        sites,
        penalty,
        min_score,
        min_poly,
        min_length,
    )
}

/// Per-pair raw best-fragment score for every pair, in the fixed order
/// `(0,1), (0,2), ..., (n-2,n-1)`.
fn per_pair_best_scores(
    site_chars: &[Vec<u8>],
    sites: &[usize],
    pair_stats: &[Vec<Option<PairStats>>],
    min_score: f64,
    min_poly: usize,
    min_length: usize,
) -> Vec<f64> {
    let n = site_chars.len();
    let mut scores = Vec::with_capacity(if n >= 2 { n * (n - 1) / 2 } else { 0 });
    for i in 0..n {
        for j in (i + 1)..n {
            let penalty = pair_stats[i][j]
                .expect("pair_stats populated for every i<j")
                .penalty;
            scores.push(best_scored_fragment(
                site_chars[i]
                    .iter()
                    .zip(&site_chars[j])
                    .map(|(&x, &y)| x == y),
                sites,
                penalty,
                min_score,
                min_poly,
                min_length,
            ));
        }
    }
    scores
}

/// Per-sequence raw best outer-sequence-fragment score for every sequence,
/// in sequence-index order.
fn per_seq_best_outer_scores(
    unique_by_seq: &[Vec<bool>],
    order: &[usize],
    sites: &[usize],
    outer_stats: &[PairStats],
    min_score: f64,
    min_poly: usize,
    min_length: usize,
) -> Vec<f64> {
    (0..unique_by_seq.len())
        .map(|k| {
            best_scored_fragment(
                order.iter().map(|&idx| unique_by_seq[k][idx]),
                sites,
                outer_stats[k].penalty,
                min_score,
                min_poly,
                min_length,
            )
        })
        .collect()
}

/// Per-pair raw best outer-pair-fragment score for every pair, in the fixed
/// order `(0,1), (0,2), ..., (n-2,n-1)`.
fn per_pair_best_outer_pair_scores(
    site_chars: &[Vec<u8>],
    sites: &[usize],
    outer_pair_stats: &[Vec<Option<PairStats>>],
    min_score: f64,
    min_poly: usize,
    min_length: usize,
) -> Vec<f64> {
    let n = site_chars.len();
    let mut scores = Vec::with_capacity(if n >= 2 { n * (n - 1) / 2 } else { 0 });
    for i in 0..n {
        for j in (i + 1)..n {
            let penalty = outer_pair_stats[i][j]
                .expect("outer_pair_stats populated for every i<j")
                .penalty;
            scores.push(best_scored_fragment(
                site_chars[i]
                    .iter()
                    .zip(&site_chars[j])
                    .map(|(&x, &y)| x != y),
                sites,
                penalty,
                min_score,
                min_poly,
                min_length,
            ));
        }
    }
    scores
}

/// Which kind of identity a fragment belongs to, for per-identity overlap
/// pruning and permutation-null lookups: an ordered sequence pair (inner
/// fragment), a single sequence (outer-sequence fragment), or an ordered
/// sequence pair (outer-pair fragment, a distinct identity space from
/// inner fragments even though both key on a pair).
#[derive(Clone, Copy, PartialEq, Eq)]
enum FragmentIdentity {
    Pair(usize),
    OuterSeq(usize),
    OuterPair(usize),
}

struct Fragment {
    score: f64,
    start: usize,
    end: usize,
    rec_idx: usize,
    identity: FragmentIdentity,
}

/// Apply GENECONV's overlap limit to one identity's score-sorted fragments.
///
/// Overlap is defined only within a pair/sequence identity, so pruning each
/// identity before combining all results is equivalent to pruning a global
/// score-sorted list while checking identity keys. Doing it here avoids
/// materializing and globally scanning millions of candidates that will
/// ultimately be rejected.
fn select_non_overlapping(
    fragments: Vec<(f64, usize, usize)>,
    max_overlap: usize,
) -> Vec<(f64, usize, usize)> {
    let mut kept = Vec::new();
    let overlap_limit = max_overlap.max(1);
    for frag in fragments {
        let overlap_count = kept
            .iter()
            .filter(|&&(_, start, end)| start <= frag.2 && frag.1 <= end)
            .count();
        if overlap_count < overlap_limit {
            kept.push(frag);
        }
    }
    kept
}

/// Standard Gumbel(0, 1) survival function `1 - exp(-exp(-t))`, computed via
/// `expm1` for numerical stability when `t` is large (i.e. when the
/// underlying probability is tiny).
fn gumbel_survival(t: f64) -> f64 {
    let y = (-t).exp();
    -(-y).exp_m1()
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn geneconv_scan(
    names: Vec<String>,
    seqs: Vec<Vec<u8>>,
    gscale: f64,
    ignore_indels: bool,
    min_length: usize,
    min_poly: usize,
    min_score: f64,
    max_overlap: usize,
    permutations: usize,
    seed: u64,
    find_outer_sequence: bool,
    find_outer_pair: bool,
    max_pvalue: f64,
) -> PyResult<Vec<(String, Vec<String>, usize, usize, String)>> {
    Ok(geneconv_scan_impl(
        names,
        seqs,
        gscale,
        ignore_indels,
        min_length,
        min_poly,
        min_score,
        max_overlap,
        permutations,
        seed,
        find_outer_sequence,
        find_outer_pair,
        max_pvalue,
    ))
}

/// Plain-Rust core of `geneconv_scan`, extracted so it can be unit tested
/// directly (a `#[pyfunction]`-wrapped function can't be called from a
/// `cargo test` binary, which doesn't link against libpython the way a
/// hosting Python interpreter does at import time).
#[allow(clippy::too_many_arguments)]
fn geneconv_scan_impl(
    names: Vec<String>,
    seqs: Vec<Vec<u8>>,
    gscale: f64,
    ignore_indels: bool,
    min_length: usize,
    min_poly: usize,
    min_score: f64,
    max_overlap: usize,
    permutations: usize,
    seed: u64,
    find_outer_sequence: bool,
    find_outer_pair: bool,
    max_pvalue: f64,
) -> Vec<(String, Vec<String>, usize, usize, String)> {
    let n = names.len();
    let sites = polymorphic_sites(&seqs, ignore_indels);
    let site_chars = project_to_sites(&seqs, &sites);
    let pair_stats = compute_pair_stats(&site_chars, gscale);

    // Independent per-pair work: safe to parallelize with Rayon since it
    // never touches the permutation RNG stream.
    let mut pairs = vec![];
    for i in 0..n {
        for j in (i + 1)..n {
            pairs.push((i, j));
        }
    }
    let num_pairs = pairs.len();

    let mut fragments: Vec<Fragment> = pairs
        .par_iter()
        .enumerate()
        .flat_map(|(pair_idx, &(i, j))| {
            let penalty = pair_stats[i][j]
                .expect("pair_stats populated for every i<j")
                .penalty;
            select_non_overlapping(
                pair_fragments(
                    &site_chars[i],
                    &site_chars[j],
                    &sites,
                    penalty,
                    min_score,
                    min_poly,
                    min_length,
                ),
                max_overlap,
            )
            .into_par_iter()
            .map(move |(score, start, end)| Fragment {
                score,
                start,
                end,
                rec_idx: i,
                identity: FragmentIdentity::Pair(pair_idx),
            })
        })
        .collect();

    // Outer-sequence fragments are searched for by default, matching
    // GENECONV's own documented default behavior ("By default, GENECONV
    // looks for significant inner and outer sequence fragments"). Reported
    // using the same `parents = ["-", "-"]` sentinel already used for "not
    // a real pair" in openrdp/geneconv.py's `parse_output`.
    let outer_matches: Vec<Vec<bool>> = if find_outer_sequence {
        (0..n).map(|k| seq_uniqueness(&site_chars, k)).collect()
    } else {
        vec![]
    };
    let outer_stats: Vec<PairStats> = compute_outer_seq_stats(&outer_matches, gscale);
    if find_outer_sequence {
        let outer_fragments: Vec<Fragment> = (0..n)
            .into_par_iter()
            .flat_map(|k| {
                let penalty = outer_stats[k].penalty;
                select_non_overlapping(
                    scored_fragments(
                        outer_matches[k].iter().copied(),
                        &sites,
                        penalty,
                        min_score,
                        min_poly,
                        min_length,
                    ),
                    max_overlap,
                )
                .into_par_iter()
                .map(move |(score, start, end)| Fragment {
                    score,
                    start,
                    end,
                    rec_idx: k,
                    identity: FragmentIdentity::OuterSeq(k),
                })
            })
            .collect();
        fragments.extend(outer_fragments);
    }

    // Outer-pair fragments are NOT searched for by default, matching
    // GENECONV's own documented default ("To have GENECONV look for
    // significant outer pair or outer group fragments, enter -Outerpair or
    // -Outergroup"). Reported with `parents = [name_b, name_b]` (the
    // second sequence's name duplicated in both slots) to distinguish this
    // from an inner fragment's `[name_b, "-"]` and an outer-sequence
    // fragment's `["-", "-"]`.
    let outer_pair_stats: Vec<Vec<Option<PairStats>>> = if find_outer_pair {
        compute_outer_pair_stats(&site_chars, gscale)
    } else {
        vec![]
    };
    if find_outer_pair {
        let outer_pair_fragments_all: Vec<Fragment> = pairs
            .par_iter()
            .enumerate()
            .flat_map(|(pair_idx, &(i, j))| {
                let penalty = outer_pair_stats[i][j]
                    .expect("outer_pair_stats populated for every i<j")
                    .penalty;
                select_non_overlapping(
                    outer_pair_fragments(
                        &site_chars[i],
                        &site_chars[j],
                        &sites,
                        penalty,
                        min_score,
                        min_poly,
                        min_length,
                    ),
                    max_overlap,
                )
                .into_par_iter()
                .map(move |(score, start, end)| Fragment {
                    score,
                    start,
                    end,
                    rec_idx: i,
                    identity: FragmentIdentity::OuterPair(pair_idx),
                })
            })
            .collect();
        fragments.extend(outer_pair_fragments_all);
    }

    fragments.sort_by(|lhs, rhs| {
        rhs.score
            .partial_cmp(&lhs.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(lhs.start.cmp(&rhs.start))
            .then(lhs.end.cmp(&rhs.end))
            .then(names[lhs.rec_idx].cmp(&names[rhs.rec_idx]))
    });

    if fragments.is_empty() {
        return vec![];
    }

    // Generating each permutation's column order must stay strictly
    // sequential: it advances a single CPython-`random`-compatible
    // generator exactly like the Python fallback's `rng =
    // random.Random(seed); for _ in range(permutations): rng.shuffle(cols)`,
    // so that both paths are byte-for-byte comparable. This part is cheap
    // (one shuffle over `num_sites` elements per permutation), so doing it
    // serially costs little.
    let mut rng = PyRandom::new(seed);
    let num_sites = sites.len();
    let all_orders: Vec<Vec<usize>> = (0..permutations)
        .map(|_| {
            let mut order: Vec<usize> = (0..num_sites).collect();
            rng.shuffle(&mut order);
            order
        })
        .collect();

    // Scoring each already-generated permutation is what dominates runtime
    // at real-world scale (O(permutations * num_pairs * num_sites), with no
    // further RNG dependency once each permutation's order is fixed), so
    // it's safe -- and, unlike order generation, worthwhile -- to
    // parallelize across permutations with Rayon. The aggregation below
    // (mean / threshold-count) only depends on the *set* of per-permutation
    // scores for each pair/sequence, never their order, so collecting
    // Rayon's results is safe regardless of which thread finishes first;
    // `par_iter().map(..).collect()` over a `Vec` also happens to preserve
    // the original (sequential-RNG) order, so `per_permutation[k]`
    // corresponds exactly to the k-th shuffle call above.
    struct PermutationScores {
        pair: Vec<f64>,
        seq: Vec<f64>,
        outer_pair: Vec<f64>,
    }
    let per_permutation: Vec<PermutationScores> = all_orders
        .par_iter()
        .map(|order| {
            let permuted: Vec<Vec<u8>> = site_chars
                .iter()
                .map(|row| order.iter().map(|&idx| row[idx]).collect())
                .collect();
            let pair = per_pair_best_scores(
                &permuted,
                &sites,
                &pair_stats,
                min_score,
                min_poly,
                min_length,
            );
            let seq = if find_outer_sequence {
                per_seq_best_outer_scores(
                    &outer_matches,
                    order,
                    &sites,
                    &outer_stats,
                    min_score,
                    min_poly,
                    min_length,
                )
            } else {
                vec![]
            };
            let outer_pair = if find_outer_pair {
                per_pair_best_outer_pair_scores(
                    &permuted,
                    &sites,
                    &outer_pair_stats,
                    min_score,
                    min_poly,
                    min_length,
                )
            } else {
                vec![]
            };
            PermutationScores {
                pair,
                seq,
                outer_pair,
            }
        })
        .collect();

    // raw_maxima_by_pair[p] collects that pair's own best-fragment-score
    // null sample across all permutations, keeping each pair's Gumbel fit
    // (below) based only on its own scores. Mixing different pairs' scores
    // together before fitting would be wrong: two pairs with different
    // lambda (e.g. one much more diverged than another) do not share a
    // single common location parameter just because they share a lambda
    // rescaling, so comparing "lambda_i * score_i" against "lambda_j *
    // score_j" across pairs is only valid once each pair's own K-dependent
    // location has *also* been accounted for -- which is exactly what
    // fitting the location per pair (below) does.
    let mut raw_maxima_by_pair: Vec<Vec<f64>> = vec![Vec::with_capacity(permutations); num_pairs];
    // raw_maxima_by_seq[k] is the analogous null sample for sequence k's
    // outer-sequence fragments, from the SAME permutations (GENECONV's own
    // docs: "GENECONV uses the same set of permutations for inner and outer
    // fragments").
    let mut raw_maxima_by_seq: Vec<Vec<f64>> = if find_outer_sequence {
        vec![Vec::with_capacity(permutations); n]
    } else {
        vec![]
    };
    // raw_maxima_by_outer_pair[p] is the analogous null sample for outer-
    // pair fragments, again from the SAME permutations.
    let mut raw_maxima_by_outer_pair: Vec<Vec<f64>> = if find_outer_pair {
        vec![Vec::with_capacity(permutations); num_pairs]
    } else {
        vec![]
    };
    for perm in per_permutation {
        for (pair_idx, score) in perm.pair.into_iter().enumerate() {
            raw_maxima_by_pair[pair_idx].push(score);
        }
        if find_outer_sequence {
            for (seq_idx, score) in perm.seq.into_iter().enumerate() {
                raw_maxima_by_seq[seq_idx].push(score);
            }
        }
        if find_outer_pair {
            for (pair_idx, score) in perm.outer_pair.into_iter().enumerate() {
                raw_maxima_by_outer_pair[pair_idx].push(score);
            }
        }
    }

    // Per-pair method-of-moments fit of the Gumbel location from that
    // pair's own permutation-null best scores, normalized by its own
    // (permutation-invariant) lambda. See module docs for the statistical
    // background.
    let pair_location: Vec<Option<f64>> = pairs
        .iter()
        .zip(raw_maxima_by_pair.iter())
        .map(|(&(i, j), raw_scores)| {
            let lambda = pair_stats[i][j]?.lambda?;
            if raw_scores.len() < 2 {
                return None;
            }
            let mean =
                raw_scores.iter().map(|&s| lambda * s).sum::<f64>() / raw_scores.len() as f64;
            Some(mean - EULER_GAMMA)
        })
        .collect();

    let seq_location: Vec<Option<f64>> = if find_outer_sequence {
        (0..n)
            .map(|k| {
                let lambda = outer_stats[k].lambda?;
                let raw_scores = &raw_maxima_by_seq[k];
                if raw_scores.len() < 2 {
                    return None;
                }
                let mean =
                    raw_scores.iter().map(|&s| lambda * s).sum::<f64>() / raw_scores.len() as f64;
                Some(mean - EULER_GAMMA)
            })
            .collect()
    } else {
        vec![]
    };

    let outer_pair_location: Vec<Option<f64>> = if find_outer_pair {
        pairs
            .iter()
            .zip(raw_maxima_by_outer_pair.iter())
            .map(|(&(i, j), raw_scores)| {
                let lambda = outer_pair_stats[i][j]?.lambda?;
                if raw_scores.len() < 2 {
                    return None;
                }
                let mean =
                    raw_scores.iter().map(|&s| lambda * s).sum::<f64>() / raw_scores.len() as f64;
                Some(mean - EULER_GAMMA)
            })
            .collect()
    } else {
        vec![]
    };

    let num_identities = num_pairs
        + if find_outer_sequence { n } else { 0 }
        + if find_outer_pair { num_pairs } else { 0 };
    let permutation_denom = (permutations + 1) as f64;
    fragments
        .into_iter()
        .filter_map(|frag| {
            let (lambda, location, raw_scores): (Option<f64>, Option<f64>, &Vec<f64>) =
                match frag.identity {
                    FragmentIdentity::Pair(pair_idx) => {
                        let (i, j) = pairs[pair_idx];
                        (
                            pair_stats[i][j].and_then(|stats| stats.lambda),
                            pair_location[pair_idx],
                            &raw_maxima_by_pair[pair_idx],
                        )
                    }
                    FragmentIdentity::OuterSeq(seq_idx) => (
                        outer_stats[seq_idx].lambda,
                        seq_location[seq_idx],
                        &raw_maxima_by_seq[seq_idx],
                    ),
                    FragmentIdentity::OuterPair(pair_idx) => {
                        let (i, j) = pairs[pair_idx];
                        (
                            outer_pair_stats[i][j].and_then(|stats| stats.lambda),
                            outer_pair_location[pair_idx],
                            &raw_maxima_by_outer_pair[pair_idx],
                        )
                    }
                };
            let pvalue = match (lambda, location) {
                (Some(lambda), Some(location)) => {
                    let normalized_score = lambda * frag.score;
                    let ka = gumbel_survival(normalized_score - location);
                    (ka * num_identities.max(1) as f64).min(1.0)
                }
                _ => {
                    // Fall back to the empirical permutation-count p-value
                    // (using this same identity's own null sample) when the
                    // Karlin-Altschul asymptotics aren't applicable (e.g. a
                    // degenerate pair/sequence with no valid negative-drift
                    // rate, or too few permutations to fit a location).
                    let count = raw_scores.iter().filter(|&&m| m >= frag.score).count();
                    (count as f64 + 1.0) / permutation_denom
                }
            };
            if pvalue > max_pvalue {
                return None;
            }
            let (rec, parents) = match frag.identity {
                FragmentIdentity::Pair(pair_idx) => {
                    let (i, j) = pairs[pair_idx];
                    (names[i].clone(), vec![names[j].clone(), "-".to_string()])
                }
                FragmentIdentity::OuterSeq(seq_idx) => (
                    names[seq_idx].clone(),
                    vec!["-".to_string(), "-".to_string()],
                ),
                FragmentIdentity::OuterPair(pair_idx) => {
                    let (i, j) = pairs[pair_idx];
                    (names[i].clone(), vec![names[j].clone(), names[j].clone()])
                }
            };
            Some((rec, parents, frag.start, frag.end, format!("{pvalue:.5}")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_pruning_keeps_distinct_regions() {
        let fragments = vec![(10.0, 1, 10), (9.0, 5, 15), (8.0, 20, 30), (7.0, 25, 35)];
        let kept = select_non_overlapping(fragments, 1);
        assert_eq!(kept, vec![(10.0, 1, 10), (8.0, 20, 30)]);
    }

    #[test]
    fn seq_uniqueness_marks_unique_bases() {
        // 3 sequences, 4 sites (already projected to polymorphic sites):
        //   seq0: A A A A
        //   seq1: A C A T
        //   seq2: A C G T
        // site 0: all agree -> none unique
        // site 1: seq0='A' (unique); seq1='C' and seq2='C' agree -> neither unique
        // site 2: seq0='A' and seq1='A' agree -> neither unique; seq2='G' (unique)
        // site 3: seq0='A' (unique); seq1='T' and seq2='T' agree -> neither unique
        let site_chars: Vec<Vec<u8>> = vec![b"AAAA".to_vec(), b"ACAT".to_vec(), b"ACGT".to_vec()];
        let unique0 = seq_uniqueness(&site_chars, 0);
        assert_eq!(unique0, vec![false, true, false, true]);
        let unique1 = seq_uniqueness(&site_chars, 1);
        assert_eq!(unique1, vec![false, false, false, false]);
        let unique2 = seq_uniqueness(&site_chars, 2);
        assert_eq!(unique2, vec![false, false, true, false]);
    }

    #[test]
    fn geneconv_scan_finds_outer_sequence_fragments_by_default() {
        // A hand-built alignment where sequence 0 has a long run of sites
        // where it is unique (differs from both other sequences, which
        // agree with each other), flanked by sites where all three agree.
        // This should produce a candidate outer-sequence fragment for
        // sequence 0, reported with the `["-", "-"]` parents sentinel.
        let names = vec!["S0".to_string(), "S1".to_string(), "S2".to_string()];
        let common = "AAAAAAAAAA";
        let unique_run = "GGGGGGGGGG";
        let s1_s2_tail = "TTTTTTTTTT";
        let s0 = format!("{common}{unique_run}{common}");
        let s1 = format!("{common}{s1_s2_tail}{common}");
        let s2 = format!("{common}{s1_s2_tail}{common}");
        let seqs = vec![s0.into_bytes(), s1.into_bytes(), s2.into_bytes()];
        let result = geneconv_scan_impl(
            names, seqs, 0.0, false, 1, 2, 2.0, 1, 0, 1, true, false, 1.0,
        );
        let has_outer_for_s0 = result
            .iter()
            .any(|(rec, parents, _start, _end, _pvalue)| rec == "S0" && parents == &["-", "-"]);
        assert!(
            has_outer_for_s0,
            "expected an outer-sequence fragment for S0, got: {result:?}"
        );
    }

    #[test]
    fn geneconv_scan_finds_no_outer_fragments_by_default_flags() {
        // find_outer_sequence=false, find_outer_pair=false: only inner
        // fragments should appear, i.e. no fragment should use either the
        // outer-sequence ["-", "-"] sentinel or the outer-pair
        // [name, name] (duplicated) sentinel.
        let names = vec!["S0".to_string(), "S1".to_string(), "S2".to_string()];
        let common = "AAAAAAAAAA";
        let unique_run = "GGGGGGGGGG";
        let s1_s2_tail = "TTTTTTTTTT";
        let s0 = format!("{common}{unique_run}{common}");
        let s1 = format!("{common}{s1_s2_tail}{common}");
        let s2 = format!("{common}{s1_s2_tail}{common}");
        let seqs = vec![s0.into_bytes(), s1.into_bytes(), s2.into_bytes()];
        let result = geneconv_scan_impl(
            names, seqs, 0.0, false, 1, 2, 2.0, 1, 0, 1, false, false, 1.0,
        );
        for (_rec, parents, _start, _end, _pvalue) in &result {
            assert_ne!(parents, &["-", "-"], "unexpected outer-sequence fragment");
            assert_ne!(parents[0], parents[1], "unexpected outer-pair fragment");
        }
    }

    #[test]
    fn geneconv_scan_finds_outer_pair_fragments_when_enabled() {
        // A hand-built alignment where sequences 0 and 1 DIFFER over a long
        // run (flanked by sites where they agree), which should produce a
        // candidate outer-pair fragment for that pair, reported with the
        // `[name, name]` (duplicated) parents sentinel. Sequence 2 exists
        // just to keep the alignment non-trivial.
        let names = vec!["S0".to_string(), "S1".to_string(), "S2".to_string()];
        let agree = "AAAAAAAAAA";
        let differ_run_a = "GGGGGGGGGG";
        let differ_run_b = "TTTTTTTTTT";
        let s0 = format!("{agree}{differ_run_a}{agree}");
        let s1 = format!("{agree}{differ_run_b}{agree}");
        let s2 = format!("{agree}{agree}{agree}");
        let seqs = vec![s0.into_bytes(), s1.into_bytes(), s2.into_bytes()];
        let result = geneconv_scan_impl(
            names, seqs, 0.0, false, 1, 2, 2.0, 1, 0, 1, false, true, 1.0,
        );
        let has_outer_pair = result
            .iter()
            .any(|(rec, parents, _start, _end, _pvalue)| rec == "S0" && parents == &["S1", "S1"]);
        assert!(
            has_outer_pair,
            "expected an outer-pair fragment for S0/S1, got: {result:?}"
        );
    }
}
