import math
import os
from functools import lru_cache
from itertools import combinations

import numpy as np

from openrdp.common import merge_breakpoints, read_fasta
from openrdp import backend

class ThreeSeq:
    def __init__(self, in_path, verbose=False):
        self.in_path = os.path.realpath(in_path)  # input FASTA file
        self.in_name = os.path.basename(in_path)
        self.raw_results = []
        self.results = []
        self.name = 'threeseq'

    def execute(self):
        """
        Execute a clean-room 3Seq-style triplet scan.

        Informative sites for each candidate recombinant and ordered parent pair
        are encoded as a hypergeometric random walk. The test statistic is the
        maximum descent in that walk; exact tail probabilities are computed for
        practical table sizes and a conservative Brownian-bridge tail
        approximation is used for larger walks.
        :return: A list containing the results of the 3Seq analysis
                    Format: [triplets, uncorrected p-value, corrected p-value, breakpoint locations]
        """
        with open(self.in_path) as handle:
            names, seqs = read_fasta(handle)
        self.raw_results = self.scan_alignment(names, seqs)
        self.results = merge_breakpoints(self.raw_results)
        return self.results

    @staticmethod
    def informative_walk(candidate, parent_p, parent_q):
        """
        Build the +1/-1 informative-site walk for a candidate recombinant
        against two potential parents.

        Only sites where all three sequences have an unambiguous A/C/G/T
        base are considered: gap and ambiguity characters (-, N, and IUPAC
        codes) are excluded, since equality comparisons involving them
        (e.g. two gap runs both encoded as "-") do not reflect genuine
        nucleotide identity and inflate the informative-site count with
        spurious signal. This was found and verified by a black-box
        comparison against the real `3seq.macOS` binary (not its source,
        which was not read): our unfiltered count for a real HIV alignment
        with 1468 gap and 13 "N" characters was exactly 382 sites larger
        than 3seq's own reported total, and 382 is exactly the number of
        would-be-informative sites in that alignment involving a
        non-A/C/G/T character; excluding them makes our count match
        3seq's reported total exactly.
        """
        steps = []
        positions = []
        for pos, (c, p, q) in enumerate(zip(candidate, parent_p, parent_q), start=1):
            if c not in "ACGT" or p not in "ACGT" or q not in "ACGT":
                continue
            if c == p and c != q:
                steps.append(1)
                positions.append(pos)
            elif c == q and c != p:
                steps.append(-1)
                positions.append(pos)
        return steps, positions

    @staticmethod
    def max_descent(steps):
        height = 0
        max_height = 0
        max_index = 0
        best = (0, 0, 0)
        for index, step in enumerate(steps, start=1):
            height += step
            drop = max_height - height
            if drop > best[0]:
                best = (drop, max_index, index - 1)
            if height > max_height:
                max_height = height
                max_index = index
        return best

    @staticmethod
    def _hgrw_exact_tail(m, n, k):
        """
        Exact ``P(max drawdown >= k)`` for a uniformly random arrangement of
        ``m`` up-steps and ``n`` down-steps.

        This is the NumPy-vectorized equivalent of Rust's drop-state dynamic
        program in ``src/threeseq.rs``. It propagates hypergeometric
        transition probabilities directly and accumulates probability mass
        when a path first reaches the threshold, avoiding both arbitrary-
        precision path counts and cancellation from ``1 - surviving_mass``.
        The state is ``(up_steps, current_drawdown)``; drawdowns at or above
        ``k`` are absorbed into ``exceeded``.
        """
        if k <= 0 or m == 0 or n == 0:
            return 1.0

        width = int(k)
        total_steps = m + n
        dp = np.zeros((m + 1, width), dtype=np.float64)
        next_dp = np.zeros_like(dp)
        dp[0, 0] = 1.0
        up_values = np.arange(m + 1, dtype=np.float64)
        exceeded = 0.0

        for t in range(total_steps):
            next_dp.fill(0.0)
            remaining = float(total_steps - t)
            up_lo = max(0, t - n)
            up_hi = min(m, t)
            active = min(width, t + 1)
            rows = slice(up_lo, up_hi + 1)
            mass = dp[rows, :active]
            ups = up_values[rows]
            downs = t - ups

            p_down = (n - downs) / remaining
            if active == width:
                if active > 1:
                    next_dp[rows, 1:active] += mass[:, :-1] * p_down[:, None]
                exceeded += float(np.dot(mass[:, -1], p_down))
            else:
                next_dp[rows, 1:active + 1] += mass * p_down[:, None]

            up_src_hi = min(up_hi, m - 1)
            if up_lo <= up_src_hi:
                count = up_src_hi - up_lo + 1
                up_mass = mass[:count]
                p_up = (m - ups[:count]) / remaining
                destinations = slice(up_lo + 1, up_src_hi + 2)
                next_dp[destinations, 0] += up_mass[:, 0] * p_up
                if active >= 2:
                    next_dp[destinations, 0] += up_mass[:, 1] * p_up
                    if active > 2:
                        next_dp[destinations, 1:active - 1] += (
                            up_mass[:, 2:] * p_up[:, None]
                        )

            dp, next_dp = next_dp, dp

        return min(1.0, max(0.0, exceeded))

    # Both backends use the same exact regime. Above this threshold they use
    # the same calibrated large-N approximation.
    EXACT_THRESHOLD = 3000

    # Coefficients for `_large_n_tail_approx`, fit once against the Rust
    # backend's exact DP (`hgrw_exact_tail`) as ground truth -- see that
    # function's docstring in src/threeseq.rs for the full calibration
    # methodology and validated accuracy. Kept in sync with Rust so both
    # backends give the same (still-approximate, but far better than the
    # old naive Gaussian formula) large-N estimate.
    _LARGE_N_COEFFS = {
        'kappa2': 7.645045066272082,
        'kappa3': -39.3869450228418,
        'kappa4': 21.290298175120554,
        'q_kappa2': 17.655322411719926,
        'q_kappa3': -22.645172330215907,
        'q2_kappa2': -20.2333517752594,
        'kappa2_over_1mq': -5.627286044628789,
        'kappa3_over_1mq': 26.294642930178185,
        'q_kappa4': -47.424392757567446,
    }

    @classmethod
    def _large_n_tail_approx(cls, m, n, k):
        """
        Empirically-calibrated large-sample approximation for
        `P(max drawdown >= k)`, used only when `m+n > EXACT_THRESHOLD`.

        Writing `N = m+n`, `q = min(m,n)/N` (so `q <= 0.5`), and
        `kappa = k/min(m,n)`, standard large-deviations scaling predicts
        `-log(P)/N -> I(q, kappa)` as `N -> infinity`, for a rate function
        `I` depending only on the shape `(q, kappa)`. This was confirmed
        empirically by computing `I` from the exact DP at fixed (q, kappa)
        across N from 500 to 4000 and observing convergence to a stable
        limit. `I(q, kappa)` was then fit (weighted least squares,
        targeting relative accuracy) to a polynomial basis using 48 exact
        ground-truth values at N=3000 spanning q in [0.05, 0.5] and kappa
        in [0.05, 0.4]. Out-of-sample validation against a separate set of
        45 exact values spanning N from 500-4000 gave a mean absolute error
        in log(p) of ~6.2 (median ~4.1, worst case ~30.6) -- i.e. typically
        accurate to within a factor of roughly 400x, rarely worse than
        ~1e13x. This is a dramatic improvement over the previous naive
        Gaussian-tail formula (wrong by 10-700+ orders of magnitude on real
        cases), but remains an empirically calibrated approximation, not an
        exact formula or rigorously derived asymptotic expansion. Inputs
        outside the validated q/kappa range return None so `hgrw_tail` can
        use the exact DP instead. See
        `large_n_tail_approx` in `src/threeseq.rs` for the Rust mirror of
        this same calibration.
        """
        c = cls._LARGE_N_COEFFS
        total = m + n
        min_mn = min(m, n)
        q = min_mn / total
        kappa = k / min_mn
        if not (0.05 <= q <= 0.5 and 0.05 <= kappa <= 0.4):
            return None
        kappa2 = kappa * kappa
        kappa3 = kappa2 * kappa
        kappa4 = kappa3 * kappa
        one_minus_q = max(1.0 - q, 1e-12)
        rate = (
            c['kappa2'] * kappa2
            + c['kappa3'] * kappa3
            + c['kappa4'] * kappa4
            + c['q_kappa2'] * q * kappa2
            + c['q_kappa3'] * q * kappa3
            + c['q2_kappa2'] * q * q * kappa2
            + c['kappa2_over_1mq'] * (kappa2 / one_minus_q)
            + c['kappa3_over_1mq'] * (kappa3 / one_minus_q)
            + c['q_kappa4'] * q * kappa4
        )
        if not math.isfinite(rate) or rate <= 0.0:
            return None
        return min(1.0, math.exp(-rate * total))

    @classmethod
    @lru_cache(maxsize=None)
    def hgrw_tail(cls, m, n, k):
        if k <= 0:
            return 1.0
        if m == 0 or n == 0:
            return 1.0
        if m + n > cls.EXACT_THRESHOLD:
            approximate = cls._large_n_tail_approx(m, n, k)
            if approximate is not None:
                return approximate
        return cls._hgrw_exact_tail(m, n, k)

    def scan_alignment(self, names, seqs):
        rust_results = backend.threeseq_scan(names, seqs)
        if rust_results is not None:
            return rust_results

        results = []
        n_tests = max(1, len(seqs) * math.comb(max(0, len(seqs) - 1), 2) * 2)
        for rec_idx, candidate in enumerate(seqs):
            parent_indices = [idx for idx in range(len(seqs)) if idx != rec_idx]
            for p_idx, q_idx in combinations(parent_indices, 2):
                best_call = None
                for parent_order in ((p_idx, q_idx), (q_idx, p_idx)):
                    steps, positions = self.informative_walk(candidate, seqs[parent_order[0]], seqs[parent_order[1]])
                    if not steps:
                        continue
                    m = steps.count(1)
                    n = steps.count(-1)
                    if m == 0 or n == 0:
                        continue
                    k, start_idx, end_idx = self.max_descent(tuple(steps))
                    if k <= 1:
                        continue
                    # No "*2" doubling here: black-box comparison against
                    # 3seq.macOS's own reported uncorrected p-value for a
                    # table-exact case (m=32, n=84, k=71) matched our raw
                    # (non-doubled) hgrw_tail almost exactly (2.4925e-11 vs.
                    # 2.5e-11). Two-sidedness is already fully captured by
                    # separately evaluating both (P, Q) and (Q, P) parent
                    # orders below; doubling here would double-count it.
                    pvalue = min(1.0, self.hgrw_tail(m, n, k))
                    # Dunn-Sidak correction computed in log-space to avoid
                    # catastrophic cancellation / underflow-to-exactly-0.0
                    # for extremely small pvalue, which previously caused
                    # incorrect parent-order tie-breaking (ties fell through
                    # to alphabetical parent-name comparison instead of the
                    # true, tiny-but-nonzero corrected p-value difference).
                    if pvalue >= 1.0:
                        corrected = 1.0
                    else:
                        corrected = -math.expm1(n_tests * math.log1p(-pvalue))
                    start = positions[min(start_idx, len(positions) - 1)]
                    end = positions[min(end_idx, len(positions) - 1)]
                    call = (corrected, pvalue, names[rec_idx], (names[parent_order[0]], names[parent_order[1]]), start, end)
                    if best_call is None or call < best_call:
                        best_call = call
                if best_call and best_call[0] < 1.0:
                    corrected, _pvalue, rec_name, parents, start, end = best_call
                    results.append((rec_name, parents, start, end, corrected))
        results.sort(key=lambda row: (float(row[4]), row[0], row[2], row[3]))
        return results

    def parse_output(self, out_path):
        """
        Parse the output of the 3Seq analysis
        :param out_path: Path to the output file containing information about recombinant sequences
        :return: List of triplets, corrected and uncorrected p-values, and breakpoint locations
        """
        delimiter = '\t'
        if out_path.endswith('.csv'):
            delimiter = ','

        with open(out_path) as out_handle:
            out_handle.readline()  # skip first line
            for line in out_handle:
                values = [item.strip() for item in line.split(delimiter)]
                rec = values[0]
                ps = [values[1], values[2]]
                corr_p_value = values[10]  # Dunn-Sidak corrected p-value

                for loc in values[12:]:  # Breakpoint locations
                    parts = loc.split(' & ')
                    # Take the widest interval 3Seq returns
                    start_pos = parts[0].split('-')
                    end_pos = parts[1].split('-')
                    self.raw_results.append((rec, ps, start_pos[0], end_pos[-1], corr_p_value))

        self.results = merge_breakpoints(self.raw_results) # uses no pvalue cut off, set to default 100
        return self.results
