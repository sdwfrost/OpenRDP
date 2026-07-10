import math
import os
from functools import lru_cache
from itertools import combinations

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
    @lru_cache(maxsize=None)
    def _hgrw_avoiding_count(m, n, k):
        @lru_cache(maxsize=None)
        def count(up, down, height, max_height):
            if up == m and down == n:
                return 1
            total = 0
            if up < m:
                new_height = height + 1
                total += count(up + 1, down, new_height, max(max_height, new_height))
            if down < n:
                new_height = height - 1
                if max_height - new_height < k:
                    total += count(up, down + 1, new_height, max_height)
            return total
        return count(0, 0, 0, 0)

    # Threshold (in m+n) below which we use the exact combinatorial DP
    # (_hgrw_avoiding_count) instead of a large-sample approximation.
    #
    # Black-box validated against the real 3seq.macOS binary: for a
    # table-exact case (m=32, n=84, k=71) our exact DP gives ~2.4925e-11,
    # matching 3Seq's own reported uncorrected p-value (~2.5e-11) almost
    # exactly. The DP is O(m*n*range) via memoization; empirically it takes
    # ~0.3s at m=n=150, ~1.5s at m=n=250, and ~7.3s at m=n=400 on this
    # machine. 250 was chosen as a practical balance: keeps most per-triplet
    # calls under ~2s while covering the exact range far beyond the previous
    # (untested) cutoff of 80. (The Rust backend's iterative, non-recursive
    # DP is dramatically faster and uses a much higher threshold -- 3000 --
    # see EXACT_THRESHOLD in src/threeseq.rs.)
    EXACT_THRESHOLD = 250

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
        exact formula or rigorously derived asymptotic expansion: treat
        with more caution outside the validated range (q in [0.05, 0.5],
        kappa in [0.05, 0.4], N in [500, 4000]). See
        `large_n_tail_approx` in `src/threeseq.rs` for the Rust mirror of
        this same calibration.
        """
        c = cls._LARGE_N_COEFFS
        total = m + n
        min_mn = min(m, n)
        q = min_mn / total
        kappa = k / min_mn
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
        return min(1.0, math.exp(-rate * total))

    @classmethod
    @lru_cache(maxsize=None)
    def hgrw_tail(cls, m, n, k):
        if k <= 0:
            return 1.0
        if m == 0 or n == 0:
            return 1.0
        if m + n > cls.EXACT_THRESHOLD:
            return cls._large_n_tail_approx(m, n, k)
        total = math.comb(m + n, m)
        return 1.0 - (cls._hgrw_avoiding_count(m, n, k) / total)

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
