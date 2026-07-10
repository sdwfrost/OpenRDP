import random
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import norm

from .common import identify_recombinant, find_parent, find_dist
from . import backend


@lru_cache(maxsize=None)
def _z_cut_for_num_windows(num_windows):
    """
    Cached `norm.ppf(1 - 0.05/num_windows)` (a Bonferroni-corrected z-score
    cutoff). `num_windows` is always a small integer (an integer division of
    two alignment-derived lengths), so the same handful of values recur
    across every call to `find_interval`/`find_signal` for a given
    alignment/config -- profiling on a 15-sequence/3000bp synthetic
    alignment found `norm.ppf` being called ~137,000 times (via
    `find_interval`, itself called from `find_signal`'s loop over every
    candidate interval) with IDENTICAL arguments each time, costing ~9s of
    a ~32s full-methods run (scipy's `ppf` has substantial fixed overhead
    per call: `argsreduce`, `broadcast_arrays`, etc., not related to this
    being computationally hard). Caching removes essentially all of that
    cost the first time each distinct `num_windows` value is seen.
    """
    return norm.ppf(1 - (0.05 / num_windows))


# Which of the 5 "shapes" (equality-partition block-size patterns of the 4
# sequences at a column) each of the 15 elementary Siscan pattern indices
# belongs to: 0 = all-distinct, 1 = exactly-one-pair (6 patterns), 2 = two
# disjoint pairs (3 patterns), 3 = one-triple-plus-singleton (4 patterns),
# 4 = all-four-equal. See `analytic_null_moments`'s doc comment in
# src/siscan.rs for the full derivation this mirrors.
_SISCAN_SHAPE_OF = [0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4]
# Number of distinct labeled patterns sharing each shape (Bell(4) = 15).
_SISCAN_SHAPE_SIZE = [1.0, 6.0, 3.0, 4.0, 1.0]


def _siscan_sum_from_pattern_probs(p):
    """f64 analogue of `Siscan.sum_pattern_counts`, applied to a per-shape
    probability vector instead of integer counts (see
    `_siscan_analytic_null_moments`)."""
    return [
        p[1] + p[6] + p[7],
        p[2] + p[5] + p[8],
        p[3] + p[4] + p[9],
        p[1] + p[7] + p[10] + p[11],
        p[2] + p[8] + p[10] + p[12],
        p[3] + p[9] + p[11] + p[12],
        p[4] + p[9] + p[10] + p[13],
        p[5] + p[8] + p[11] + p[13],
        p[6] + p[7] + p[12] + p[13],
    ]


def _siscan_analytic_null_moments(true_counts):
    """
    Pure-Python port of the Rust `analytic_null_moments` exact-moment
    derivation (see the doc comment on `analytic_null_moments` in
    `src/siscan.rs` for the full proof). Used as the fallback null
    distribution computation when the Rust extension is unavailable, so
    both backends always agree and this path no longer needs a
    permutation-sampling loop -- previously O(scan_perm_num * window_size)
    per window/triplet, now O(1) given the true pattern counts (which are
    already computed for the observed value).

    Returns (pat_mean, pat_var, sum_mean, sum_var): the exact mean and
    variance of each of the 15 elementary pattern counts and 9 summed
    ("signal") categories under Siscan's independent per-column random
    permutation null model.
    """
    n_shapes = [0.0] * 5
    for k in range(15):
        n_shapes[_SISCAN_SHAPE_OF[k]] += true_counts[k]

    p_shapes = [[0.0] * 15 for _ in range(5)]
    p_shapes[0][0] = 1.0
    for k in range(1, 7):
        p_shapes[1][k] = 1.0 / _SISCAN_SHAPE_SIZE[1]
    for k in range(7, 10):
        p_shapes[2][k] = 1.0 / _SISCAN_SHAPE_SIZE[2]
    for k in range(10, 14):
        p_shapes[3][k] = 1.0 / _SISCAN_SHAPE_SIZE[3]
    p_shapes[4][14] = 1.0

    pat_mean = [0.0] * 15
    pat_var = [0.0] * 15
    sum_mean = [0.0] * 9
    sum_var = [0.0] * 9
    for s in range(5):
        n = n_shapes[s]
        if n == 0.0:
            continue
        for k in range(15):
            p = p_shapes[s][k]
            pat_mean[k] += n * p
            pat_var[k] += n * p * (1.0 - p)
        p_sum = _siscan_sum_from_pattern_probs(p_shapes[s])
        for j in range(9):
            p = p_sum[j]
            sum_mean[j] += n * p
            sum_var[j] += n * p * (1.0 - p)
    return pat_mean, pat_var, sum_mean, sum_var


class Siscan:
    def __init__(self, align, win_size=30, step_size=20, strip_gaps=True, pvalue_perm_num=100,
                 scan_perm_num=100, max_pvalue=0.05, settings=None, 
                 ref_align=None, verbose=False):
        """
        Constructs a Siscan object
        :param win_size: the size of the sliding window
        :param step_size: the step size of the sliding window
        :param strip_gaps: Strip gaps or keep gaps
        :param pvalue_perm_num: p-value permutation number
        :param scan_perm_num: number of permutations of the scans
        :param random_seed: the random seed
        """
        self.align = align
        if settings:
            self.set_options_from_config(settings)
            self.validate_options(align)
        else: # pragma: no cover
            self.win_size = win_size
            self.step_size = step_size
            self.strip_gaps = strip_gaps
            self.pvalue_perm_num = pvalue_perm_num
            self.scan_perm_num = scan_perm_num
            self.max_pvalues = max_pvalue

        self.raw_results = []
        self.results = []
        self.name = 'siscan'

    def set_options_from_config(self, settings):
        """
        Set the parameters of Siscan from the  config file
        :param settings: a dictionary of settings
        """
        self.win_size = int(settings['win_size'])
        self.step_size = int(settings['step_size'])
        self.max_pvalues = abs(float(settings['max_pvalue']))

        if settings['strip_gaps'] == 'True':
            self.strip_gaps = True
        else:
            self.strip_gaps = False

        self.pvalue_perm_num = int(settings['pvalue_perm_num'])
        self.scan_perm_num = int(settings['scan_perm_num'])
        self.random_seed = int(settings.get('random_seed', 3))

    def validate_options(self, align):
        """
        Check if the options from the config file are valid
        If the options are invalid, the default value will be used instead
        """
        if self.win_size < 0 or self.win_size > align.shape[1]:
            print("Invalid option for 'win_size'.\nUsing default value (200) instead.")
            self.win_size = 200

        if self.step_size < 0 or self.step_size >= self.win_size or self.step_size > align.shape[1]:
            print("Invalid option for 'step_size'.\nUsing default value (20) instead.")
            self.step_size = 20

        if self.pvalue_perm_num <= 0:
            print("Invalid option for 'pvalue_perm_num'.\nUsing default value (1000) instead.")
            self.pvalue_perm_num = 1000

        if self.scan_perm_num <= 0:
            print("Invalid option for 'scan_perm_num'.\nUsing default value (100) instead.")
            self.scan_perm_num = 100

    @staticmethod
    def count_patterns(seq_array):
        return backend.siscan_count_patterns(seq_array)

    @staticmethod
    def sum_pattern_counts(pat_counts):
        """
        Sum counts where 2 sequences are identical
        :param pat_counts: vector of counts corresponding to each pattern
        :return: vector of summed counts
        """
        sum_pat_counts = [0, 0, 0, 0, 0, 0, 0, 0, 0]

        sum_pat_counts[0] = pat_counts[1] + pat_counts[6] + pat_counts[7]  # 2 + 7 + 8
        sum_pat_counts[1] = pat_counts[2] + pat_counts[5] + pat_counts[8]  # 3 + 6 + 9
        sum_pat_counts[2] = pat_counts[3] + pat_counts[4] + pat_counts[9]  # 4 + 5 + 10
        sum_pat_counts[3] = pat_counts[1] + pat_counts[7] + pat_counts[10] + pat_counts[11]  # 2 + 8 + 11 + 12
        sum_pat_counts[4] = pat_counts[2] + pat_counts[8] + pat_counts[10] + pat_counts[12]  # 3 + 9 + 11 + 13
        sum_pat_counts[5] = pat_counts[3] + pat_counts[9] + pat_counts[11] + pat_counts[12]  # 4 + 10 + 12 + 13
        sum_pat_counts[6] = pat_counts[4] + pat_counts[9] + pat_counts[10] + pat_counts[13]  # 5 + 10 + 11 + 14
        sum_pat_counts[7] = pat_counts[5] + pat_counts[8] + pat_counts[11] + pat_counts[13]  # 6 + 9 + 12 + 14
        sum_pat_counts[8] = pat_counts[6] + pat_counts[7] + pat_counts[12] + pat_counts[13]  # 7 + 8 + 13 + 14

        return sum_pat_counts

    def find_interval(self, ind, maj, close, ps):
        """
        close, major/major zlist
        maj, major/minor zlist
        ind of list to start looking
        ps int, ind of which p/s on the array of maj is the one we care about
        """
        z_cut = _z_cut_for_num_windows(len(close) // self.win_size)
        # Cache the length once instead of calling `len(maj)` on every loop
        # iteration -- `len()` on a numpy array is O(1), but this loop can
        # run thousands of times per triplet, so even the small per-call
        # dispatch overhead adds up (measured ~25.7 million `len()` calls
        # across a real 20-sequence/1140-triplet profiling run).
        maj_len = len(maj)
        end = ind
        while True:
            if end >= maj_len:
                break
            if maj[end][ps] and close[end][ps]:
                if maj[end][ps] > close[end][ps] and maj[end][ps] > z_cut:
                    end += 1
                else:
                    break
            else:
                break

        return ind, end - 1


    def find_signal(self, close, maj1, maj2, signal):
        """
        close is the list of p/s of the two most related
        maj1/maj2 is the list of pattern/sum set of related to non related
        signal, index used in see which set is maj/min

        return list of indexes that matter, ind is the pattern/sum that matters
        """
        # use f1 and f2 to keep the intervals where it is found to be significant
        m1_intervals, m2_intervals = [], []
        z_cut = _z_cut_for_num_windows(len(self.align[0]) // self.step_size)
        # Cache once instead of calling `len(close)` on every loop
        # iteration below (see the matching comment in `find_interval`).
        close_len = len(close)
        # check per pattern/sum
        for ps in range(4):

            ind, ind2 = 0, 0
            while ind < close_len:
                
                value = maj1[ind][ps]

                # if any pattern for the minor and major is greater than major major
                if value:
                    if value > close[ind][ps] and value > z_cut:
                        # in this case `i` is the index of the pattern of importance
                        start, new = self.find_interval(ind, maj1, close, ps)
                        # `find_interval` can return `new < start` (a
                        # degenerate/empty interval) when the very first
                        # position already fails its own internal
                        # `maj[end][ps] and close[end][ps]` truthiness
                        # check (e.g. `close[ind][ps] == 0.0` exactly).
                        # Before the exact analytic null-distribution
                        # formula (see `_siscan_analytic_null_moments`),
                        # Monte-Carlo-sampled z-scores essentially never
                        # landed on exactly 0.0, so this case was
                        # vanishingly rare; the exact formula can and does
                        # produce exact 0.0 (or exactly-tied) z-scores
                        # routinely. Previously, `ind = new` (`new ==
                        # ind - 1` here) followed by the loop's own `ind +=
                        # 1` silently undid itself, re-testing the SAME
                        # `ind` forever (an infinite loop appending
                        # duplicate degenerate intervals). Only advance
                        # `ind` to a genuine, non-degenerate interval's end;
                        # otherwise just fall through to the unconditional
                        # `ind += 1` below to guarantee forward progress.
                        if new >= start:
                            ps_fin = self.get_ps(signal, 0, ps) # identifier for later use to optimize shuffling (ok, upon further checking it's super slow still here)
                            m1_intervals.append((start, new, signal, ps_fin)) # which pattern/sum, and starting index and ending index of the recombinant region
                            ind = new # so we don't keep adding them back and forth
                ind += 1

            while ind2 < close_len:
                # do again with maj2
                value = maj2[ind2][ps]
                if value:
                    if value > close[ind2][ps] and value > z_cut:
                        start2, new2 = self.find_interval(ind2, maj2, close, ps)
                        # See the matching comment above `find_interval`
                        # call for maj1: guard against the same
                        # non-advancing-interval infinite loop.
                        if new2 >= start2:
                            ps_fin = self.get_ps(signal, 1, ps)
                            m2_intervals.append((start2, new2, signal, ps_fin))
                            ind2 = new2
                ind2 += 1

        return m1_intervals, m2_intervals        

    
    def adjust_nt_f(self, eq1, eq2, diff, start, end):
        """
        adjust the range of nucleotide positions to match the significant patterns for start
        
        eq1/eq2 are the triplet.sequences that we want to equal one another
        diff is the sequence that we want to be different
        start int, is the start index of the nucleotide sequences
        end int, is the end index of window 
        """
        while start < end:
            if eq1[start] == eq2[start] and eq1[start] != diff[start]:
                return start
            start += 1
        return start # assumes that it's on the same window

    def adjust_nt_r(self, eq1, eq2, diff, start, end):
        """
        same as above, just other way
        """
        while start > end:
            if eq1[start] == eq2[start] and eq1[start] != diff[start]:
                return start
            start -= 1
        return start 

    def shuffle(self, parent1, parent2, recombinant, out, ps_ind):
        """
        recalculate the value of pattern and sum counts for the window by regenerating a null distribution

        parent1, parent2, strings of the window for the sequence that are most related
        recombinant, string of the window of the recombinant
        out, string of outlier sequence
        ps, (true/false, index), index of the pattern/sum we care about. T = pattern, F = sum
        ind, int, second index is which one that matters
        
        return zscore for the final p-value
        """

        # Since the null distribution is now computed exactly (see
        # `_siscan_analytic_null_moments`'s doc comment / `src/siscan.rs`'s
        # `analytic_null_moments`), the Rust kernel no longer needs
        # `scan_perm_num` permutations worth of sampling and is always
        # cheap and exact, regardless of `scan_perm_num`'s value -- so it
        # is always preferred when available (the old `>= 50` threshold
        # existed only to skip Monte-Carlo-sampling FFI overhead for tiny
        # permutation counts, which no longer applies).
        rust_zscore = backend.siscan_shuffle_zscore(
            parent1, parent2, recombinant, out, ps_ind, self.scan_perm_num, 1
        )
        if rust_zscore is not None:
            return rust_zscore

        #TODO find a way to not calculate all numbers and just find the one you care about
        seqs = [parent1, parent2, recombinant, out]
        seqs = list(map(np.array, seqs))
        ps, ind = ps_ind

        p = self.count_patterns(seqs)
        pat_mean, pat_var, sum_mean, sum_var = _siscan_analytic_null_moments(p)
        if ps:
            true_val = p[ind]
            mean, variance = pat_mean[ind], pat_var[ind]
        else:
            s = self.sum_pattern_counts(p)
            true_val = s[ind]
            mean, variance = sum_mean[ind], sum_var[ind]

        sd = variance ** 0.5
        if sd == 0:
            return float('nan')
        return (true_val - mean) / sd


    def get_ps(self, signal, ind, lr):
        """
        get a tuple that works as an identifier for if it is a sum or a pattern, and which one

        signal, int, denotes which seq_X_Y was used in self.execute() in the signal_orders list
        lr, int, determines which min_maj combo was used in self.find_signal() 0 should be min1, 1 should be min2
        ind, int, index of position the pattern that denotes how X = Y ~ Z (so which position in seq_X_Y)
        
        return: (True/False denoting Pattern/Sum, index of the position that matter)
        """
        
        seq_1_2 = [(True, 2), (True, 7), (False, 0), (False, 3)]
        seq_1_3 = [(True, 2), (True, 8), (False, 4), (False, 5)]
        seq_2_3 = [(True, 4), (True, 9), (False, 2), (False, 6)]

        signal_orders = [
            (seq_1_2, seq_1_3),  # min == 0 2==3
            (seq_2_3, seq_1_2),  # min == 1 1==3
            (seq_1_3, seq_2_3)   # min == 2 1==2
        ]
        return signal_orders[signal][ind][lr]


    def execute(self, triplet, tree, random_seed):
        """
        Do Sister-scanning as described in Gibbs, Armstrong, and Gibbs (2000), using a randomized 4th sequence
        updated with notes from Darren on how RDP4/5 works
        :param triplet: a triplet object
        :param tree: node object from upgma
        :param random_seed: random seed for permuations
        """
        random.seed(random_seed)
        np.random.seed(random_seed)

        # Create the fourth sequence through horizontal randomization.
        # `.copy()` is required here: `triplet.sequences[selected_seq]` is a
        # numpy VIEW into the shared `triplet.sequences` array (basic
        # integer indexing on the first axis doesn't copy), so
        # `np.random.shuffle(out)` without a copy silently shuffles that
        # row of `triplet.sequences` IN PLACE. Since `Scanner.run_scans`'s
        # per-triplet loop runs Siscan and then Chimaera/RDP on the SAME
        # `Triplet` object (dict order: bootscan, maxchi, siscan, chimaera,
        # ..., rdp), this was corrupting one of the three real sequences
        # Chimaera/RDP received for every triplet where Siscan ran first --
        # a genuine, previously-undetected bug (not merely a quirk), found
        # while validating this class's new bulk `execute_all` path (which
        # doesn't share this problem, since it builds its own local `out`
        # array from `self.align` and never touches `Triplet` objects) gave
        # different RDP results than the old per-triplet loop on
        # tests/long.fasta. Fixed at the source so the (still-used, e.g. by
        # the MPI code path) per-triplet `execute` no longer corrupts
        # whichever triplet it runs on for methods executed afterward.
        selected_seq = random.choice((0, 1, 2))
        out = triplet.sequences[selected_seq].copy()
        np.random.shuffle(out)

        window_scores = backend.siscan_window_zscores(
            triplet.sequences, out, triplet.sequences.shape[1], self.win_size,
            self.step_size, self.scan_perm_num, random_seed,
        )
        if window_scores is not None:
            z_pattern_values, z_sum_values = window_scores
        else:
            # Initialize list to map z_values to window positions. Use 0.0
            # (not None) as the "not yet computed" sentinel: downstream
            # `find_interval`/`find_signal`'s `if value:` checks treat 0.0
            # and None identically (both falsy), but 0.0 lets the whole
            # structure be converted to a plain numeric numpy array below
            # without a separate None-handling pass.
            z_pattern_values = [[0.0 for i in range(14)] for j in range(triplet.sequences.shape[1])]
            z_sum_values = [[0.0 for i in range(9)] for j in range(triplet.sequences.shape[1])]

            # Based on leading edge of the window
            for window in range(0, self.align.shape[1], self.step_size):
                win_end = window + self.win_size
                
                # shouldn't run if it doesn't get plotted
                # TODO check if this is the right way to handle it and not to just put at end
                if (window + win_end)//2 >= len(z_pattern_values):
                    continue

                # Label sequences
                a = triplet.sequences[0][window: win_end]
                b = triplet.sequences[1][window: win_end]
                c = triplet.sequences[2][window: win_end]
                d = out[window: win_end]

                # (1) Count number of positions within a window that conform to each pattern
                seq_array = np.array([a, b, c, d])
                pat_counts = self.count_patterns(seq_array)

                # (2) Sum counts where 2 sequences are identical 
                # RDP5 does 2 and three together along with permutations
                sum_pat_counts = self.sum_pattern_counts(pat_counts)

                # (4) Exact analytic null-distribution moments (see
                # `_siscan_analytic_null_moments`'s doc comment /
                # `analytic_null_moments` in src/siscan.rs for the
                # derivation) replace what used to be a
                # `scan_perm_num`-sample per-window Monte Carlo loop here,
                # so this (Rust-unavailable) fallback path stays exact and
                # consistent with the Rust kernel, and no longer pays
                # O(scan_perm_num * win_size) per window.
                pat_mean, pat_var, sum_mean, sum_var = _siscan_analytic_null_moments(pat_counts)

                # (5) Calculate Z-scores for each pattern and sum of patterns for each window, position should be middle of window
                z_pat_counts = [0 for i in pat_counts]
                for num, value in enumerate(pat_counts): # if none it will give error
                    sd = pat_var[num] ** 0.5
                    if sd == 0:
                        continue
                    z_pat_counts[num] = (value - pat_mean[num]) / sd

                z_sum_counts = [0 for i in sum_pat_counts]
                for num, value in enumerate(sum_pat_counts):
                    sd = sum_var[num] ** 0.5
                    if sd == 0:
                        continue
                    z_sum_counts[num] = (value - sum_mean[num]) / sd

                # update to total by middle of window
                z_pattern_values[(window + win_end)//2] = z_pat_counts
                z_sum_values[(window + win_end)//2] = z_sum_counts

        # extract the patterns and sums according to which patterns are describing each pattern
        # Vectorized with numpy instead of a per-position Python loop:
        # profiling on a real 20-sequence/2688bp alignment (1140 triplets)
        # found this loop's own overhead costing ~3.7s of Siscan's total
        # runtime (`Siscan.execute`'s own tottime was the single largest
        # contributor in the whole 7-method pipeline after the analytic
        # null-distribution fix eliminated the Monte Carlo permutation
        # cost). `z_pattern_values`/`z_sum_values` are always plain
        # (align_len x 15)/(align_len x 9) numeric arrays at this point
        # (never `None`, see the fallback branch's initialization above),
        # so column-selecting via numpy fancy indexing replaces the
        # Python-level per-row list construction entirely.
        z_pattern_arr = np.asarray(z_pattern_values, dtype=float)
        z_sum_arr = np.asarray(z_sum_values, dtype=float)
        # `.tolist()` converts back to plain nested Python lists: the
        # downstream `find_signal`/`find_interval` scan one scalar element
        # at a time in a `while` loop (not a vectorizable access pattern),
        # and per-element numpy scalar indexing (`arr[i][j]`) has enough
        # overhead of its own that it was measurably SLOWER there than
        # plain Python list indexing -- confirmed via profiling (keeping
        # these as numpy arrays regressed `find_signal`'s own time from
        # ~3.1s to ~3.6s on the real 20-sequence benchmark). This keeps the
        # numpy-vectorized construction win above without paying that cost.
        seq_1_2 = np.column_stack((
            z_pattern_arr[:, 2], z_pattern_arr[:, 7], z_sum_arr[:, 0], z_sum_arr[:, 3],
        )).tolist()  # p2/8, s1/4, 1==2
        seq_1_3 = np.column_stack((
            z_pattern_arr[:, 2], z_pattern_arr[:, 8], z_sum_arr[:, 4], z_sum_arr[:, 5],
        )).tolist()  # p3/9, s5/6, 1==3
        seq_2_3 = np.column_stack((
            z_pattern_arr[:, 4], z_pattern_arr[:, 9], z_sum_arr[:, 2], z_sum_arr[:, 6],
        )).tolist()  # p5/10, s3/7, 2==3

        # DEBUGGING
        # with open('siscan.json', 'w') as file:
        #     json.dump([seq_1_2, seq_2_3, seq_1_3], file)

        # find major combination
        s1, s2, s3 = triplet.names
        names = [s1, s2, s3]
        parent1, parent2 = find_parent(s1, s2, s3, tree)

        for i in triplet.names:
            if not i in (parent1, parent2):
                recombinant = i

        # use this variable as indicator to see which group is major and which is minor        
        signal = names.index(recombinant)

        # functions input order is relative
        signal_orders = [
            (seq_2_3, seq_1_2, seq_1_3),  # min == 0 2==3
            (seq_1_3, seq_2_3, seq_1_2),  # min == 1 1==3
            (seq_1_2, seq_1_3, seq_2_3)   # min == 2 1==2
        ]

        x, y, z = signal_orders[signal]
        min1, min2 = self.find_signal(x, y, z, signal)

        for signals in [min1, min2]:
            for ind, (start, end, signal, lr) in enumerate(signals):
                a,b,c = triplet.sequences

                # TODO make sequence d an outgroup rather than randomized sequences of the three
                # this is a much cleaner way
                sequence_orders = [
                    (b, c, a),
                    (a, c, b),
                    (a, b, c)
                ]

                x, y, z = sequence_orders[signal]
                start = self.adjust_nt_f(x, y, z, start, end)
                end = self.adjust_nt_r(x, y, z, end, start)
                
                # if the window does not continue, don't draw new window and discard
                # TODO: in second thought, I have no idea if this is right or not, need to check
                if end == start:
                    continue 

                p_val = norm.sf(self.shuffle(x, y, z, out, lr))
                
                if p_val < 0.05/(len(range(0, self.align.shape[1], self.step_size))):
                    self.raw_results.append((recombinant, (parent1, parent2), start, end, p_val))

        return

    def execute_all(self, names, tree, random_seed):
        """
        Bulk equivalent of calling `execute` once per triplet: scans every
        `C(n, 3)` triplet combination in ONE Rust call
        (`backend.siscan_scan_all`), parallelized across all of them with
        Rayon, instead of paying this class's remaining per-triplet Python
        overhead (`find_signal`/numpy conversions/etc.) once per triplet
        from a Python loop. That per-triplet cost, multiplied by O(n^3)
        triplet growth, made Siscan prohibitively slow on real alignments
        with 100+ sequences (measured ~6.3ms/triplet even after this
        session's analytic-null-distribution and vectorization fixes; a
        232-sequence alignment's ~2.05 million triplets would take ~3.6
        hours at that rate). See `siscan_scan_all`'s doc comment in
        src/siscan.rs for the full port derivation and the exact
        per-triplet Python logic it mirrors.

        :param names: list of all sequence names in the alignment (not
            just one triplet's) -- self.align's rows correspond 1:1 to
            these in order.
        :param tree: root node object from upgma (same as `execute`'s
            `tree` parameter), used to precompute the pairwise
            patristic-distance matrix `common.find_dist` would otherwise
            recompute (via tree traversal) once per triplet.
        :param random_seed: same as `execute`'s `random_seed` -- used here
            to precompute the (triplet-content-independent) outgroup
            source index and shuffle permutation ONCE, since `execute`
            reseeds both Python's `random` and numpy's `RandomState` with
            this SAME value on every triplet call, and a Fisher-Yates
            shuffle's sequence of swaps depends only on the seed and
            array length, not content -- so both are constant across the
            whole scan (see `siscan_scan_all`'s doc comment for the
            empirical verification of this).

        Sets `self.raw_results` directly (matching `execute`'s
        `self.raw_results.append(...)` accumulation) and returns `True` on
        success. Returns `False` (leaving `self.raw_results` untouched) if
        the Rust extension isn't available, so callers can fall back to
        calling `execute` once per triplet instead.
        """
        align_len = self.align.shape[1]
        n = self.align.shape[0]

        # Precompute the full n x n patristic-distance matrix ONCE
        # (O(n^2) tree-traversal calls, reusing `common.find_dist`
        # unchanged) instead of `common.find_parent` recomputing 3 of
        # these per triplet via tree traversal (O(n^3) total).
        tree_dist = [0.0] * (n * n)
        for a in range(n):
            for b in range(a + 1, n):
                dist, _ = find_dist(tree, names[a], names[b])
                tree_dist[a * n + b] = dist
                tree_dist[b * n + a] = dist

        # Same RNG calls `execute` makes every triplet, just made ONCE:
        # `random.choice((0, 1, 2))` picks which triplet-local sequence
        # becomes the outgroup source, and shuffling the identity
        # permutation `np.arange(align_len)` (rather than an actual
        # sequence) captures the SAME position permutation
        # `np.random.shuffle` would apply to any array of this length,
        # since Fisher-Yates's swap sequence depends only on the RNG
        # draws (seed + length), never on content.
        random.seed(random_seed)
        np.random.seed(random_seed)
        selected_seq = random.choice((0, 1, 2))
        outgroup_perm = np.arange(align_len)
        np.random.shuffle(outgroup_perm)

        z_cut_find_signal = _z_cut_for_num_windows(align_len // self.step_size)
        z_cut_find_interval = _z_cut_for_num_windows(align_len // self.win_size)

        result = backend.siscan_scan_all(
            names, self.align, align_len, tree_dist, selected_seq, outgroup_perm.tolist(),
            self.win_size, self.step_size, z_cut_find_signal, z_cut_find_interval,
        )
        if result is None:
            return False
        self.raw_results = result
        return True
