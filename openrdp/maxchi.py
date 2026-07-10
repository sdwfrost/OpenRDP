import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import chi2 as chisq

from .common import calculate_chi2, identify_recombinant
from . import backend


class MaxChi:
    def __init__(self, align, max_pvalue=0.05, win_size=70, strip_gaps=True, fixed_win_size=True,
                 num_var_sites=None, frac_var_sites=None, settings=None, ref_align=None, verbose=False):
        """
        Constructs a MaxChi Object
        :param win_size: Size of the sliding window
        :param strip_gaps: Determines whether gaps are stripped or kept
        :param fixed_win_size: Determines the type of sliding window (fixed or variable)
        :param num_var_sites: The number of variable sites in a variable length sliding window
        :param frac_var_sites: The fraction of variable sites in a variable length sliding window
        """
        if settings:
            self.set_options_from_config(settings)
            self.validate_options(align)
        else:  # pragma: no cover
            self.max_pvalues = abs(float(max_pvalue))
            self.win_size = abs(int(win_size))
            self.strip_gaps = strip_gaps
            self.fixed_win_size = fixed_win_size
            self.num_var_sites = num_var_sites
            self.frac_var_sites = frac_var_sites

        self.align = align
        self.max_pvalue = self.max_pvalues
        if len(align[0]) < self.win_size:
            self.win_size = len(align[0])

        self.raw_results = []
        self.results = []
        self.name = 'maxchi'

    def set_options_from_config(self, settings):
        """
        Set the parameters of MaxChi from the config file
        :param settings: a dictionary of settings
        """
        self.win_size = abs(int(settings['win_size']))
        self.max_pvalues = abs(float(settings['max_pvalue']))

        if settings['strip_gaps'] == 'False':
            self.strip_gaps = False
        else:
            self.strip_gaps = True

        if settings['fixed_win_size'] == 'True':
            self.fixed_win_size = True
        else:
            self.fixed_win_size = False

        self.num_var_sites = abs(int(settings['num_var_sites']))
        self.frac_var_sites = abs(float(settings['frac_var_sites']))

    def validate_options(self, align):
        """
        Check if the options from the config file are valid
        If the options are invalid, the default value will be used instead
        """
        if self.win_size < 0 or self.win_size > align.shape[1]:
            print("Invalid option for 'win_size'.\nUsing default value (200) instead.")
            self.win_size = 200

        if self.max_pvalues <= 0 or self.max_pvalues > 1:
            print("Invalid option for 'max_pvalue'.\nUsing default value (0.05) instead.")
            self.max_pvalues = 0.05

        if self.num_var_sites < 0:
            print("Invalid option for 'num_var_sites'.\nUsing default value (70) instead.")
            self.num_var_sites = 70

        if self.frac_var_sites > 1 or self.frac_var_sites < 0:
            print("Invalid option for 'frac_var_sites'.\nUsing default value (0.1) instead.")
            self.frac_var_sites = 0.1

    def get_window_size(self, num_sites):
        """
        Determine the sliding window size for a pair, mirroring Chimaera's
        get_window_size (see chimaera.py) so that fixed_win_size=False behaves
        consistently across both methods.
        """
        if self.fixed_win_size:
            win_size = self.win_size
        elif num_sites > 1.5 * self.win_size:
            win_size = round(0.75 * num_sites)
        elif self.num_var_sites:
            win_size = self.num_var_sites
        else:
            win_size = round(self.frac_var_sites * num_sites)

        win_size = min(max(int(win_size), 0), num_sites)
        if win_size % 2:
            win_size -= 1
        return max(win_size, 0)

    @staticmethod
    def get_window_positions(seq1, seq2, k, l, r):
        """
        Get the left and right half of the window
        :param seq1: the first sequence
        :param seq2: the second sequence
        :param k: midpoint of the l r windows
        :param l,r: the left and right index of the sequence
        :return: the left and right regions on either side of the partition
        """

        reg1_left = seq1[l:k]
        reg2_left = seq2[l:k]
        reg1_right = seq1[k:r]
        reg2_right = seq2[k:r]
        return reg1_left, reg2_left, reg1_right, reg2_right

    @staticmethod
    def compute_contingency_table(reg1_right, reg2_right, reg1_left, reg2_left):
        """
        Calculate the number of variable sites on either side of the partition
        :param reg1_right: the right half of the window from the first sequence
        :param reg2_right: the left half of the window from the second sequence
        :param reg1_left: the left half of the window from the first sequence
        :param reg2_left: the left half of the window from the second sequence
        :param half_win_size: half the width of the window
        :return: the contingency table
        """
        return backend.maxchi_table(reg1_right, reg2_right, reg1_left, reg2_left)

    @staticmethod
    def _map_poly_boundary(poly_sites, index, seq_len):
        if index <= 0:
            return 0
        if index >= len(poly_sites):
            return seq_len
        return int(poly_sites[index])

    def _pair_sequences(self, triplet, i, j):
        seq1 = np.array(triplet.poly_sites_align[i], copy=False)
        seq2 = np.array(triplet.poly_sites_align[j], copy=False)
        poly_sites = np.array(triplet.poly_sites, dtype=int)
        if self.strip_gaps:
            keep = (seq1 != '-') & (seq2 != '-')
            seq1 = seq1[keep]
            seq2 = seq2[keep]
            poly_sites = poly_sites[keep]
        return seq1, seq2, poly_sites

    def _window_score(self, seq1, seq2, midpoint, left, right):
        reg1_left, reg2_left, reg1_right, reg2_right = self.get_window_positions(seq1, seq2, midpoint, left, right)
        c_table = self.compute_contingency_table(reg1_right, reg2_right, reg1_left, reg2_left)
        chi2, _ = calculate_chi2(c_table)
        return chi2

    def execute(self, triplet, fail=100):
        """
        Executes the MaxChi algorithm
        :param triplet: a triplet object
        """
        rust_results = None
        if self.fixed_win_size:
            rust_results = backend.maxchi_execute(triplet, self.win_size, fail, self.max_pvalues, self.strip_gaps)
        if rust_results is not None:
            self.raw_results.extend(rust_results)
            return

        # 1. Sample two sequences
        pairs = ((0, 1), (1, 2), (2, 0))
        pair_data = [self._pair_sequences(triplet, i, j) for i, j in pairs]
        chi2_values = [np.zeros(len(poly_sites), dtype=float) for _, _, poly_sites in pair_data]
        # Variable window sizes need to be computed per-pair since each pair
        # can have a different number of polymorphic sites (see get_window_size).
        win_sizes = [self.get_window_size(len(poly_sites)) for _, _, poly_sites in pair_data]
        num_tests = 0

        for pair, (seq1, seq2, poly_sites) in enumerate(pair_data):
            win_size = win_sizes[pair]
            if win_size == 0 or len(poly_sites) <= win_size:
                continue

            # Slide along the reduced polymorphic-site sequences.
            half_win_size = int(win_size // 2)
            l, r = 0, win_size
            for k in range(half_win_size, len(poly_sites) - half_win_size):
                reg1_left, reg2_left, reg1_right, reg2_right = self.get_window_positions(seq1, seq2, k, l, r)
                c_table = self.compute_contingency_table(reg1_right, reg2_right,
                                                         reg1_left, reg2_left)

                # Compute chi-squared value
                chi2, p_value = calculate_chi2(c_table)
                if chi2 is not None and p_value is not None:
                    chi2_values[pair][k] = chi2
                    num_tests += 1

                l += 1
                r += 1

        if num_tests == 0:
            return

        for i, j in enumerate(chi2_values):
            chi2_values[i] = gaussian_filter1d(j, 1.5)

        best = [0, 0.0, 0]
        for pair, values in enumerate(chi2_values):
            for pos, chi in enumerate(values):
                if chi > best[1]:
                    best = [pair, chi, pos]

        if best[1] <= 0 or chisq.sf(best[1], 1) >= self.max_pvalues / num_tests:
            return

        seq1, seq2, poly_sites = pair_data[best[0]]
        k = best[2] # the midpoint to start expanding the window from
        initial_window = win_sizes[best[0]]

        left = max(0, best[2] - initial_window // 2)
        right = min(len(seq1), best[2] + initial_window // 2)

        initial_score = self._window_score(seq1, seq2, k, left, right)
        fail_count = 0
        best_score = initial_score if initial_score is not None else best[1]
        while fail_count < fail:
            candidates = []

            if left > 0 and right < len(seq1):
                chi2 = self._window_score(seq1, seq2, k, left - 1, right + 1)
                if chi2 is not None:
                    candidates.append(('expand', chi2))

            if left < k:
                chi2 = self._window_score(seq1, seq2, k, left + 1, right)
                if chi2 is not None:
                    candidates.append(('contract_left', chi2))

            if right > k:
                chi2 = self._window_score(seq1, seq2, k, left, right - 1)
                if chi2 is not None:
                    candidates.append(('contract_right', chi2))

            if not candidates:
                break

            best_move, best_chi2 = max(candidates, key=lambda x: x[1])

            if best_chi2 > best_score:
                best_score = best_chi2
            else:
                fail_count += 1

            if best_move == 'expand':
                left -= 1
                right += 1
            elif best_move == 'contract_left':
                left += 1
            elif best_move == 'contract_right':
                right -= 1

        left_peak = chi2_values[best[0]][left]
        right_peak = chi2_values[best[0]][right] if right < len(chi2_values[best[0]]) else 0
        midpoint = left + (right - left) // 2
        if left_peak > right_peak + 1e-12:
            primary_breakpoint = left
        else:
            primary_breakpoint = midpoint

        if primary_breakpoint == left:
            second_break = midpoint
        else:
            second_break = right

        if second_break <= primary_breakpoint:
            return

        midpoint = primary_breakpoint + (second_break - primary_breakpoint) // 2

        chi2_b2 = self._window_score(seq1, seq2, midpoint, primary_breakpoint, second_break)
        if chi2_b2 is not None:
            best_score = max(best_score, chi2_b2)
        final_p = chisq.sf(best_score, df=1)

        aln_pos = [
            self._map_poly_boundary(poly_sites, primary_breakpoint, triplet.sequences.shape[1]),
            self._map_poly_boundary(poly_sites, second_break, triplet.sequences.shape[1]),
        ]
        if aln_pos[1] <= aln_pos[0]:
            return

        rec_name, parents = identify_recombinant(triplet, aln_pos)

        self.raw_results.append((rec_name, parents, *aln_pos, final_p))

        return

    def execute_all(self, names, fail=100):
        """
        Bulk equivalent of calling `execute` once per triplet (see
        `RdpMethod.execute_all`/`Siscan.execute_all` for the general
        rationale). Only usable when `fixed_win_size` is set, matching the
        single-triplet `execute`'s own Rust-fast-path gating (the Rust
        kernel only implements the fixed-window variant; the
        variable-window algorithm stays Python-only).

        :param names: list of all sequence names in the alignment --
            self.align's rows correspond 1:1 to these in order.
        :param fail: same as `execute`'s `fail` parameter (max consecutive
            non-improving window moves before stopping expansion).

        Sets `self.raw_results` directly and returns `True` on success.
        Returns `False` (leaving `self.raw_results` untouched) if the Rust
        extension isn't available or `fixed_win_size` is off, so callers
        can fall back to the per-triplet `execute` loop instead.
        """
        if not self.fixed_win_size:
            return False
        result = backend.maxchi_execute_all(
            names, self.align, self.win_size, fail, self.max_pvalues, self.strip_gaps,
        )
        if result is None:
            return False
        self.raw_results = result
        return True