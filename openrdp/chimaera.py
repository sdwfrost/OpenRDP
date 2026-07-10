import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import chi2 as chisq

from .common import calculate_chi2, identify_recombinant
from . import backend


class Chimaera:
    def __init__(self, align, max_pvalue=0.05, win_size=60, strip_gaps=True, fixed_win_size=True,
                 num_var_sites=None, frac_var_sites=None, settings=None, ref_align=None, verbose=False):
        """
        Constructs a Chimaera Object
        :param win_size: Size of the sliding window
        :param strip_gaps: Determines whether gaps are stripped or kept
        :param fixed_win_size: Determines the type of sliding window (fixed or variable)
        :param num_var_sites: The number of variable sites in a variable length sliding window
        :param frac_var_sites: The fraction of variable sites in a variable length sliding window
        """
        if settings:
            self.set_options_from_config(settings)
            self.validate_options(align)
        else: # pragma: no cover
            self.max_pvalue = max_pvalue
            self.win_size = win_size
            self.strip_gaps = strip_gaps
            self.fixed_win_size = fixed_win_size
            self.num_var_sites = num_var_sites
            self.frac_var_sites = frac_var_sites

        self.align = align
        self.raw_results = []
        self.results = []
        self.name = 'chimaera'

    def set_options_from_config(self, settings):
        """
        Set the parameters of Chimaera from the config file
        :param settings: a dictionary of settings
        """
        self.max_pvalue = abs(float(settings['max_pvalue']))
        self.win_size = abs(int(settings['win_size']))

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
        if self.max_pvalue < 0 or self.max_pvalue > 1:
            print("Invalid option for 'max_pvalue'.\nUsing default value (0.05) instead.")
            self.max_pvalue = 0.05

        if self.win_size < 0 or self.win_size > align.shape[1]:
            print("Invalid option for 'win_size'.\nUsing default value (200) instead.")
            self.win_size = 200

        if not self.fixed_win_size:
            if self.num_var_sites < 0:
                print("Invalid option for 'num_var_sites'.\nUsing default value (60) instead.")
                self.num_var_sites = 60

            if self.frac_var_sites > 1 or self.frac_var_sites < 0:
                print("Invalid option for 'frac_var_sites'.\nUsing default value (0.1) instead.")
                self.frac_var_sites = 0.1

    @staticmethod
    def get_window_positions(comp_seq, k, win_size):
        """
        Get the left and right half of the window
        :param comp_seq: the compressed recombinant sequence
        :param k: the offset for the window
        :param win_size: the size of the window
        :return: the left and right regions on either side of the partition
        """
        half_win_size = int(win_size // 2)
        reg_left = comp_seq[k: half_win_size + k]
        reg_right = comp_seq[k + half_win_size: k + win_size]

        return reg_left, reg_right

    @staticmethod
    def compute_contingency_table(reg_left, reg_right, half_win_size):
        """
        Calculate the number of variable sites on either side of the partition
        :param reg_right: the right half of the window
        :param reg_left: the left half of the window
        :param half_win_size: half the width of the window
        :return: the contingency table
        """

        return backend.chimaera_table(reg_left, reg_right, half_win_size)

    @staticmethod
    def compress_triplet_aln(new_aln):
        """
        Compress the sequences into a string of 0s and 1s where:
            "1" represents a match between the "recombinant" (the first sequence in the alignment) and parent A
            "0" represents a match between the "recombinant" and parent B
        Since the alignment consists only of informative sites, the "recombinant" must match either parent A or parent B
        :param new_aln: alignment containing only informative sites
            The first sequence is the "recombinant", the second is parent A, and the third is parent B
        :return: a bitstring that represents the alignment
        """
        comp_seq = []
        for i in range(new_aln.shape[1]):
            if new_aln[0][i] == new_aln[1][i]:
                comp_seq.append(0)
            elif new_aln[0][i] == new_aln[2][i]:
                comp_seq.append(1)
        return comp_seq

    @staticmethod
    def compress_triplet_aln_with_sites(new_aln, info_sites):
        comp_seq = []
        comp_sites = []
        for i in range(new_aln.shape[1]):
            if new_aln[0][i] == new_aln[1][i]:
                comp_seq.append(0)
                comp_sites.append(info_sites[i])
            elif new_aln[0][i] == new_aln[2][i]:
                comp_seq.append(1)
                comp_sites.append(info_sites[i])
        return comp_seq, comp_sites

    def get_informative_sites(self, triplet):
        info_sites = list(triplet.info_sites)
        if not self.strip_gaps:
            return info_sites
        return [
            site for site in info_sites
            if np.all(triplet.sequences[:, site] != '-')
        ]

    def get_window_size(self, num_sites):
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
    def refine_nt(seq, start, end):
        """
        adjust the range of nucleotide positions to match the significant patterns for start
        
        seq, compressed bit string
        start int, left index breakpoint
        end int, right index breakpoint
        """
        if len(seq) == 0:
            return [start, end]

        start = min(max(start, 0), len(seq) - 1)
        end = min(max(end, start), len(seq) - 1)

        adj = 0
        final = [None, None]
        while start - adj >= 0 or start + adj < end:
            if start + adj < end and seq[start + adj] == 1:
                final[0] = start + adj
                break
            if start - adj >= 0 and seq[start - adj] == 1:
                final[0] = start - adj
                break
            adj += 1

        if final[0] is None:
            final[0] = start

        adj = 0
        while end - adj > start or end + adj < len(seq):
            if end - adj > start and seq[end - adj] == 1:
                final[1] = end - adj
                break
            if end + adj < len(seq) and seq[end + adj] == 1:
                final[1] = end + adj
                break
            adj += 1

        if final[1] is None:
            final[1] = end
        return final

    @staticmethod
    def map_breakpoints(comp_sites, start, end):
        if not comp_sites:
            return [start, end]
        start = min(max(start, 0), len(comp_sites) - 1)
        end = min(max(end, start), len(comp_sites) - 1)
        return [comp_sites[start], comp_sites[end]]

    def execute(self, triplet, fail=100):
        """
        Executes the Chimaera algorithm
        :param triplets: a triplet object
        """
        rust_results = None
        if self.fixed_win_size:
            rust_results = backend.chimaera_execute(
                triplet, self.win_size, self.max_pvalue, self.strip_gaps, fail
            )
        if rust_results is not None:
            self.raw_results.extend(rust_results)
            return

        informative_sites = self.get_informative_sites(triplet)
        if not informative_sites:
            return
        informative_aln = triplet.sequences[:, informative_sites]

        # Try every possible combination of "parentals" and "recombinant"
        combos = [(0, 1, 2), (1, 2, 0), (2, 1, 0)]
        for run in combos:
            new_aln = np.array([informative_aln[run[0]], informative_aln[run[1]], informative_aln[run[2]]])
            comp_seq, comp_sites = self.compress_triplet_aln_with_sites(new_aln, informative_sites)
            win_size = self.get_window_size(len(comp_seq))
            if win_size <= 1 or len(comp_seq) <= win_size:
                continue

            chi2_values = np.zeros(len(comp_seq))
            tested_windows = 0
            half_win_size = int(win_size // 2)
            for k in range(len(comp_seq) - win_size + 1):
                reg_left, reg_right = self.get_window_positions(comp_seq, k, win_size)
                c_table = self.compute_contingency_table(reg_left, reg_right, half_win_size)
                chi2, p_value = calculate_chi2(c_table)
                tested_windows += 1
                if chi2 is not None and p_value is not None:
                    chi2_values[k + half_win_size] = chi2

            # Smooth chi2-values
            chi2_values = gaussian_filter1d(chi2_values, 1.5)

            # Locate "peaks" in chi2 values as "peaks" represent potential breakpoints
            best = (0, 0)  # maxCHI2, ind
            for i, value in enumerate(chi2_values):
                if value > best[0]:
                    best = (value, i)

            # start same algorithm in maxchi
            k = best[1]
            if tested_windows and chisq.sf(best[0], 1) < self.max_pvalue / tested_windows:

                initial_window = win_size

                # initial variables
                left = max(0, best[1] - initial_window // 2)
                right = min(len(comp_seq), best[1] + initial_window // 2)
                if left >= k or right <= k:
                    continue

                fail_count, best_score = 0, best[0]
                while fail_count < fail:
                    candidates = []

                    # expand left and right at the same time
                    if left > 0 and right < len(comp_seq):
                        el = left - 1
                        er = right + 1
                        half_win_size = (er - el) // 2
                        reg_left, reg_right = comp_seq[el:k], comp_seq[k:er]
                        c_table = self.compute_contingency_table(reg_left, reg_right, half_win_size)
                        chi2, p_value = calculate_chi2(c_table)
                        if chi2 is not None:
                            candidates.append(('expand', chi2))

                    # contract left
                    if left < k:
                        cl = left + 1
                        half_win_size = (right - cl) // 2
                        # Guard against a degenerate zero-width half-window (can happen
                        # when right-left is small, e.g. right == left + 2). A half_win_size
                        # of 0 would make compute_contingency_table build a table using the
                        # wrong (zero) half-window length rather than the true window,
                        # producing a spurious non-None chi2. Matches src/chimaera.rs's
                        # `if half_window > 0` guard.
                        if half_win_size > 0:
                            reg_left, reg_right = comp_seq[cl:k], comp_seq[k:right]
                            c_table = self.compute_contingency_table(reg_left, reg_right, half_win_size)
                            chi2, p_value = calculate_chi2(c_table)
                            if chi2 is not None:
                                candidates.append(('contract_left', chi2))

                    # contract right
                    if right > k + 1:
                        cr = right - 1
                        half_win_size = (cr - left) // 2
                        # Same degenerate-half-window guard as contract left, above.
                        if half_win_size > 0:
                            reg_left, reg_right = comp_seq[left:k], comp_seq[k:cr]
                            c_table = self.compute_contingency_table(reg_left, reg_right, half_win_size)
                            chi2, p_value = calculate_chi2(c_table)
                            if chi2 is not None:
                                candidates.append(('contract_right', chi2))

                    if not candidates:
                        break

                    else:
                        best_move, best_chi2 = max(candidates, key=lambda x: x[1])

                        if best_chi2 > best_score:
                            best_score = best_chi2

                        else:
                            fail_count += 1

                        # Apply the move
                        if best_move == 'expand':
                            left -= 1
                            right += 1
                        elif best_move == 'contract_left':
                            left += 1
                        elif best_move == 'contract_right':
                            right -= 1

                left_peak = chi2_values[left]
                right_peak = chi2_values[min(right, len(chi2_values) - 1)]
                midpoint = left + (right - left) // 2

                # determine which way is the second breakpoint
                if left_peak > right_peak:
                    primary_breakpoint = left
                else:
                    primary_breakpoint = midpoint

                if primary_breakpoint == left:
                    second_break = midpoint
                else:
                    second_break = right

                # Guard against a degenerate (zero- or negative-width) breakpoint region.
                # Without this, a spurious "recombination event" with a meaningless
                # start==end (or inverted) region can be reported. Matches src/chimaera.rs.
                if second_break <= primary_breakpoint:
                    continue

                # new midpoint for recalculation for chi2 for final p-value
                midpoint = second_break - (second_break - primary_breakpoint)//2
                if midpoint <= primary_breakpoint or midpoint >= second_break:
                    continue

                reg_left, reg_right = comp_seq[primary_breakpoint:midpoint], comp_seq[midpoint:second_break]

                c_table = self.compute_contingency_table(reg_left, reg_right, (second_break - primary_breakpoint) // 2)
                chi2, p_value = calculate_chi2(c_table)

                if chi2 is not None:
                    final_chi2 = max(best_score, chi2)
                else:
                    final_chi2 = best_score
                final_p = chisq.sf(final_chi2, df=1)

                aln_pos = self.refine_nt(comp_seq, primary_breakpoint, second_break - 1)
                aln_pos = self.map_breakpoints(comp_sites, *aln_pos)

                # parents are determined by the way we create the bitstring
                rec_name, parent = triplet.names[run[0]], [triplet.names[run[1]], triplet.names[run[2]]]
                self.raw_results.append((rec_name, parent, *aln_pos, final_p))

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
        :param fail: same as `execute`'s `fail` parameter.

        Sets `self.raw_results` directly and returns `True` on success.
        Returns `False` (leaving `self.raw_results` untouched) if the Rust
        extension isn't available or `fixed_win_size` is off, so callers
        can fall back to the per-triplet `execute` loop instead.
        """
        if not self.fixed_win_size:
            return False
        result = backend.chimaera_execute_all(
            names, self.align, self.win_size, self.max_pvalue, self.strip_gaps, fail,
        )
        if result is None:
            return False
        self.raw_results = result
        return True
