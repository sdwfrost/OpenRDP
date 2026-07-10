import re
from .common import identify_recombinant
import numpy as np
from scipy.stats import binom
import math
from . import backend


def _region_pvalue(seq_a, seq_b, seq_c, left, right, total_triplets):
    """Return the multiplicity-corrected RDP binomial-tail probability.

    ``p`` is the whole-alignment probability that C matches either A or B,
    while ``m`` is the number of such matches inside ``[left, right)``.
    Keeping those coordinate systems separate is essential: the old code
    iterated ``range(right-left)`` for both values, so it measured the
    alignment prefix rather than the called recombinant region.
    """
    seq_len = min(len(seq_a), len(seq_b), len(seq_c))
    left = max(0, min(int(left), seq_len))
    right = max(left, min(int(right), seq_len))
    n = right - left
    if n == 0 or seq_len == 0:
        return None

    seq_a = np.asarray(seq_a)[:seq_len]
    seq_b = np.asarray(seq_b)[:seq_len]
    seq_c = np.asarray(seq_c)[:seq_len]
    common = (seq_a == seq_c) | (seq_b == seq_c)
    p = float(np.count_nonzero(common)) / seq_len
    m = int(np.count_nonzero(common[left:right]))
    log_tail = binom.logsf(m - 1, n=n, p=p)
    if not np.isfinite(log_tail):
        return 0.0 if log_tail < 0 else None

    correction = max(1, int(total_triplets)) * seq_len / n
    return min(1.0, math.exp(math.log(correction) + log_tail))


class RdpMethod:
    """
    Executes RDP method
    """
    def __init__(self, align, win_size=30, reference=None, min_id=0, max_id=100,
                 settings=None, ref_align=None, verbose=False, max_pvalues=100):
        """
        @param align:  Numpy array of sequences as lists
        @param win_size:  window length
        @param reference:  str, user-specified sequence to fix in triplets (NOT IMPLEMENTED)
        @param min_id:  int, minimum sequence identity as a percentage (1-100)
                        FIXME: why not float?
        @param max_id:  int, maximum sequence identity as a percentage (1-100)
        @param settings:  dict, optionally initialize member variables
        @param ref_align:  unused
        @param verbose:  unused
        @param max_pvalues:  unused
        """
        if settings:
            self.set_options_from_config(settings)
            self.validate_options()
        else:
            self.win_size = win_size
            self.reference = reference
            self.min_id = min_id
            self.max_id = max_id
            self.max_pvalues = max_pvalues

        self.align = align
        self.ref_align = ref_align
        if isinstance(ref_align, np.ndarray):
            self.total_triplets = align.shape[0] * math.comb(ref_align.shape[0], 2)
        else:
            self.total_triplets = math.comb(align.shape[0], 3)
        self.raw_results = []
        self.results = []
        self.name = 'rdp'

    def set_options_from_config(self, settings):
        """
        Set the parameters of the RDP method from the config file
        :param settings: a dictionary of settings
        """
        self.win_size = int(settings['window_size'])
        self.reference = settings['reference_sequence']
        self.min_id = int(settings['min_identity'])
        self.max_id = int(settings['max_identity'])
        self.max_pvalues = abs(float(settings.get('max_pvalue', 0.05)))

    def validate_options(self):
        """
        Check if the options from the config file are valid
        If the options are invalid, the default value will be used instead
        FIXME: I think this should return a True/False value
        """
        if self.reference == 'None':
            self.reference = None

        if self.win_size < 0:
            print("Invalid option for 'window_size'.\nUsing default value (30) instead.")
            self.win_size = 30

        if self.min_id < 0 or self.min_id > 100:
            print("Invalid option for 'min_identity'.\nUsing default value (0) instead.")
            self.min_id = 0

        if self.max_id < 0 or self.max_id > 100:
            print("Invalid option for 'max_identity'.\nUsing default value (100) instead.")
            self.max_id = 100

        if self.max_pvalues <= 0 or self.max_pvalues > 1:
            print("Invalid option for 'max_pvalue'.\nUsing default value (0.05) instead.")
            self.max_pvalues = 0.05

    def triplet_identity(self, triplets):
        """
        Calculate the percent identity of each triplet and validate (UNUSED)
        :param triplets: a list of all triplets
        :return: triplets whose identity is greater than the minimum identity and less than the 
                 maximum identity
        """
        trps = []
        for trp in triplets:
            ab = np.array([trp.sequences[0], trp.sequences[1]])
            bc = np.array([trp.sequences[1], trp.sequences[2]])
            ac = np.array([trp.sequences[0], trp.sequences[2]])
            ab, bc, ac = self.pairwise_identity(ab, bc, ac)

            # Include only triplets whose identity is valid
            if self.min_id < ab < self.max_id and self.min_id < bc < self.max_id and self.min_id < ac < self.max_id:
                trps.append(trp)

        return trps

    @staticmethod
    def pairwise_identity(reg_ab, reg_bc, reg_ac):
        """
        Calculate the pairwise identity of each sequence within the triplet

        :param reg_ab:  matrix of size 2 x sequence_length that contains sequences A and B
        :param reg_bc:  matrix of size 2 x sequence_length that contains sequences B and C
        :param reg_ac:  matrix of size 2 x sequence_length that contains sequences A and C
        :return:  list, binary vector of identity between sequences A and B
                  list, binary vector of identity between sequences B and C
                  list, binary vector of identity between sequences A and C
        """
        return backend.pairwise_identity(reg_ab, reg_bc, reg_ac)
        
        
    def execute(self, triplet):
        """
        Performs RDP detection method for one triplet of sequences
        :param triplet:  object of class Triplet
        :return: the coordinates of the potential recombinant region and the p_value
        """
        
        rust_results = backend.rdp_execute(
            triplet, self.win_size, self.min_id, self.max_id, self.total_triplets
        )
        if rust_results is not None:
            self.raw_results.extend(
                result for result in rust_results if result[4] <= self.max_pvalues
            )
            return

        # Get the three pairs of sequences from alignment of phylogenetically informative sites
        ab = np.array([triplet.info_sites_align[0], triplet.info_sites_align[1]])
        bc = np.array([triplet.info_sites_align[1], triplet.info_sites_align[2]])
        ac = np.array([triplet.info_sites_align[0], triplet.info_sites_align[2]])

        ab_id, bc_id, ac_id = self.pairwise_identity(ab, bc, ac)
        percent_ident = [sum(pair) / len(pair) * 100 for pair in [ab_id, bc_id, ac_id]]

        # Include only triplets whose percent identity is in the valid range
        if min(percent_ident) > self.min_id and max(percent_ident) < self.max_id:
            len_trp = triplet.info_sites_align.shape[1]  # sequence length

            # 2. Sliding window over subsequence and calculate average percent identity at each position
            recombinant_regions = ''
            for i in range(len_trp - self.win_size):
                # Calculate percent identity in each window
                try:
                    pid_ab = sum(ab_id[i:(self.win_size+i)]) / self.win_size * 100
                except TypeError:
                    print(i)
                    print(self.win_size)
                    raise
                pid_bc = sum(bc_id[i:(self.win_size+i)]) / self.win_size * 100
                pid_ac = sum(ac_id[i:(self.win_size+i)]) / self.win_size * 100

                # Potential recombinant regions where % ident of A-C or B-C is higher than A-B
                recombinant_regions += "1" if pid_ac > pid_ab or pid_bc > pid_ab else "0"

            # 3. locate runs of 1's
            recomb_idx = [m.span() for m in re.finditer('1+', recombinant_regions)]

            # Convert coordinates from window-level to alignment-level and record number of windows
            coords = [(triplet.info_sites[x], triplet.info_sites[y-1]) for x, y in recomb_idx]
            
            for left, right in coords:
                # Retrieve full sequences and calculate the corrected
                # binomial tail using the called interval, not the prefix.
                seq_a = triplet.sequences[0]
                seq_b = triplet.sequences[1]
                seq_c = triplet.sequences[2]

                pvalue = _region_pvalue(
                    seq_a, seq_b, seq_c, left, right, self.total_triplets
                )
                if pvalue is not None and pvalue <= self.max_pvalues:
                    rec_name, parents = identify_recombinant(triplet, [left, right])
                    self.raw_results.append((rec_name, parents, left, right, pvalue))

    def execute_all(self, names):
        """
        Bulk equivalent of calling `execute` once per triplet: scans every
        `C(n, 3)` triplet combination in ONE Rust call
        (`backend.rdp_execute_all`), parallelized across all of them with
        Rayon, instead of paying per-triplet Triplet construction and FFI
        dispatch overhead (measured ~454us/triplet on a real benchmark
        subset) once per triplet from a Python loop. See
        `rdp_execute_all`'s doc comment in src/rdp.rs for the full port
        derivation.

        :param names: list of all sequence names in the alignment (not
            just one triplet's) -- self.align's rows correspond 1:1 to
            these in order.

        Sets `self.raw_results` directly (matching `execute`'s
        `self.raw_results.append(...)` accumulation) and returns `True` on
        success. Returns `False` (leaving `self.raw_results` untouched) if
        the Rust extension isn't available, so callers can fall back to
        calling `execute` once per triplet instead.
        """
        result = backend.rdp_execute_all(
            names, self.align, self.win_size, self.min_id, self.max_id, self.max_pvalues,
        )
        if result is None:
            return False
        self.raw_results = result
        return True
