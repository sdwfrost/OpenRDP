import unittest
import numpy as np
import os
import math

from openrdp import backend
from openrdp.bootscan import Bootscan, _binomial_tail_probability
from openrdp.common import TripletGenerator, read_fasta


basepath = os.path.dirname(os.path.abspath(__file__))
SHORT_INFILE = os.path.join(basepath, 'short.fasta')
LONG_INFILE = os.path.join(basepath, 'long.fasta')
HIV_INFILE = os.path.join(basepath, 'CRF_07_test.fasta')

SHORT_REFFILE = os.path.join(basepath, 'short_ref.fasta')
LONG_REFFILE = os.path.join(basepath, 'long_ref.fasta')
HIV_REFFILE = os.path.join(basepath, 'CRF_07_ref.fasta')


class TestBootscan(unittest.TestCase):
    def setUp(self):        
        # Set up short test fixtures
        test_settings = {'max_pvalue': '1.0', 'win_size': '6', 'step_size': '1', 'num_replicates': '3',
                         'random_seed': '3', 'cutoff_percentage': '0.7', 'scan': 'distances', 'np': '2'}
        with open(SHORT_INFILE) as short_test, open(SHORT_REFFILE) as short_ref:
            names, test_seqs = read_fasta(short_test)
            ref_names, ref_seqs = read_fasta(short_ref)
        self.short_align = np.array(list(map(list, test_seqs)))
        self.short_names = names
        self.short_ref_names = ref_names
        self.short_align_r = np.array(list(map(list, ref_seqs)))
        self.test_short = Bootscan(self.short_align, settings=test_settings, verbose=False,
                                   ref_align=self.short_align_r)
        temp = []
        for i in range(0, self.short_align.shape[1], self.test_short .step_size):
            temp.append(self.test_short.scan(i))
        self.test_short.dt_matrix_file = self.test_short.collate_scanning_phase(temp)

        # Set up long test fixtures
        test_settings = {'max_pvalue': '0.05', 'win_size': '50', 'step_size': '5', 'num_replicates': '100',
                         'random_seed': '3', 'cutoff_percentage': '0.7', 'scan': 'distances', 'np': '2'}
        with open(LONG_INFILE) as long_test, open(LONG_REFFILE) as long_ref:
            names, test_seqs = read_fasta(long_test)
            ref_names, ref_seqs = read_fasta(long_ref)
        self.long_align = np.array(list(map(list, test_seqs)))
        self.long_names = names
        self.long_ref_names = ref_names
        self.long_align_r = np.array(list(map(list, ref_seqs)))
        self.test_long = Bootscan(self.long_align, settings=test_settings, verbose=False,
                                  ref_align=self.long_align_r)
        temp = []
        for i in range(0, self.long_align.shape[1], self.test_long.step_size):
            temp.append(self.test_long.scan(i))
        self.test_long.dt_matrix_file = self.test_long.collate_scanning_phase(temp)

        # Set up HIV test fixtures
        test_settings = {'max_pvalue': '0.05', 'win_size': '200', 'step_size': '20', 'num_replicates': '100',
                         'random_seed': '3', 'cutoff_percentage': '0.7', 'scan': 'distances', 'np': '2',
                         'p_value_calculation': 'binomial', 'model': 'Jukes-Cantor'}
        with open(HIV_INFILE) as hiv_test, open(HIV_REFFILE) as hiv_ref:
            names, test_seqs = read_fasta(hiv_test)
            ref_names, ref_seqs = read_fasta(hiv_ref)
        self.hiv_align = np.array(list(map(list, test_seqs)))
        self.hiv_align_r = np.array(list(map(list, ref_seqs)))
        self.hiv_names = names
        self.hiv_ref_names = ref_names
        self.test_hiv = Bootscan(self.hiv_align, settings=test_settings, verbose=False,
                                 ref_align=self.hiv_align_r)
        temp = []
        for i in range(0, self.hiv_align.shape[1], self.test_hiv.step_size):
            temp.append(self.test_hiv.scan(i))
        self.test_hiv.dt_matrix_file = self.test_hiv.collate_scanning_phase(temp)
        # self.test_hiv_r = Bootscan(self.hiv_align, self.hiv_align_r, settings=test_settings, verbose=False)

    def tearDown(self):
        if os.path.exists(self.test_short.dt_matrix_file):
            os.remove(self.test_short.dt_matrix_file)

        if os.path.exists(self.test_long.dt_matrix_file):
            os.remove(self.test_long.dt_matrix_file)

        if os.path.exists(self.test_hiv.dt_matrix_file):
            os.remove(self.test_hiv.dt_matrix_file)

    def test_set_and_validate_options(self):
        self.assertEqual(6, self.test_short.win_size)
        self.assertEqual(1, self.test_short.step_size)
        self.assertEqual(3, self.test_short.num_replicates)
        self.assertEqual(3, self.test_short.random_seed)
        self.assertEqual(0.7, self.test_short.cutoff)

        self.assertEqual(50, self.test_long.win_size)
        self.assertEqual(5, self.test_long.step_size)
        self.assertEqual(100, self.test_long.num_replicates)
        self.assertEqual(3, self.test_long.random_seed)
        self.assertEqual(0.7, self.test_long.cutoff)

        self.assertEqual(200, self.test_hiv.win_size)
        self.assertEqual(20, self.test_hiv.step_size)
        self.assertEqual(100, self.test_hiv.num_replicates)
        self.assertEqual(3, self.test_hiv.random_seed)
        self.assertEqual(0.7, self.test_hiv.cutoff)

    def test_execute_short(self):
        expected = []   # No breakpoints found

        triplets = TripletGenerator(self.short_align, self.short_names,
                                    ref_align=self.short_align_r,
                                    ref_names=self.short_ref_names)

        temp = []
        for trp_count, triplet in enumerate(triplets):
            temp.append(self.test_short.execute((trp_count, triplet)))

        self.test_short.raw_results = [l for j in temp for l in j]
        result = self.test_short.merge_breakpoints()
        self.assertEqual(expected, result)

    def test_binomial_tail_probability_matches_exact_oracle(self):
        m, n, p = 3, 4, 0.5
        exact = sum(math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(m, n + 1))
        old_formula = sum(math.comb(n, i) * (p ** n) * ((1 - p) ** (n - i)) for i in range(m, n))
        observed = _binomial_tail_probability(m, n, p)

        self.assertAlmostEqual(exact, observed)
        self.assertNotAlmostEqual(old_formula, observed)

    def test_merge_breakpoints_merges_overlap_chains_without_duplicates(self):
        self.test_short.raw_results = [
            ('R', ('B', 'A'), 1, 5, 0.3),
            ('R', ('A', 'B'), 4, 7, 0.1),
            ('R', ('A', 'B'), 6, 9, 0.2),
            ('R', ('A', 'C'), 10, 12, 0.3),
        ]

        self.assertEqual(
            [
                ('R', ('A', 'B'), 1, 9, 0.1),
                ('R', ('A', 'C'), 10, 12, 0.3),
            ],
            self.test_short.merge_breakpoints(),
        )

    def test_execute_in_memory_matches_hdf5_execute(self):
        """
        `scan_in_memory`/`execute_in_memory` (the fast, single-process path
        used by openrdp.Scanner) must give identical results to the
        HDF5-backed `scan`/`collate_scanning_phase`/`execute` (used to
        support the MPI path). See Bootscan.scan_in_memory's docstring for
        why the in-memory path was added: profiling showed the HDF5
        round-trip was the dominant cost of a Bootscan run in the common
        single-process case.
        """
        triplets = list(TripletGenerator(self.long_align, self.long_names,
                                         ref_align=self.long_align_r,
                                         ref_names=self.long_ref_names))

        hdf5_results = []
        for trp_count, triplet in enumerate(triplets):
            hdf5_results.append(self.test_long.execute((trp_count, triplet)))

        dists_by_window = [
            self.test_long.scan_in_memory(i)
            for i in range(0, self.long_align.shape[1], self.test_long.step_size)
        ]
        in_memory_results = []
        for trp_count, triplet in enumerate(triplets):
            in_memory_results.append(
                self.test_long.execute_in_memory((trp_count, triplet), dists_by_window))

        self.assertEqual(hdf5_results, in_memory_results)

    def test_execute_all_matches_per_triplet_loop(self):
        """
        `Bootscan.execute_all` (bulk, all-triplets Rust scan) must produce
        results identical to calling `execute_in_memory` once per triplet
        in `TripletGenerator` order, in non-reference-alignment mode (the
        only mode `execute_all` supports -- see its docstring; all the
        other fixtures in this file use `ref_align`). Both paths
        ultimately implement the same `_execute_core` logic, so any
        divergence would indicate a bug in the bulk port's per-triplet
        pair-index/window bookkeeping, not a genuine algorithmic
        difference.

        Compares a normalized form of each raw result rather than the raw
        tuples directly: the Python path's `_execute_core` builds `parents`
        as a `tuple` while the Rust bulk path returns a `list` (a harmless,
        pre-existing representation difference -- `Bootscan.merge_breakpoints`
        normalizes both to `tuple` for the real pipeline's actual output, see
        its own `parents = tuple(sorted(...))` line), so `parents` is
        sorted and tuple-cast on both sides before comparison here.
        """
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        fixtures = [
            ('short.fasta', {'max_pvalue': '1.0', 'win_size': '6', 'step_size': '1', 'num_replicates': '5',
                              'random_seed': '3', 'cutoff_percentage': '0.7', 'scan': 'distances', 'np': '2'}),
            ('long.fasta', {'max_pvalue': '1.0', 'win_size': '50', 'step_size': '5', 'num_replicates': '20',
                             'random_seed': '3', 'cutoff_percentage': '0.7', 'scan': 'distances', 'np': '2'}),
        ]
        for filename, settings in fixtures:
            with self.subTest(fixture=filename):
                path = os.path.join(basepath, filename)
                with open(path) as handle:
                    names, seqs = read_fasta(handle)
                align = np.array(list(map(list, seqs)))

                per_triplet = Bootscan(align, settings=settings)
                dists_by_window = [
                    per_triplet.scan_in_memory(i)
                    for i in range(0, align.shape[1], per_triplet.step_size)
                ]
                temp = []
                for trp_count, triplet in enumerate(TripletGenerator(align, names)):
                    temp.append(per_triplet.execute_in_memory((trp_count, triplet), dists_by_window))
                per_triplet.raw_results = [l for j in temp for l in j]

                bulk = Bootscan(align, settings=settings)
                self.assertTrue(bulk.execute_all(names))

                def normalize(results):
                    return sorted(
                        (name, tuple(sorted(parents)), start, end, pvalue)
                        for name, parents, start, end, pvalue in results
                    )

                expected = normalize(per_triplet.raw_results)
                actual = normalize(bulk.raw_results)
                self.assertEqual(len(expected), len(actual))
                for (e_name, e_parents, e_start, e_end, e_p), (a_name, a_parents, a_start, a_end, a_p) in zip(
                        expected, actual):
                    self.assertEqual((e_name, e_parents, e_start, e_end), (a_name, a_parents, a_start, a_end))
                    self.assertAlmostEqual(e_p, a_p)

    def test_execute_long(self):
        # This fixture was regenerated after fixing a ref-mode `groupings`
        # indexing bug in bootscan.py (see _execute_core): the old expected
        # value, ('X', ('Test4', 'Z'), 675, 720, ...), flagged 'X' -- one of
        # the *reference* sequences (long_ref.fasta contains W, X, Y, Z) --
        # as the recombinant. That is semantically impossible in ref-mode:
        # only the query (one of Test1-4) can ever be the recombinant, since
        # the 2 reference sequences are the fixed comparison points and are
        # never bootstrap-compared to each other (no bc_support is computed
        # for them). The buggy `groupings = ((0, 2), (0, 1))` had a second
        # entry, (0, 1), that was a tautology given only 2 possible support
        # types exist in ref-mode, spuriously flagging the first reference
        # sequence as a recombinant candidate on every qualifying window.
        # With the fix (single grouping `((0, 1),)`), no spurious hits
        # remain, and this fixture's true result is an empty list.
        expected = []

        triplets = TripletGenerator(self.long_align, self.long_names,
                                    ref_align=self.long_align_r,
                                    ref_names=self.long_ref_names)
        temp = []
        for trp_count, triplet in enumerate(triplets):
            temp.append(self.test_long.execute((trp_count, triplet)))

        self.test_long.raw_results = [l for j in temp for l in j]
        result = self.test_long.merge_breakpoints()
        self.assertEqual(expected, result)

    def test_execute_hiv(self):
        # This fixture was regenerated after fixing a ref-mode `groupings`
        # indexing bug in bootscan.py (see test_execute_long's comment for
        # the full explanation). The old expected values all had 'N' or 'S'
        # -- the *reference* sequences (CRF_07_ref.fasta contains S, N, D)
        # -- as the recombinant, which is semantically impossible in
        # ref-mode. The corrected values below always have a query sequence
        # (B, C, or 07_BC) as the recombinant and both reference sequences
        # as parents, as expected.
        expected = [('07_BC', ('D', 'S'), 200, 260, 0.046331255979775804),
                    ('B', ('D', 'S'), 2420, 2540, 0.007061837877627979),
                    ('C', ('N', 'S'), 9080, 9100, 0.04172972510212637)]

        triplets = TripletGenerator(self.hiv_align, self.hiv_names,
                                    ref_align=self.hiv_align_r,
                                    ref_names=self.hiv_ref_names)

        temp = []
        for trp_count, triplet in enumerate(triplets):
            temp.append(self.test_hiv.execute((trp_count, triplet)))

        self.test_hiv.raw_results = [l for j in temp for l in j]
        result = self.test_hiv.merge_breakpoints()
        self.assertEqual(expected, result)


if __name__ == '__main__':
    unittest.main()
