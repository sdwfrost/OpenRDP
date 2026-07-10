import os
import unittest
from unittest import mock
import numpy as np
import random
from scipy.stats import norm

from openrdp import backend
from openrdp.common import TripletGenerator, read_fasta, merge_breakpoints, setup_upgma, upgma
from openrdp.siscan import Siscan, _siscan_analytic_null_moments


class TestSiscan(unittest.TestCase):
    def setUp(self):
        # Set up test example
        test_settings = {'max_pvalue': '1.0', 'win_size': '6', 'step_size': '2', 'strip_gaps': 'False',
                         'pvalue_perm_num': '1100', 'scan_perm_num': '100', 'random_seed': '3'}
        short_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'short.fasta')
        with open(short_seq_path) as small_test:
            names, test_seqs = read_fasta(small_test)
            self.short_align = np.array(list(map(list, test_seqs)))
            self.test_short = Siscan(self.short_align, names, settings=test_settings)

        self.short_triplets = [trp for trp in TripletGenerator(self.short_align, names)]

        # Set up test example 2
        test_settings = {'max_pvalue': '0.8', 'win_size': '50', 'step_size': '20', 'strip_gaps': 'True',
                         'pvalue_perm_num': '1100', 'scan_perm_num': '100', 'random_seed': '3'}
        long_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'long.fasta')
        with open(long_seq_path) as test:
            names, test_seqs = read_fasta(test)
            self.long_align = np.array(list(map(list, test_seqs)))
            self.test_long = Siscan(self.long_align, names, settings=test_settings)

        self.long_triplets = [trp for trp in TripletGenerator(self.long_align, names)]

        # Set up HIV CRF07 test case
        test_settings = {'max_pvalue': '0.05', 'win_size': '200', 'step_size': '20', 'strip_gaps': 'True',
                         'pvalue_perm_num': '1100', 'scan_perm_num': '100', 'random_seed': '3'}
        hiv_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CRF_07_test.fasta')
        with open(hiv_seq_path) as hiv_test:
            names, crf07_seqs = read_fasta(hiv_test)
            self.hiv_align = np.array(list(map(list, crf07_seqs)))
            self.test_hiv = Siscan(self.hiv_align, names, settings=test_settings)

        self.hiv_triplets = [trp for trp in TripletGenerator(self.hiv_align, names)]

        self.pattern_aln = [np.array(['A','G','C','T','A','C','T','G','A','C','A','C','T','G','C','A','T','G','A','C','G','T','A','C','G','T','A','C','G','T']),
                            np.array(['C','A','C','T','T','G','G','T','A','C','C','T','A','C','C','T','G','A','G','T','G','T','A','C','C','A','T','G','G','T']),
                            np.array(['G','T','G','A','A','G','G','A','A','C','G','T','T','G','G','C','T','G','T','G','G','T','G','T','G','T','G','G','G','T'])]
        self.siscan = Siscan(align = self.pattern_aln,scan_perm_num=10, win_size = 1)

    def test_set_and_validate_options(self):
        self.assertEqual(6, self.test_short.win_size)
        self.assertEqual(False, self.test_short.strip_gaps)
        self.assertEqual(2, self.test_short.step_size)
        self.assertEqual(1100, self.test_short.pvalue_perm_num)
        self.assertEqual(100, self.test_short.scan_perm_num)
        self.assertEqual(3, self.test_short.random_seed)

        self.assertEqual(50, self.test_long.win_size)
        self.assertEqual(True, self.test_long.strip_gaps)
        self.assertEqual(20, self.test_long.step_size)
        self.assertEqual(1100, self.test_long.pvalue_perm_num)
        self.assertEqual(100, self.test_long.scan_perm_num)
        self.assertEqual(3, self.test_long.random_seed)

        self.assertEqual(200, self.test_hiv.win_size)
        self.assertEqual(True, self.test_hiv.strip_gaps)
        self.assertEqual(20, self.test_hiv.step_size)
        self.assertEqual(1100, self.test_hiv.pvalue_perm_num)
        self.assertEqual(100, self.test_hiv.scan_perm_num)
        self.assertEqual(3, self.test_hiv.random_seed)

    def test_all_patterns_nucleotides(self):
        expected = [2, 2, 2, 4, 2, 1, 1, 1, 1, 1, 4, 2, 4, 1, 2]

        d = np.array(['T','C','T','G','C','A','A','G','C','T','A','C','T','G','G','C','G','C','A','C','A','C','A','C','G','T','T','G','G','T'])
        counts = self.siscan.count_patterns(self.pattern_aln + [d])
        self.assertEqual(counts, expected)


    def test_sum_pattern(self):
        expected = [6, 6, 6, 8, 8, 8, 8, 8, 8]

        counts = [2] * 15
        self.assertEqual(self.siscan.sum_pattern_counts(counts),expected)
        
    def test_adjust_nt_f(self):
        expected = 3

        a = np.array(['A','A','A','C','C','C','T','T'])
        b = np.array(['C','C','C','C','A','A','T','T'])
        diff = np.array(['C','C','C','A','A','A','T','T'])

        start, end = 0, 7
        out = self.siscan.adjust_nt_f(a, b, diff, start, end)

        self.assertEqual(out, expected)

    def test_adjust_nt_r(self):
        expected = 3

        a = np.array(['A','A','A','C','C','C','T','T'])
        b = np.array(['C','C','C','C','A','A','T','T'])
        diff = np.array(['C','C','C','A','A','A','T','T'])

        start, end = 7, 0
        out = self.siscan.adjust_nt_r(a, b, diff, start, end)
        
        self.assertEqual(out, expected)

    def test_shuffle_pattern(self):
        """
        test shuffle if we are looking for a specific pattern

        `expected` is now the *exact* analytic z-score (see
        `_siscan_analytic_null_moments` / `analytic_null_moments` in
        src/siscan.rs), not a value sampled from a specific
        `np.random.seed(1)` Monte Carlo run -- Siscan's null distribution
        no longer depends on random sampling, so this is deterministic
        regardless of permutation count or RNG state.
        """
        expected = 0.0
        parent1, parent2, recomb = self.siscan.align
        out = np.array(['T','C','T','G','C','A','A','G','C','T','A','C','T','G','G','C','G','C','A','C','A','C','A','C','G','T','T','G','G','T'])
        ps_ind = [True, 1]

        zscore = self.siscan.shuffle(parent1, parent2, recomb, out, ps_ind)
        zscore = round(zscore, 5)

        self.assertEqual(zscore, expected)

    def test_shuffle_sum(self):
        """
        test shuffle if we are looking for a specific pattern

        `expected` is now the *exact* analytic z-score (see
        `_siscan_analytic_null_moments` / `analytic_null_moments` in
        src/siscan.rs), not a value sampled from a specific
        `np.random.seed(1)` Monte Carlo run.
        """
        expected = 1.09545
        parent1, parent2, recomb = self.siscan.align
        out = np.array(['T','C','T','G','C','A','A','G','C','T','A','C','T','G','G','C','G','C','A','C','A','C','A','C','G','T','T','G','G','T'])
        ps_ind = [False, 2]

        zscore = self.siscan.shuffle(parent1, parent2, recomb, out, ps_ind)
        zscore = round(zscore, 5)

        self.assertEqual(zscore, expected)

    def get_ps(self):
        expected = (False, 0) # seq_1_2 ind 2

        self.assertEqual(self.siscan.get_ps(0,0,2), expected)

    def test_find_interval(self):
        # Set up 2D arrays (list of lists of 3 values)
        maj = [
            [100, 100, 100],  # index 0
            [100, 100, 100],  # index 1
            [100, 100, 100],  # index 2
            [100, 100, 100],  # index 3
            [100, 100, 100],  # index 4
            [100, 100, 100],  # index 5
            [100, 100, 100],  # index 6
            [100, 100, 100],  # index 7
            [100, 0, 100],    # index 8
            [100, 100, 100]   # index 9
        ]
        close = [
            [1, 1, 1],  
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1]
        ]
        expected = (1,7)
        self.assertEqual(self.siscan.find_interval(1, maj, close, 1), expected)

    def test_find_signal(self):
        close = np.array([
            [5] * 14,
            [5] * 14,
            [5] * 14,
            [5] * 14,
            [5] * 14,
            [5] * 14,
            [5] * 14,
            [5] * 14,
            [5] * 14,
            [5] * 14
        ])  # shape (10, 14)

        maj1 = np.array([
            [1] * 14,
            [1] * 14,
            [1] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14
        ])  # shape (10, 14)

        maj2 = np.array([
            [1] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [7] * 14,
            [1] * 14
        ])  # shape (10, 14)

        ind = 2
        expected1 = [
            (3, 9, 2, (True, 2)),
            (3, 9, 2, (True, 8)),
            (3, 9, 2, (False, 4)),
            (3, 9, 2, (False, 5))
        ]

        expected2 = [
            (1, 8, 2, (True, 4)),
            (1, 8, 2, (True, 9)),
            (1, 8, 2, (False, 2)),
            (1, 8, 2, (False, 6))
        ]

        self.assertEqual(self.siscan.find_signal(close, maj1,maj2,ind), (expected1, expected2))

    def test_find_signal_uses_configured_max_pvalue_cutoff(self):
        align = np.array([list("AAAAAAAAAAAA"), list("CCCCCCCCCCCC"), list("GGGGGGGGGGGG")])
        close = np.zeros((4, 4), dtype=float)
        maj1 = np.ones((4, 4), dtype=float)
        maj2 = np.zeros((4, 4), dtype=float)
        permissive = Siscan(align, settings={
            'max_pvalue': '1.0', 'win_size': '6', 'step_size': '2', 'strip_gaps': 'False',
            'pvalue_perm_num': '10', 'scan_perm_num': '10', 'random_seed': '3',
        })
        strict = Siscan(align, settings={
            'max_pvalue': '0.2', 'win_size': '6', 'step_size': '2', 'strip_gaps': 'False',
            'pvalue_perm_num': '10', 'scan_perm_num': '10', 'random_seed': '3',
        })

        self.assertTrue(permissive.find_signal(close, maj1, maj2, 0)[0])
        self.assertEqual(([], []), strict.find_signal(close, maj1, maj2, 0))

    def test_execute_maps_dense_windows_and_slices_refined_region(self):
        names = ['A', 'B', 'C']
        align = np.array([
            list("AAAAAAAAAAAA"),
            list("GGTCCCCCCCCG"),
            list("TTGCCCCCCCCT"),
        ])
        siscan = Siscan(align, settings={
            'max_pvalue': '1.0', 'win_size': '6', 'step_size': '2', 'strip_gaps': 'False',
            'pvalue_perm_num': '10', 'scan_perm_num': '10', 'random_seed': '3',
        })
        triplet = next(TripletGenerator(align, names))
        dense_pattern = np.zeros((4, 15), dtype=float)
        dense_sum = np.zeros((4, 9), dtype=float)
        dense_pattern[1:, 7] = 5.0
        window_bounds = np.array([[0, 5], [2, 7], [4, 9], [6, 11]])
        shuffle_lengths = []

        def record_shuffle(parent1, parent2, recombinant, out, ps_ind):
            shuffle_lengths.append((len(parent1), len(parent2), len(recombinant), len(out), tuple(ps_ind)))
            return 2.0

        with mock.patch('openrdp.siscan.find_parent', return_value=('B', 'C')):
            with mock.patch.object(backend, 'siscan_window_scan_dense',
                                   return_value=(dense_pattern, dense_sum, window_bounds)):
                with mock.patch.object(siscan, 'shuffle', side_effect=record_shuffle):
                    siscan.execute(triplet, tree=None, random_seed=3)

        self.assertEqual([(8, 8, 8, 8, (True, 7))], shuffle_lengths)
        self.assertEqual(1, len(siscan.raw_results))
        recombinant, parents, start, end, pvalue = siscan.raw_results[0]
        self.assertEqual(('A', ('B', 'C'), 3, 10), (recombinant, parents, start, end))
        self.assertAlmostEqual(norm.sf(2.0), pvalue)

    def test_execute_ref_mode_bypasses_tree_lookup(self):
        """
        Regression test for a latent ref-mode bug: `execute` used to always
        determine (recombinant, parents) via `find_parent(s1, s2, s3,
        tree)`, but in ref-mode `tree` is built (by Scanner.run_scans) from
        only the query alignment and never contains the 2 reference names.
        `find_dist` incorrectly reports `found=True` with a meaningless
        "distance" for a name it never actually finds in the tree (instead
        of reporting `found=False`), which happened to still select the
        correct (query recombinant, both references as parents) answer on
        every real fixture in this repo -- but only because the "distance"
        between the two (both absent) reference names always degenerated
        to exactly 0, the unique minimum, a coincidence of traversal order
        rather than a guaranteed property (e.g. it breaks if every query
        sequence is identical, giving the query a genuine 0 leaf-to-root
        distance too, tying with the bogus 0). The fix hard-codes
        ref-mode's only valid hypothesis (query is the recombinant, the 2
        references are always the parents) directly, without consulting
        `tree` at all. This test confirms `find_parent` is never even
        called in ref-mode, and the result is always (query, (ref1, ref2))
        regardless of what `tree` looks like.
        """
        names = ['Q1']
        align = np.array([
            list("AAAAAAAAAAAA"),
        ])
        ref_names = ['R1', 'R2']
        # Reuse the exact same 3 sequences (just relabeled) as
        # test_execute_maps_dense_windows_and_slices_refined_region, which
        # is already known to yield a hit with this win_size/dense_pattern
        # setup: R1/R2 (the "parents") agree with each other over positions
        # 3-9 while differing from Q1 (the "recombinant") throughout, so
        # adjust_nt_f/adjust_nt_r have a real matching window to find.
        ref_align = np.array([
            list("GGTCCCCCCCCG"),
            list("TTGCCCCCCCCT"),
        ])
        siscan = Siscan(align, ref_align=ref_align, settings={
            'max_pvalue': '1.0', 'win_size': '6', 'step_size': '2', 'strip_gaps': 'False',
            'pvalue_perm_num': '10', 'scan_perm_num': '10', 'random_seed': '3',
        })
        triplet = next(TripletGenerator(align, names, ref_align=ref_align, ref_names=ref_names))
        self.assertEqual(['Q1', 'R1', 'R2'], triplet.names)

        dense_pattern = np.zeros((4, 15), dtype=float)
        dense_sum = np.zeros((4, 9), dtype=float)
        dense_pattern[1:, 7] = 5.0
        window_bounds = np.array([[0, 5], [2, 7], [4, 9], [6, 11]])

        def fail_if_called(*args, **kwargs):
            raise AssertionError("find_parent must not be called in ref-mode")

        # `tree=None` stands in for a tree that (like the real one built by
        # Scanner.run_scans) doesn't contain the reference names -- ref-mode
        # must not depend on it at all.
        with mock.patch('openrdp.siscan.find_parent', side_effect=fail_if_called):
            with mock.patch.object(backend, 'siscan_window_scan_dense',
                                   return_value=(dense_pattern, dense_sum, window_bounds)):
                with mock.patch.object(siscan, 'shuffle', return_value=2.0):
                    siscan.execute(triplet, tree=None, random_seed=3)

        self.assertEqual(1, len(siscan.raw_results))
        recombinant, parents, start, end, pvalue = siscan.raw_results[0]
        self.assertEqual('Q1', recombinant)
        self.assertEqual(('R1', 'R2'), parents)

    def test_execute_uses_configured_final_threshold(self):
        names = ['A', 'B', 'C']
        align = np.array([
            list("AAAAAAAAAAAA"),
            list("GGTCCCCCCCCG"),
            list("TTGCCCCCCCCT"),
        ])
        triplet = next(TripletGenerator(align, names))
        dense_pattern = np.zeros((4, 15), dtype=float)
        dense_sum = np.zeros((4, 9), dtype=float)
        dense_pattern[1:, 7] = 5.0
        window_bounds = np.array([[0, 5], [2, 7], [4, 9], [6, 11]])

        permissive = Siscan(align, settings={
            'max_pvalue': '0.2', 'win_size': '6', 'step_size': '2', 'strip_gaps': 'False',
            'pvalue_perm_num': '10', 'scan_perm_num': '10', 'random_seed': '3',
        })
        strict = Siscan(align, settings={
            'max_pvalue': '0.08', 'win_size': '6', 'step_size': '2', 'strip_gaps': 'False',
            'pvalue_perm_num': '10', 'scan_perm_num': '10', 'random_seed': '3',
        })

        with mock.patch('openrdp.siscan.find_parent', return_value=('B', 'C')):
            with mock.patch.object(backend, 'siscan_window_scan_dense',
                                   return_value=(dense_pattern, dense_sum, window_bounds)):
                with mock.patch.object(permissive, 'shuffle', return_value=2.0):
                    permissive.execute(triplet, tree=None, random_seed=3)
                with mock.patch.object(strict, 'shuffle', return_value=2.0):
                    strict.execute(triplet, tree=None, random_seed=3)

        self.assertEqual(1, len(permissive.raw_results))
        self.assertEqual([], strict.raw_results)

    def test_execute_all_matches_python_fallback_on_synthetic_event(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        names = ['A', 'B', 'C']
        align = np.array([
            list("GCGTATTTGTAAGGTCTTCAAAAC"),
            list("GCGTATTTGTAACAAGGCGTCCGA"),
            list("TGCACAAATCCGGGTCTTCAAAAC"),
        ])
        settings = {
            'max_pvalue': '1.0', 'win_size': '8', 'step_size': '2', 'strip_gaps': 'False',
            'pvalue_perm_num': '10', 'scan_perm_num': '10', 'random_seed': '3',
        }
        tree_nodes, matrix = setup_upgma(align.tolist(), names)
        tree, _ = upgma(tree_nodes, matrix)

        python_scan = Siscan(align, settings=settings)
        for triplet in TripletGenerator(align, names):
            with mock.patch.object(backend, 'siscan_window_scan_dense', return_value=None):
                with mock.patch.object(backend, 'siscan_shuffle_zscore', return_value=None):
                    python_scan.execute(triplet, tree, random_seed=3)

        rust_scan = Siscan(align, settings=settings)
        self.assertTrue(rust_scan.execute_all(names, tree, random_seed=3))
        self.assertEqual(1, len(python_scan.raw_results))
        self.assertEqual(1, len(rust_scan.raw_results))
        self.assertEqual(python_scan.raw_results[0][:4], rust_scan.raw_results[0][:4])
        self.assertAlmostEqual(python_scan.raw_results[0][4], rust_scan.raw_results[0][4])

    def test_window_scan_dense_handles_step_larger_than_window(self):
        """
        Regression test for a real Rust rolling-window bug: the existing
        `self.siscan` fixture in `setUp` (`Siscan(align=self.pattern_aln,
        scan_perm_num=10, win_size=1)`) is built WITHOUT `settings`, so it
        bypasses `Siscan.validate_options`'s `step_size < win_size` check
        and keeps the default `step_size=20 >= win_size=1`. When the Rust
        rolling window update assumed windows always overlap
        (`step_size < win_size`), this combination silently corrupted every
        window's pattern counts after the first by including an untouched
        "gap" region's columns. Verify the dense scan matches a brute-force
        recomputation (slicing + `Siscan.count_patterns` from scratch for
        each window, which is correct for any step/window relationship) for
        exactly this gap-inducing configuration.
        """
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        seq0, seq1, seq2 = (np.asarray(seq) for seq in self.pattern_aln)
        out = np.asarray(self.pattern_aln[0])
        align_len = len(seq0)
        win_size, step_size = 1, 20  # matches self.siscan's actual (buggy) config

        pattern_values, sum_values, window_bounds = backend.siscan_window_scan_dense(
            [seq0, seq1, seq2], out, align_len, win_size, step_size, 1, 1
        )

        for idx, (start, end) in enumerate(window_bounds):
            brute_counts = self.siscan.count_patterns(
                np.array([seq0[start:end + 1], seq1[start:end + 1], seq2[start:end + 1], out[start:end + 1]])
            )
            pat_mean, pat_var, sum_mean, sum_var = _siscan_analytic_null_moments(brute_counts)
            brute_sum_counts = self.siscan.sum_pattern_counts(brute_counts)

            expected_pat_z = np.zeros(15)
            for num, value in enumerate(brute_counts):
                sd = pat_var[num] ** 0.5
                if sd != 0:
                    expected_pat_z[num] = (value - pat_mean[num]) / sd
            expected_sum_z = np.zeros(9)
            for num, value in enumerate(brute_sum_counts):
                sd = sum_var[num] ** 0.5
                if sd != 0:
                    expected_sum_z[num] = (value - sum_mean[num]) / sd

            np.testing.assert_allclose(pattern_values[idx], expected_pat_z, atol=1e-9)
            np.testing.assert_allclose(sum_values[idx], expected_sum_z, atol=1e-9)

    # These tests don't really make sense with the refactoring

    # def test_execute_short(self):
    #     expected = [('A', ('B', 'C'), 2, 11, 0.7787397893226587),
    #                 ('A', ('B', 'D'), 3, 11, 0.7524567011843551),
    #                 ('A', ('B', 'E'), 2, 11, 0.7787397893226587),
    #                 ('A', ('C', 'D'), 2, 11, 0.7685248858128534),
    #                 ('A', ('D', 'E'), 2, 11, 0.7260095477693602),
    #                 ('B', ('C', 'E'), 3, 11, 0.7750581068141527),
    #                 ('B', ('D', 'E'), 3, 11, 0.745172605746384),
    #                 ('C', ('A', 'E'), 2, 11, 0.804804577675132),
    #                 ('C', ('B', 'D'), 2, 11, 0.7838806032521947),
    #                 ('C', ('D', 'E'), 2, 11, 0.7465417522802897)]

    #     for trp in self.short_triplets:
    #         self.test_short.execute(trp)
    #     result = merge_breakpoints(self.test_short.raw_results, self.test_short.max_pvalues)
    #     self.assertEqual(expected, result)

    # def test_execute_long(self):
    #     expected = [('Test1 ', ('Test2', 'Test3'), 2, 55, 0.7521364874425968),
    #                 ('Test1 ', ('Test2', 'Test4'), 2, 55, 0.7669294010627822),
    #                 ('Test1 ', ('Test3', 'Test4'), 2, 55, 0.7651446184495413),
    #                 ('Test2', ('Test3', 'Test4'), 2, 55, 0.7651446184495413)]

    #     for trp in self.long_triplets:
    #         self.test_long.execute(trp)
    #     result = merge_breakpoints(self.test_long.raw_results, self.test_long.max_pvalues)
    #     self.assertEqual(expected, result)

    # def test_execute_hiv(self):
    #     expected = []   # Breakpoints have p_values that are too large (above threshold)
    #     for trp in self.hiv_triplets:
    #         self.test_hiv.execute(trp)
    #     result = merge_breakpoints(self.test_hiv.raw_results, self.test_hiv.max_pvalues)
    #     self.assertEqual(expected, result)


if __name__ == '__main__':
    unittest.main()
