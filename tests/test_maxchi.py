import configparser
import os
import unittest
from io import StringIO
import numpy as np

from openrdp.common import Triplet, TripletGenerator, read_fasta, merge_breakpoints
from openrdp import backend
from openrdp.maxchi import MaxChi


class TestMaxChi(unittest.TestCase):

    @staticmethod
    def build_sparse_coordinate_alignment(include_gaps=False):
        seq_len = 200
        poly_sites = list(range(5, 165, 4))
        parent_a_bits = [0] * 20 + [1] * 20
        parent_b_bits = [1] * 20 + [0] * 20
        recombinant_split = 20

        seq0 = ['A'] * seq_len
        seq1 = ['A'] * seq_len
        seq2 = ['A'] * seq_len
        for idx, site in enumerate(poly_sites):
            seq0[site] = 'C' if parent_a_bits[idx] else 'A'
            seq1[site] = 'C' if parent_b_bits[idx] else 'A'
            bit = parent_a_bits[idx] if idx < recombinant_split else parent_b_bits[idx]
            seq2[site] = 'C' if bit else 'A'

        if include_gaps:
            for site in (poly_sites[4], poly_sites[5], poly_sites[24], poly_sites[25]):
                seq0[site] = '-'

        return np.array(list(map(list, (''.join(seq0), ''.join(seq1), ''.join(seq2)))))

    def execute_with_backend(self, align, settings, use_rust, fail=20):
        method = MaxChi(align, settings=settings)
        triplet = Triplet(align, ['A', 'B', 'C'])
        original = backend.HAS_RUST
        try:
            backend.HAS_RUST = use_rust
            method.execute(triplet, fail=fail)
        finally:
            backend.HAS_RUST = original
        return method.raw_results

    def setUp(self):
        # Set up test example
        test_settings = {'max_pvalue': '1.0', 'win_size': '6', 'strip_gaps': 'False',
                         'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}

        short_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'short.fasta')
        with open(short_seq_path) as small_test:
            names, test_seqs = read_fasta(small_test)
            self.short_align = np.array(list(map(list, test_seqs)))
            self.test_short = MaxChi(self.short_align, settings=test_settings)

        self.short_triplets = [trp for trp in TripletGenerator(self.short_align, names)]

        # Set up test example 2
        test_settings = {'max_pvalue': '0.05', 'win_size': '40', 'strip_gaps': 'False',
                         'fixed_win_size': 'True', 'num_var_sites': '70', 'frac_var_sites': '0.1'}

        long_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'long.fasta')
        with open(long_seq_path) as test:
            names, test_seqs = read_fasta(test)
            self.long_align = np.array(list(map(list, test_seqs)))
            self.test_long = MaxChi(self.long_align, settings=test_settings)

        self.long_triplets = [trp for trp in TripletGenerator(self.long_align, names)]

        # Set up HIV CRF07 test case
        test_settings = {'max_pvalue': '0.05', 'win_size': '100', 'strip_gaps': 'False',
                         'fixed_win_size': 'True', 'num_var_sites': '70', 'frac_var_sites': '0.1'}

        hiv_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CRF_07_test.fasta')
        with open(hiv_seq_path) as hiv_test:
            names, crf07_seqs = read_fasta(hiv_test)
            self.hiv_align = np.array(list(map(list, crf07_seqs)))
            self.test_hiv = MaxChi(self.hiv_align, settings=test_settings)

        self.hiv_triplets = [trp for trp in TripletGenerator(self.hiv_align, names)]

    def test_set_and_validate_options(self):
        self.assertEqual(6, self.test_short.win_size)
        self.assertEqual(False, self.test_short.strip_gaps)
        self.assertEqual(True, self.test_short.fixed_win_size)
        self.assertEqual(5, self.test_short.num_var_sites)
        self.assertEqual(0.1, self.test_short.frac_var_sites)

        self.assertEqual(40, self.test_long.win_size)
        self.assertEqual(False, self.test_long.strip_gaps)
        self.assertEqual(True, self.test_long.fixed_win_size)
        self.assertEqual(70, self.test_long.num_var_sites)
        self.assertEqual(0.1, self.test_long.frac_var_sites)

        self.assertEqual(False, self.test_hiv.strip_gaps)
        self.assertEqual(True, self.test_hiv.fixed_win_size)
        self.assertEqual(70, self.test_hiv.num_var_sites)
        self.assertEqual(0.1, self.test_hiv.frac_var_sites)

    def test_get_window_size_fixed_returns_configured_size(self):
        # fixed_win_size=True uses self.win_size directly, but the result is still
        # clamped to at most num_sites (and rounded to even) just like the variable
        # branches -- you can never have a window wider than the available sites.
        method = MaxChi(self.short_align, win_size=10, fixed_win_size=True)
        self.assertEqual(10, method.get_window_size(50))
        # num_sites=5 < win_size=10, so it's clamped down to 5, then rounded to even (4).
        self.assertEqual(4, method.get_window_size(5))

    def test_get_window_size_variable_branches(self):
        # Mirrors chimaera.py's get_window_size formula exactly (same three branches):
        # num_sites > 1.5 * win_size -> 0.75 * num_sites; else num_var_sites if set;
        # else frac_var_sites * num_sites. Result is always clamped to [0, num_sites]
        # and rounded down to an even number.
        method = MaxChi(self.short_align, win_size=10, fixed_win_size=False,
                        num_var_sites=7, frac_var_sites=0.2)
        # num_sites=100 > 1.5*10=15, so win_size = round(0.75*100) = 75 (already even... 75 is odd -> 74)
        self.assertEqual(74, method.get_window_size(100))
        # num_sites=12 <= 15, num_var_sites=7 is truthy -> win_size = 7, odd -> 6
        self.assertEqual(6, method.get_window_size(12))

        method_no_num_var = MaxChi(self.short_align, win_size=10, fixed_win_size=False,
                                   num_var_sites=0, frac_var_sites=0.2)
        # num_sites=12 <= 15, num_var_sites=0 is falsy -> win_size = round(0.2*12) = 2
        self.assertEqual(2, method_no_num_var.get_window_size(12))

        # Clamped to num_sites when the formula would otherwise exceed it (num_sites=4
        # <= 1.5*win_size=30, so this takes the num_var_sites branch: 1000 -> clamped to 4).
        method_clamped = MaxChi(self.short_align, win_size=20, fixed_win_size=False,
                                num_var_sites=1000, frac_var_sites=0.2)
        self.assertEqual(4, method_clamped.get_window_size(4))

    def test_execute_variable_win_size_bypasses_rust(self):
        # fixed_win_size=False must never call the Rust fast path (which only supports a
        # single fixed win_size shared by all three pairs) -- it must always run the
        # per-pair variable-window Python fallback instead, even when the Rust backend
        # is available. See execute()'s `if self.fixed_win_size:` gate.
        settings = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'False',
                    'fixed_win_size': 'False', 'num_var_sites': '5', 'frac_var_sites': '0.1'}
        align = self.build_sparse_coordinate_alignment()
        method = MaxChi(align, settings=settings)
        triplet = Triplet(align, ['A', 'B', 'C'])

        original_rust_execute = backend.maxchi_execute

        def fail_if_called(*args, **kwargs):
            raise AssertionError("Rust fast path must not be called when fixed_win_size=False")

        original = backend.HAS_RUST
        try:
            backend.HAS_RUST = True
            backend.maxchi_execute = fail_if_called
            method.execute(triplet, fail=20)
        finally:
            backend.HAS_RUST = original
            backend.maxchi_execute = original_rust_execute

        # Should still complete and produce a result via the Python fallback.
        self.assertEqual(1, len(method.raw_results))

    def test_constructor_defaults_clamp_window(self):
        method = MaxChi(self.short_align, max_pvalue=0.2, win_size=self.short_align.shape[1] + 5,
                        strip_gaps=False, fixed_win_size=False, num_var_sites=7, frac_var_sites=0.2)
        self.assertEqual(0.2, method.max_pvalues)
        self.assertEqual(self.short_align.shape[1], method.win_size)
        self.assertEqual(False, method.strip_gaps)
        self.assertEqual(False, method.fixed_win_size)
        self.assertEqual(7, method.num_var_sites)
        self.assertEqual(0.2, method.frac_var_sites)

    def test_get_window_positions_short(self):
        # Test short
        exp_reg1_right = 'GACGA'
        exp_reg1_left = 'ATGCT'
        exp_reg2_right = 'TGGTG'
        exp_reg2_left = 'AACCT'

        seq1 = self.short_triplets[0].sequences[0]
        seq2 = self.short_triplets[0].sequences[1]

        res_reg1_left, res_reg2_left, res_reg1_right, res_reg2_right = \
            MaxChi.get_window_positions(seq1, seq2, 5, 0, 10)

        self.assertEqual(exp_reg1_right, ''.join(res_reg1_right))
        self.assertEqual(exp_reg1_left, ''.join(res_reg1_left))
        self.assertEqual(exp_reg2_right, ''.join(res_reg2_right))
        self.assertEqual(exp_reg2_left, ''.join(res_reg2_left))

    def test_get_window_positions_long(self):
        # Test long
        exp_reg1_right = 'AAGGCGCGGGAGTGACTTATTTAGAGCCGTCCGCCAGCCAAATCGGGCAT'
        exp_reg1_left = 'AAAAACCTCTACTCGGACGCGCTGCGCGTTTGAAGTCGCCGCGCGCGATC'
        exp_reg2_right = 'AAGGGGCGGGGGTGACTTATCTGGAGCCGTCCGCCAGCCAAATCAGGCAT'
        exp_reg2_left = 'AAAAACATCGACCCGCACCCGCTGCGCGTTTGAAGTCGCCGCACGTGACC'

        seq1 = self.long_triplets[1].sequences[1]
        seq2 = self.long_triplets[1].sequences[2]

        res_reg1_left, res_reg2_left, res_reg1_right, res_reg2_right = \
            MaxChi.get_window_positions(seq1, seq2, 50, 0, 100)

        self.assertEqual(exp_reg1_right, ''.join(res_reg1_right))
        self.assertEqual(exp_reg1_left, ''.join(res_reg1_left))
        self.assertEqual(exp_reg2_right, ''.join(res_reg2_right))
        self.assertEqual(exp_reg2_left, ''.join(res_reg2_left))

    def test_get_window_positions_hiv(self):
        # Test HIV (no gaps stripped)
        exp_reg1_right = '----------------------------------------------------' \
                         '------------------------------------------------'
        exp_reg1_left = '-----------------------------------------------------' \
                        '-----------------------------------------------'
        exp_reg2_right = 'ACCAGGACCAGGGACCAGATTTCCACTGACTTTTGGGTGGTGCTTCAAGCTAG' \
                         'TACCAGTTGACCCAGGGGAAGTAGAAGAGGCCAACGAAGGAGAAGAC'
        exp_reg2_left = 'GAATTCTGGAAGGGTTAATTTACTCTAAGAAAAGGCAAGAGATCCTTGATTTGT' \
                        'GGGTCTATCACACACAAGGCTACTTCCCTGATTGGCACAACTACAC'

        seq1 = self.hiv_triplets[0].sequences[0]
        seq2 = self.hiv_triplets[0].sequences[2]

        res_reg1_left, res_reg2_left, res_reg1_right, res_reg2_right = \
            MaxChi.get_window_positions(seq1, seq2, 100, 0, 200)

        self.assertEqual(exp_reg1_right, ''.join(res_reg1_right))
        self.assertEqual(exp_reg1_left, ''.join(res_reg1_left))
        self.assertEqual(exp_reg2_right, ''.join(res_reg2_right))
        self.assertEqual(exp_reg2_left, ''.join(res_reg2_left))

    def test_compute_contingency_table_short(self):
        reg1_right = np.array(list('GACGA'))
        reg2_right = np.array(list('TGGTG'))
        reg1_left  = np.array(list('ATGCT'))
        reg2_left  = np.array(list('AACCT'))

        expected = [[3, 2, 5],
                    [0, 5, 5],
                    [3, 7, 10]]
        result = MaxChi.compute_contingency_table(reg1_right, reg2_right, reg1_left, reg2_left)
        self.assertEqual(expected, result.tolist())

    def test_compute_contingency_table_long(self):
        reg1_right = np.array(list('AAGGCGCGGGAGTGACTTATTTAGAGCCGTCCGCCAGCCAAATCGGGCAT'))
        reg1_left  = np.array(list('AAAAACCTCTACTCGGACGCGCTGCGCGTTTGAAGTCGCCGCGCGCGATC'))
        reg2_right = np.array(list('AAGGGGCGGGGGTGACTTATCTGGAGCCGTCCGCCAGCCAAATCAGGCAT'))
        reg2_left  = np.array(list('AAAAACATCGACCCGCACCCGCTGCGCGTTTGAAGTCGCCGCACGTGACC'))

        expected = [[42, 8, 50],
                    [45, 5, 50],
                    [87, 13, 100]]
        
        result = MaxChi.compute_contingency_table(reg1_right, reg2_right, reg1_left, reg2_left)
        self.assertEqual(expected, result.tolist())

    def test_compute_contingency_table_hiv(self):
        reg1_right = np.array(list(
            '----------------------------------------------------'
            '------------------------------------------------'
        ))

        reg1_left = np.array(list(
            '-----------------------------------------------------'
            '-----------------------------------------------'
        ))

        reg2_right = np.array(list(
            'ACCAGGACCAGGGACCAGATTTCCACTGACTTTTGGGTGGTGCTTCAAGCTAG'
            'TACCAGTTGACCCAGGGGAAGTAGAAGAGGCCAACGAAGGAGAAGAC'
        ))

        reg2_left = np.array(list(
            'GAATTCTGGAAGGGTTAATTTACTCTAAGAAAAGGCAAGAGATCCTTGATTTGT'
            'GGGTCTATCACACACAAGGCTACTTCCCTGATTGGCACAACTACAC'
        ))

        expected = [[0, 100, 100], [0, 100, 100], [0, 200, 200]]
        result = MaxChi.compute_contingency_table(reg1_right, reg2_right, reg1_left, reg2_left)
        self.assertEqual(expected, result.tolist())

    def test_execute_rust_matches_python_fallback(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        settings = {'max_pvalue': '1.0', 'win_size': '6', 'strip_gaps': 'False',
                    'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}
        rust_method = MaxChi(self.short_align, settings=settings)
        python_method = MaxChi(self.short_align, settings=settings)
        original = backend.HAS_RUST
        try:
            backend.HAS_RUST = True
            for trp in self.short_triplets:
                rust_method.execute(trp)
            backend.HAS_RUST = False
            for trp in self.short_triplets:
                python_method.execute(trp)
        finally:
            backend.HAS_RUST = original

        self.assertEqual(len(python_method.raw_results), len(rust_method.raw_results))
        for expected, observed in zip(python_method.raw_results, rust_method.raw_results):
            self.assertEqual(expected[:4], observed[:4])
            self.assertAlmostEqual(expected[4], observed[4])

    def test_execute_sparse_coordinate_oracle_python_fallback(self):
        align = self.build_sparse_coordinate_alignment()
        settings = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'False',
                    'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}
        results = self.execute_with_backend(align, settings, use_rust=False)
        self.assertEqual(1, len(results))
        rec_name, parents, start, end, pvalue = results[0]
        self.assertEqual('A', rec_name)
        self.assertEqual(['B', 'C'], parents)
        # (89, 200), not the previous (85, 105): fixing calculate_chi2's false-rejection
        # guard clause revealed that pairs (B, C) and (C, A) score an EXACT tie throughout
        # this perfectly mirror-symmetric synthetic alignment (see also
        # test_execute_sparse_coordinate_oracle_rust_matches_python and the matching Rust
        # regression tests in src/maxchi.rs), and this wider, more complete window is the
        # correct, Rust/Python-consistent result.
        self.assertEqual((89, 200), (start, end))
        self.assertAlmostEqual(2.5396285894708634e-10, pvalue)

    def test_execute_sparse_coordinate_oracle_respects_max_pvalue(self):
        align = self.build_sparse_coordinate_alignment()
        permissive = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'False',
                      'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}
        strict = {'max_pvalue': '0.01', 'win_size': '10', 'strip_gaps': 'False',
                  'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}
        self.assertTrue(self.execute_with_backend(align, permissive, use_rust=False))
        self.assertEqual([], self.execute_with_backend(align, strict, use_rust=False))

    def test_execute_sparse_coordinate_oracle_honors_strip_gaps(self):
        align = self.build_sparse_coordinate_alignment(include_gaps=True)
        keep_gaps = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'False',
                     'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}
        strip_gaps = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'True',
                      'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}
        # With calculate_chi2's false-rejection guard fixed, the winning pair (B, C) never
        # involves seq0 (the only sequence carrying these 4 incidental gaps out of 40
        # polymorphic sites), so keep_gaps now correctly detects the same strong, dominant
        # signal as strip_gaps instead of being spuriously suppressed.
        keep_results = self.execute_with_backend(align, keep_gaps, use_rust=False)
        self.assertEqual(1, len(keep_results))
        self.assertEqual((89, 200), keep_results[0][2:4])
        results = self.execute_with_backend(align, strip_gaps, use_rust=False)
        self.assertEqual(1, len(results))
        self.assertEqual((89, 200), results[0][2:4])

    def test_execute_sparse_coordinate_oracle_rust_matches_python(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        align = self.build_sparse_coordinate_alignment()
        settings = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'False',
                    'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}
        expected = self.execute_with_backend(align, settings, use_rust=False)
        observed = self.execute_with_backend(align, settings, use_rust=True)
        self.assertEqual(len(expected), len(observed))
        for exp, obs in zip(expected, observed):
            self.assertEqual(exp[:4], obs[:4])
            self.assertAlmostEqual(exp[4], obs[4])

    def test_execute_all_matches_per_triplet_loop(self):
        """
        `MaxChi.execute_all` (bulk, all-triplets Rust scan) must produce
        results identical to calling `execute` once per triplet in
        `TripletGenerator` order -- both paths ultimately call the same
        `maxchi_execute_core` Rust function per triplet, so any divergence
        would indicate a bug in the bulk port's triplet indexing/filtering,
        not a genuine algorithmic difference.
        """
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        fixtures = [
            ('short.fasta', {'max_pvalue': '1.0', 'win_size': '6', 'strip_gaps': 'False',
                              'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}),
            ('long.fasta', {'max_pvalue': '0.5', 'win_size': '40', 'strip_gaps': 'False',
                             'fixed_win_size': 'True', 'num_var_sites': '70', 'frac_var_sites': '0.1'}),
        ]
        for filename, settings in fixtures:
            with self.subTest(fixture=filename):
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
                with open(path) as handle:
                    names, seqs = read_fasta(handle)
                align = np.array(list(map(list, seqs)))

                per_triplet = MaxChi(align, settings=settings)
                for triplet in TripletGenerator(align, names):
                    per_triplet.execute(triplet, fail=20)

                bulk = MaxChi(align, settings=settings)
                self.assertTrue(bulk.execute_all(names, fail=20))

                self.assertEqual(len(per_triplet.raw_results), len(bulk.raw_results))
                for expected, actual in zip(per_triplet.raw_results, bulk.raw_results):
                    self.assertEqual(expected[:4], actual[:4])
                    self.assertAlmostEqual(expected[4], actual[4])


if __name__ == '__main__':
    unittest.main()
