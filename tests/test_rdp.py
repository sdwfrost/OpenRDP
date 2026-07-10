import configparser
import os
import unittest
import numpy as np

from openrdp import backend
from openrdp.common import TripletGenerator, read_fasta, merge_breakpoints, Triplet
from openrdp.rdp import RdpMethod, _region_pvalue


class TestRdpMethod(unittest.TestCase):

    def setUp(self):
        # Set up test example
        test_settings = {'max_pvalue': '1.0', 'reference_sequence': 'None', 'window_size': '6',
                         'min_identity': '0', 'max_identity': '100'}
        short_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'short.fasta')
        with open(short_seq_path) as small_test:
            names, test_seqs = read_fasta(small_test)
            self.short_align = np.array(list(map(list, test_seqs)))
            self.test_short = RdpMethod(self.short_align, settings=test_settings)

        self.short_triplets = [trp for trp in TripletGenerator(self.short_align, names)]

        # Set up test example 2
        test_settings = {'max_pvalue': '0.05', 'reference_sequence': 'None', 'window_size': '40',
                         'min_identity': '0', 'max_identity': '100'}
        long_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'long.fasta')
        with open(long_seq_path) as test:
            names, test_seqs = read_fasta(test)
            self.long_align = np.array(list(map(list, test_seqs)))
            self.test_long = RdpMethod(self.long_align, settings=test_settings)

        self.long_triplets = [trp for trp in TripletGenerator(self.long_align, names)]

        # Set up HIV CRF07 test case
        test_settings = {'max_pvalue': '0.05', 'reference_sequence': 'None', 'window_size': '60',
                         'min_identity': '0', 'max_identity': '100'}

        hiv_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CRF_07_test.fasta')
        with open(hiv_seq_path) as hiv_test:
            names, crf07_seqs = read_fasta(hiv_test)
            self.hiv_align = np.array(list(map(list, crf07_seqs)))
            self.test_hiv = RdpMethod(self.hiv_align, settings=test_settings)

        self.hiv_triplets = [trp for trp in TripletGenerator(self.hiv_align, names)]

    def test_set_and_validate_options(self):
        self.assertEqual(6, self.test_short.win_size)
        self.assertEqual(None, self.test_short.reference)
        self.assertEqual(0, self.test_short.min_id)
        self.assertEqual(100, self.test_short.max_id)

        self.assertEqual(40, self.test_long.win_size)
        self.assertEqual(None, self.test_long.reference)
        self.assertEqual(0, self.test_long.min_id)
        self.assertEqual(100, self.test_long.max_id)

        self.assertEqual(60, self.test_hiv.win_size)
        self.assertEqual(None, self.test_hiv.reference)
        self.assertEqual(0, self.test_hiv.min_id)
        self.assertEqual(100, self.test_hiv.max_id)

    def test_identity_short(self):
        reg_ab = np.array([['C', 'G', 'C', 'G', 'A', 'T',],
                           ['G', 'C', 'C', 'T', 'A', 'G',]])
        reg_bc = np.array([['G', 'C', 'C', 'T', 'A', 'G'],
                           ['C', 'C', 'G', 'G', 'T', 'G']])
        reg_ac = np.array([['C', 'G', 'C', 'G', 'A', 'T'],
                           ['C', 'C', 'G', 'G', 'T', 'G']])

        expected_id = ([0, 0, 1, 0, 1, 0], [0, 1, 0, 0, 0, 1], [1, 0, 0, 1, 0, 0])
        result_id = self.test_short.pairwise_identity(reg_ab, reg_bc, reg_ac)
        self.assertEqual(expected_id, result_id)

    def test_identity_long(self):
        reg_ab = np.array([['C', 'C', 'A', 'T', 'T', 'C', 'G', 'C', 'T', 'T', 'A', 'C', 'G', 'T', 'C', 'G', 'C', 'A',
                            'C', 'T', 'C', 'C', 'A', 'G', 'C', 'C', 'C', 'C', 'G', 'C', 'G', 'T', 'G', 'T', 'A', 'A',
                            'T', 'C', 'G', 'T'],
                           ['T', 'C', 'A', 'C', 'T', 'C', 'A', 'T', 'C', 'C', 'G', 'T', 'G', 'C', 'T', 'A', 'T', 'G',
                            'T', 'C', 'C', 'C', 'G', 'G', 'C', 'C', 'C', 'C', 'C', 'T', 'A', 'C', 'G', 'A', 'G', 'G',
                            'C', 'T', 'A', 'C']])
        reg_bc = np.array([['T', 'C', 'A', 'C', 'T', 'C', 'A', 'T', 'C', 'C', 'G', 'T', 'G', 'C', 'T', 'A', 'T', 'G',
                            'T', 'C', 'C', 'C', 'G', 'G', 'C', 'C', 'C', 'C', 'C', 'T', 'A', 'C', 'G', 'A', 'G', 'G',
                            'C', 'T', 'A', 'C'],
                           ['T', 'T', 'G', 'C', 'C', 'A', 'A', 'T', 'C', 'C', 'A', 'C', 'A', 'T', 'T', 'A', 'T', 'G',
                            'T', 'C', 'T', 'A', 'G', 'A', 'T', 'G', 'A', 'T', 'C', 'T', 'A', 'T', 'A', 'A', 'G', 'A',
                            'C', 'C', 'A', 'C']])
        reg_ac = np.array([['C', 'C', 'A', 'T', 'T', 'C', 'G', 'C', 'T', 'T', 'A', 'C', 'G', 'T', 'C', 'G', 'C', 'A',
                            'C', 'T', 'C', 'C', 'A', 'G', 'C', 'C', 'C', 'C', 'G', 'C', 'G', 'T', 'G', 'T', 'A', 'A',
                            'T', 'C', 'G', 'T'],
                           ['T', 'T', 'G', 'C', 'C', 'A', 'A', 'T', 'C', 'C', 'A', 'C', 'A', 'T', 'T', 'A', 'T', 'G',
                            'T', 'C', 'T', 'A', 'G', 'A', 'T', 'G', 'A', 'T', 'C', 'T', 'A', 'T', 'A', 'A', 'G', 'A',
                            'C', 'C', 'A', 'C']])

        expected_id = ([0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
                       [1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1],
                       [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0])

        result_id = self.test_long.pairwise_identity(reg_ab, reg_bc, reg_ac)
        self.assertEqual(expected_id, result_id)

        expected_perc = (32.5, 52.5, 15.0)

    def test_no_identity(self):
        reg_ab = np.array([['T', 'G', 'A', 'C', 'G', 'T'],
                           ['G', 'A', 'C', 'T', 'A', 'A']])
        reg_bc = np.array([['G', 'A', 'C', 'T', 'A', 'A'],
                           ['C', 'C', 'G', 'G', 'T', 'G']])
        reg_ac = np.array([['T', 'G', 'A', 'C', 'A', 'T'],
                           ['C', 'C', 'G', 'G', 'T', 'G']])

        expected_id = (
            [0,0,0,0,0,0], [0,0,0,0,0,0], [0,0,0,0,0,0]
        )
        result_id = self.test_short.pairwise_identity(reg_ab, reg_bc, reg_ac)
        self.assertEqual(expected_id, result_id)

        # Set up triplet object
        align = np.array([['T', 'G', 'A', 'C', 'G', 'T'],
                          ['G', 'A', 'C', 'T', 'A', 'A'],
                          ['C', 'C', 'G', 'G', 'T', 'G']])

        trps = [trp for trp in TripletGenerator(align, ['1', '2', '3'])]
        no_id = RdpMethod(align, ['1', '2', '3'])

        expected_trps = (0.0, 0.0, 0.0)

    def test_execute_rust_matches_python_fallback(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        settings = {'max_pvalue': '1.0', 'reference_sequence': 'None', 'window_size': '6',
                    'min_identity': '0', 'max_identity': '100'}
        rust_method = RdpMethod(self.short_align, settings=settings)
        python_method = RdpMethod(self.short_align, settings=settings)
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

    def test_region_pvalue_uses_called_region_and_full_background(self):
        pvalue = _region_pvalue(
            np.array(list("AAAAAAAAAA")),
            np.array(list("CCCCCCCCCC")),
            np.array(list("GGGGGGAAAA")),
            6,
            10,
            10,
        )
        self.assertAlmostEqual(0.64, pvalue)

    def test_invalid_max_identity_resets_max_not_min(self):
        settings = {
            'max_pvalue': '0.05',
            'reference_sequence': 'None',
            'window_size': '6',
            'min_identity': '20',
            'max_identity': '101',
        }
        method = RdpMethod(self.short_align, settings=settings)
        self.assertEqual(20, method.min_id)
        self.assertEqual(100, method.max_id)

    def test_reference_mode_uses_query_reference_test_count(self):
        method = RdpMethod(
            self.short_align[:1],
            settings={
                'max_pvalue': '0.05',
                'reference_sequence': 'None',
                'window_size': '6',
                'min_identity': '0',
                'max_identity': '100',
            },
            ref_align=self.short_align[1:],
        )
        self.assertEqual(
            self.short_align[1:].shape[0] * (self.short_align[1:].shape[0] - 1) // 2,
            method.total_triplets,
        )

    # def test_execute_short(self):
    #     expected = [('A', ('B', 'E'), 11, 14, 2.682960024379628),
    #                 ('A', ('C', 'D'), 1, 5, 0.8385930543740799),
    #                 ('A', ('C', 'E'), 2, 12, 0.0012352588146716803),
    #                 ('B', ('C', 'D'), 2, 10, 0.26774913658655286),
    #                 ('B', ('C', 'E'), 6, 7, 17.355371900826448),
    #                 ('D', ('C', 'E'), 4, 5, 20.82644628099174),
    #                 ('E', ('A', 'D'), 3, 13, 0.0016844438381886549)]

    #     for trp in self.short_triplets:
    #         self.test_short.execute(trp)
    #     result = merge_breakpoints(self.test_short.raw_results, self.test_short.max_pvalues)
    #     self.assertEqual(expected, result)

    # # def test_execute_long(self):
    #     expected = [('Test1 ', ('Test2', 'Test3'), 6, 15, 30.65552740356523),
    #                 ('Test1 ', ('Test3', 'Test4'), 6, 504, 0.00011043309358570222),
    #                 ('Test4', ('Test2', 'Test3'), 36, 481, 0.0012461747522432057)]

    #     for trp in self.long_triplets:
    #         self.test_long.execute(trp)
    #     result = merge_breakpoints(self.test_long.raw_results, self.test_long.max_pvalues)
    #     self.assertEqual(expected, result)

    # def test_execute_hiv(self):
    #     self.maxDiff = None
    #     expected = [('07_BC', ('B', 'C'), 6655, 9748, 6.341013016851143e-50),
    #                 ('B', ('07_BC', 'C'), 6550, 6647, 0.49389675506775216)]

    #     for trp in self.hiv_triplets:
    #         self.test_hiv.execute(trp)
    #     result = merge_breakpoints(self.test_hiv.raw_results, self.test_hiv.max_pvalues)
    #     self.assertEqual(expected, result)

    def test_execute_all_matches_per_triplet_loop(self):
        """
        `RdpMethod.execute_all` (bulk, all-triplets Rust scan) must produce
        results identical to calling `execute` once per triplet in
        `TripletGenerator` order -- both paths ultimately call the same
        `rdp_execute_core` Rust function per triplet, so any divergence
        would indicate a bug in the bulk port's triplet indexing/filtering,
        not a genuine algorithmic difference.
        """
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        fixtures = [
            ('short.fasta', {'max_pvalue': '1.0', 'reference_sequence': 'None',
                              'window_size': '6', 'min_identity': '0', 'max_identity': '100'}),
            ('long.fasta', {'max_pvalue': '0.5', 'reference_sequence': 'None',
                             'window_size': '40', 'min_identity': '0', 'max_identity': '100'}),
        ]
        for filename, settings in fixtures:
            with self.subTest(fixture=filename):
                path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
                with open(path) as handle:
                    names, seqs = read_fasta(handle)
                align = np.array(list(map(list, seqs)))

                per_triplet = RdpMethod(align, settings=settings)
                for triplet in TripletGenerator(align, names):
                    per_triplet.execute(triplet)

                bulk = RdpMethod(align, settings=settings)
                self.assertTrue(bulk.execute_all(names))

                self.assertEqual(len(per_triplet.raw_results), len(bulk.raw_results))
                for expected, actual in zip(per_triplet.raw_results, bulk.raw_results):
                    self.assertEqual(expected[:4], actual[:4])
                    self.assertAlmostEqual(expected[4], actual[4])


if __name__ == '__main__':
    unittest.main()
