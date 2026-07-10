import configparser
import os
import unittest

import numpy as np

from openrdp import backend
from openrdp.chimaera import Chimaera
from openrdp.common import TripletGenerator, read_fasta, merge_breakpoints


class TestChimaera(unittest.TestCase):
    @staticmethod
    def _synthetic_alignment(with_terminal_gap_sites=False):
        recombinant = list('AAAAAAAAGGGGGGGG')
        parent_a = list('AAAAAAAAAAAAAAAA')
        parent_b = list('GGGGGGGGGGGGGGGG')

        if with_terminal_gap_sites:
            recombinant[-2:] = ['-', '-']
            parent_a[-2:] = ['-', '-']

        names = ['R', 'A', 'B']
        align = np.array([recombinant, parent_a, parent_b])
        return names, align

    @staticmethod
    def _synthetic_triplet(with_terminal_gap_sites=False):
        names, align = TestChimaera._synthetic_alignment(with_terminal_gap_sites)
        triplet = next(iter(TripletGenerator(align, names)))
        return names, align, triplet

    def setUp(self):
        # Set up test example
        test_settings = {'max_pvalue': '1.0', 'win_size': '5', 'strip_gaps': 'False',
                         'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}

        short_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'short.fasta')
        with open(short_seq_path) as small_test:
            names, test_seqs = read_fasta(small_test)
            self.short_align = np.array(list(map(list, test_seqs)))
            self.test_short = Chimaera(self.short_align, settings=test_settings)

        self.short_triplets = [trp for trp in TripletGenerator(self.short_align, names)]

        # Set up test example 2
        test_settings = {'max_pvalue': '0.05', 'win_size': '40', 'strip_gaps': 'False',
                         'fixed_win_size': 'True', 'num_var_sites': '70', 'frac_var_sites': '0.1'}

        long_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'long.fasta')
        with open(long_seq_path) as test:
            names, test_seqs = read_fasta(test)
            self.long_align = np.array(list(map(list, test_seqs)))
            self.test_long = Chimaera(self.long_align, settings=test_settings)

        self.long_triplets = [trp for trp in TripletGenerator(self.long_align, names)]

        # Set up HIV CRF07 test case
        test_settings = {'max_pvalue': '0.05', 'win_size': '50', 'strip_gaps': 'False',
                         'fixed_win_size': 'True', 'num_var_sites': '60', 'frac_var_sites': '0.1'}

        hiv_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CRF_07_test.fasta')
        with open(hiv_seq_path) as hiv_test:
            names, crf07_seqs = read_fasta(hiv_test)
            self.hiv_align = np.array(list(map(list, crf07_seqs)))
            self.test_hiv = Chimaera(self.hiv_align, settings=test_settings)

        self.hiv_triplets = [trp for trp in TripletGenerator(self.hiv_align, names)]

    def test_set_and_validate_options(self):
        self.assertEqual(1.0, self.test_short.max_pvalue)
        self.assertEqual(5, self.test_short.win_size)
        self.assertEqual(False, self.test_short.strip_gaps)
        self.assertEqual(True, self.test_short.fixed_win_size)
        self.assertEqual(5, self.test_short.num_var_sites)
        self.assertEqual(0.1, self.test_short.frac_var_sites)

        self.assertEqual(0.05, self.test_long.max_pvalue)
        self.assertEqual(40, self.test_long.win_size)
        self.assertEqual(False, self.test_long.strip_gaps)
        self.assertEqual(True, self.test_long.fixed_win_size)
        self.assertEqual(70, self.test_long.num_var_sites)
        self.assertEqual(0.1, self.test_long.frac_var_sites)

        self.assertEqual(0.05, self.test_hiv.max_pvalue)
        self.assertEqual(False, self.test_hiv.strip_gaps)
        self.assertEqual(True, self.test_hiv.fixed_win_size)
        self.assertEqual(60, self.test_hiv.num_var_sites)
        self.assertEqual(0.1, self.test_hiv.frac_var_sites)

    def test_refine_nt(self):
        seq = np.array(list('00010000100111110001100110')).astype(int)
        start, end = 5, 18

        result = Chimaera.refine_nt(seq, start, end)
        expected = [3,19]

        self.assertEqual(expected, result)

    def test_compress_recombinant(self):
        new_aln = np.array([['T', 'G', 'T', 'G'],
                            ['T', 'T', 'T', 'T'],
                            ['G', 'G', 'G', 'G']])

        expected = [0, 1, 0, 1]
        result = Chimaera.compress_triplet_aln(new_aln)
        self.assertEqual(expected, result)

    def test_get_window_positions_short(self):
        # Test short
        exp_reg_left = [0, 0]
        exp_reg_right = [1, 0]

        seq = [0, 0, 1, 0, 0, 1, 0, 1]
        res_reg_left, res_reg_right = Chimaera.get_window_positions(seq, 0, 4)

        self.assertEqual(exp_reg_left, res_reg_left)
        self.assertEqual(exp_reg_right, res_reg_right)

    def test_get_window_positions_long(self):
        # Test long
        exp_reg_left = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        exp_reg_right = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                         0, 0, 0, 0, 0, 0, 0, 0]

        seq = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

        res_reg_left, res_reg_right = Chimaera.get_window_positions(seq, 0, 100)

        self.assertEqual(exp_reg_left, res_reg_left)
        self.assertEqual(exp_reg_right, res_reg_right)

    def test_get_window_positions_hiv(self):
        # Test HIV (no gaps stripped, first window position)
        exp_reg_left = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0]
        exp_reg_right = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                        0, 0, 0, 0]

        seq = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0,
               1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1,
               1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1,
               1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1,
               1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1,
               1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0,
               0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1,
               1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
               0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1,
               1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1,
               0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0,
               1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1,
               0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
               1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1,
               1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1,
               1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1,
               1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1,
               0, 0, 0, 0, 0, 0]

        res_reg_left, res_reg_right = Chimaera.get_window_positions(seq, 0, 200)

        self.assertEqual(exp_reg_left, res_reg_left)
        self.assertEqual(exp_reg_right, res_reg_right)

        # Testing internal window position
        exp_reg_left = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                        1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                        1, 1, 1, 1]
        exp_reg_right = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0,
                         0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1,
                         1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1,
                         1, 1, 1, 1]
        res_reg_left, res_reg_right = Chimaera.get_window_positions(seq, 500, 200)
        self.assertEqual(exp_reg_left, res_reg_left)
        self.assertEqual(exp_reg_right, res_reg_right)

    def test_compute_contingency_table_short(self):
        reg_left = [0, 1]
        reg_right = [0, 0, 1]
        half_win_size = 5

        expected = [[1, 4, 5], [1, 4, 5], [2, 8, 10]]
        result = Chimaera.compute_contingency_table(reg_left, reg_right, half_win_size)
        self.assertEqual(expected, result)

        reg_left = [0, 1]
        reg_right = [1, 1, 1]
        expected = [[3, 2, 5], [1, 4, 5], [4, 6, 10]]
        result = Chimaera.compute_contingency_table(reg_left, reg_right, half_win_size)
        self.assertEqual(expected, result)

    def test_compute_contingency_table_long(self):
        reg_left = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        reg_right = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                     0, 0, 0, 0, 0, 0, 0, 0]
        half_win_size = 50

        expected = [[4, 46, 50], [2, 48, 50], [6, 94, 100]]
        result = Chimaera.compute_contingency_table(reg_left, reg_right, half_win_size)
        self.assertEqual(expected, result)

    def test_compute_contingency_table_hiv(self):
        reg_left = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                    1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                    1, 1, 1, 1]
        reg_right = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0,
                     0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1,
                     1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1,
                     1, 1, 1, 1]
        half_win_size = 100

        expected = [[71, 29, 100], [99, 1, 100], [170, 30, 200]]
        result = Chimaera.compute_contingency_table(reg_left, reg_right, half_win_size)
        self.assertEqual(expected, result)

    def test_execute_rust_matches_python_fallback(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        settings = {'max_pvalue': '1.0', 'win_size': '5', 'strip_gaps': 'False',
                    'fixed_win_size': 'True', 'num_var_sites': '5', 'frac_var_sites': '0.1'}
        rust_method = Chimaera(self.short_align, settings=settings)
        python_method = Chimaera(self.short_align, settings=settings)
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

    def test_execute_synthetic_event_is_non_empty(self):
        names, align, triplet = self._synthetic_triplet()
        settings = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'False',
                    'fixed_win_size': 'True', 'num_var_sites': '10', 'frac_var_sites': '0.1'}
        method = Chimaera(align, settings=settings)

        original = backend.HAS_RUST
        try:
            backend.HAS_RUST = False
            method.execute(triplet)
        finally:
            backend.HAS_RUST = original

        self.assertTrue(method.raw_results)
        event = [
            result for result in method.raw_results
            if result[0] == names[0] and set(result[1]) == {names[1], names[2]}
        ]
        self.assertTrue(event)
        rec_name, parents, start, end, pvalue = event[0]
        self.assertEqual(names[0], rec_name)
        self.assertEqual({names[1], names[2]}, set(parents))
        self.assertLessEqual(start, 8)
        self.assertGreaterEqual(end, 8)
        self.assertGreaterEqual(float(pvalue), 0.0)
        self.assertLessEqual(float(pvalue), 1.0)

    def test_execute_strip_gaps_matches_gapless_alignment(self):
        _, gapped_align, gapped_triplet = self._synthetic_triplet(with_terminal_gap_sites=True)
        gapless_names, gapless_align = self._synthetic_alignment(with_terminal_gap_sites=False)
        gapless_align = gapless_align[:, :-2]
        gapless_triplet = next(iter(TripletGenerator(gapless_align, gapless_names)))
        gapped_settings = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'True',
                           'fixed_win_size': 'True', 'num_var_sites': '10', 'frac_var_sites': '0.1'}
        gapless_settings = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'False',
                            'fixed_win_size': 'True', 'num_var_sites': '10', 'frac_var_sites': '0.1'}
        gapped_method = Chimaera(gapped_align, settings=gapped_settings)
        gapless_method = Chimaera(gapless_align, settings=gapless_settings)

        original = backend.HAS_RUST
        try:
            backend.HAS_RUST = False
            gapped_method.execute(gapped_triplet)
            gapless_method.execute(gapless_triplet)
        finally:
            backend.HAS_RUST = original

        self.assertTrue(gapped_method.raw_results)
        self.assertEqual(gapless_method.raw_results, gapped_method.raw_results)

    def test_execute_synthetic_rust_matches_python_fallback(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        _, align, triplet = self._synthetic_triplet()
        settings = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'False',
                    'fixed_win_size': 'True', 'num_var_sites': '10', 'frac_var_sites': '0.1'}
        rust_method = Chimaera(align, settings=settings)
        python_method = Chimaera(align, settings=settings)

        original = backend.HAS_RUST
        try:
            backend.HAS_RUST = True
            rust_method.execute(triplet)
            backend.HAS_RUST = False
            python_method.execute(triplet)
        finally:
            backend.HAS_RUST = original

        self.assertEqual(len(python_method.raw_results), len(rust_method.raw_results))
        for expected, observed in zip(python_method.raw_results, rust_method.raw_results):
            self.assertEqual(expected[:4], observed[:4])
            self.assertAlmostEqual(expected[4], observed[4], delta=2e-5)

    def test_execute_strip_gaps_rust_matches_python_fallback(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        _, align, triplet = self._synthetic_triplet(with_terminal_gap_sites=True)
        settings = {'max_pvalue': '1.0', 'win_size': '10', 'strip_gaps': 'True',
                    'fixed_win_size': 'True', 'num_var_sites': '10', 'frac_var_sites': '0.1'}
        rust_method = Chimaera(align, settings=settings)
        python_method = Chimaera(align, settings=settings)

        original = backend.HAS_RUST
        try:
            backend.HAS_RUST = True
            rust_method.execute(triplet)
            backend.HAS_RUST = False
            python_method.execute(triplet)
        finally:
            backend.HAS_RUST = original

        self.assertEqual(len(python_method.raw_results), len(rust_method.raw_results))
        for expected, observed in zip(python_method.raw_results, rust_method.raw_results):
            self.assertEqual(expected[:4], observed[:4])
            self.assertAlmostEqual(expected[4], observed[4])

    def test_execute_all_matches_per_triplet_loop(self):
        """
        `Chimaera.execute_all` (bulk, all-triplets Rust scan) must produce
        results identical to calling `execute` once per triplet in
        `TripletGenerator` order -- both paths ultimately call the same
        `chimaera_execute_core` Rust function per triplet, so any
        divergence would indicate a bug in the bulk port's triplet
        indexing/filtering, not a genuine algorithmic difference.
        """
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        fixtures = [
            ('short.fasta', {'max_pvalue': '1.0', 'win_size': '5', 'strip_gaps': 'False',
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

                per_triplet = Chimaera(align, settings=settings)
                for triplet in TripletGenerator(align, names):
                    per_triplet.execute(triplet, fail=20)

                bulk = Chimaera(align, settings=settings)
                self.assertTrue(bulk.execute_all(names, fail=20))

                self.assertEqual(len(per_triplet.raw_results), len(bulk.raw_results))
                for expected, actual in zip(per_triplet.raw_results, bulk.raw_results):
                    self.assertEqual(expected[:4], actual[:4])
                    self.assertAlmostEqual(expected[4], actual[4])


if __name__ == '__main__':
    unittest.main()
