import os
import unittest

from openrdp import backend
from openrdp.threeseq import ThreeSeq


class Test3Seq(unittest.TestCase):
    def setUp(self):
        long_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'long.fasta')
        self.long_test = ThreeSeq(long_seq_path)
        crf_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CRF_07_test.fasta')
        self.crf_test = ThreeSeq(crf_seq_path)
        self.short_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'short.fasta')

    def test_parse_results_long(self):
        result = self.long_test.execute()
        self.assertTrue(result)
        for rec, parents, start, end, pvalue in result:
            self.assertIsInstance(rec, str)
            self.assertEqual(2, len(parents))
            self.assertLessEqual(int(start), int(end))
            self.assertGreaterEqual(float(pvalue), 0.0)
            self.assertLessEqual(float(pvalue), 1.0)

    def test_parse_results_crf(self):
        result = self.crf_test.execute()
        self.assertTrue(result)
        for _rec, _parents, start, end, pvalue in result:
            self.assertLessEqual(int(start), int(end))
            self.assertLessEqual(float(pvalue), 1.0)

    def test_hgrw_exact_pvalue_example(self):
        steps = tuple(1 if char == 'A' else -1 for char in 'AAAAABBBBABBBABBBAAAA')
        k, start, end = self.long_test.max_descent(steps)
        self.assertEqual((8, 5, 16), (k, start, end))
        self.assertAlmostEqual(0.0055, self.long_test.hgrw_tail(11, 10, k), places=3)

    def test_numpy_exact_tail_matches_known_table_value(self):
        self.assertAlmostEqual(
            2.492539810832624e-11,
            self.long_test._hgrw_exact_tail(32, 84, 71),
            places=20,
        )

    def test_large_n_out_of_domain_uses_exact_tail(self):
        self.assertIsNone(self.long_test._large_n_tail_approx(1500, 1501, 1501))
        exact = self.long_test._hgrw_exact_tail(100, 2901, 100)
        self.assertAlmostEqual(exact, self.long_test.hgrw_tail(100, 2901, 100))
        self.assertGreater(exact, 0.99)

    def test_crf_07_recombinant_matches_real_3seq(self):
        """
        Black-box regression test: real 3seq.macOS reports the '07_BC'
        recombinant with parents (C, B) and a narrow breakpoint window
        (~1989-2636), for informative-site counts m=811, n=343, k=37
        (m+n=1154). Before the exact large-N fallback, our clean-room
        implementation picked the WRONG parent order (B, C) with a vastly
        wider, spurious breakpoint span, because (a) informative_walk
        over-counted ambiguous/gap sites, (b) scan_alignment doubled the
        p-value, and (c) the m+n>80(then >250) large-sample p-value
        fallback was wrong by ~10 orders of magnitude for this m,n,k. This
        test locks in the fix: the correct (C, B) order with the narrow
        breakpoint must now win in scan_alignment's raw (pre-merge) output.
        (execute()'s final merge_breakpoints step alphabetizes the parent
        tuple, so we check raw_results here instead.)
        """
        original = backend.HAS_RUST
        try:
            backend.HAS_RUST = False
            self.crf_test.execute()
        finally:
            backend.HAS_RUST = original
        rec_name, parents, start, end, _corrected = self.crf_test.raw_results[0]
        self.assertEqual('07_BC', rec_name)
        self.assertEqual(('C', 'B'), parents)
        # Real 3seq's own narrow ambiguity window for this triplet is
        # 1989-2030 & 2617-2644; our merged breakpoint should fall within
        # (or very close to) that same narrow region, not the ~661-9676
        # spurious span the pre-fix code produced.
        self.assertGreater(int(start), 1500)
        self.assertLess(int(end), 3000)

    def test_scan_alignment_rust_matches_python_fallback(self):
        """
        The Rust extension's `threeseq_scan` and openrdp/threeseq.py's pure-
        Python `scan_alignment` fallback must agree for a small alignment.
        P-values are compared with a tolerance rather than bit-for-bit,
        since Rust computes the exact tail probability via an iterative
        floating-point hypergeometric-transition DP while Python computes
        it via exact-fraction (arbitrary-precision integer) division,
        which round to the same value only up to the last couple of ULPs.
        """
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        ts = ThreeSeq(self.short_seq_path)
        with open(self.short_seq_path) as handle:
            from openrdp.common import read_fasta
            names, seqs = read_fasta(handle)

        original = backend.HAS_RUST
        try:
            backend.HAS_RUST = True
            rust_result = ts.scan_alignment(names, seqs)
            backend.HAS_RUST = False
            python_result = ts.scan_alignment(names, seqs)
        finally:
            backend.HAS_RUST = original

        self.assertEqual(len(python_result), len(rust_result))
        for (p_rec, p_parents, p_start, p_end, p_pvalue), (r_rec, r_parents, r_start, r_end, r_pvalue) in zip(
                python_result, rust_result):
            self.assertEqual(p_rec, r_rec)
            self.assertEqual(p_parents, r_parents)
            self.assertEqual(p_start, r_start)
            self.assertEqual(p_end, r_end)
            self.assertAlmostEqual(p_pvalue, r_pvalue, places=9)


if __name__ == '__main__':
    unittest.main()
