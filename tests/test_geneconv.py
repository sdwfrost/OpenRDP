import configparser
import os
import random
import tempfile
import unittest

from openrdp import backend
from openrdp.common import read_fasta
from openrdp.geneconv import GeneConv


class TestGeneConv(unittest.TestCase):
    def setUp(self):
        # Test with default settings
        test_settings = {'indels_as_polymorphisms': 'True', 'mismatch_penalty': '1',
                         'min_len': '1', 'min_poly': '2', 'min_score': '2', 'max_num': '1'}
        self.gc_default = GeneConv(settings=test_settings)

        # Test with modified parameters
        test_settings = {'indels_as_polymorphisms': 'False', 'mismatch_penalty': '1',
                              'min_len': '1', 'min_poly': '2', 'min_score': '2', 'max_num': '1'}
        self.gc_test = GeneConv(settings=test_settings)

    def test_set_and_validate_options(self):
        self.assertEqual(1, self.gc_default.gscale)
        self.assertEqual(False, self.gc_default.ignore_indels)
        self.assertEqual(1, self.gc_default.min_length)
        self.assertEqual(2, self.gc_default.min_poly)
        self.assertEqual(2, self.gc_default.min_score)
        self.assertEqual(1, self.gc_default.max_overlap)
        self.assertEqual(True, self.gc_default.find_outer_sequence)
        self.assertEqual(False, self.gc_default.find_outer_pair)
        self.assertEqual(False, self.gc_default.find_outer_group)
        self.assertIsNone(self.gc_default.groups)
        self.assertEqual(False, self.gc_default.circular)

        self.assertEqual(1, self.gc_test.gscale)
        self.assertEqual(True, self.gc_test.ignore_indels)
        self.assertEqual(1, self.gc_test.min_length)
        self.assertEqual(2, self.gc_test.min_poly)
        self.assertEqual(2, self.gc_test.min_score)
        self.assertEqual(1, self.gc_test.max_overlap)
        self.assertEqual(True, self.gc_test.find_outer_sequence)
        self.assertEqual(False, self.gc_test.find_outer_pair)
        self.assertEqual(False, self.gc_test.find_outer_group)
        self.assertIsNone(self.gc_test.groups)
        self.assertEqual(False, self.gc_test.circular)

    def test_groups_argument_accepts_dict_and_list(self):
        gc_dict = GeneConv(groups={'GroupA': ['S1', 'S2'], 'GroupB': ['S3', 'S4']})
        self.assertEqual({'GroupA': ['S1', 'S2'], 'GroupB': ['S3', 'S4']}, gc_dict.groups)

        gc_list = GeneConv(groups=[['S1', 'S2'], ['S3', 'S4']])
        self.assertEqual({'Group0': ['S1', 'S2'], 'Group1': ['S3', 'S4']}, gc_list.groups)

        gc_none = GeneConv()
        self.assertIsNone(gc_none.groups)

    def test_rust_matches_python_fallback_exactly(self):
        """
        The Rust GENECONV kernel uses a CPython-`random`-compatible generator
        (see src/pyrandom.rs), so its permutation p-values should match the
        pure-Python fallback bit-for-bit, not merely fall within a range.
        """
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")

        basepath = os.path.dirname(os.path.abspath(__file__))
        cases = [
            ('long.fasta', {}),
            ('CRF_07_test.fasta', {}),
            ('long.fasta', {'ignore_indels': True}),
            ('short.fasta', {}),
            ('short.fasta', {'gscale': 2, 'min_score': 3}),
            ('long.fasta', {'find_outer_sequence': False}),
            ('short.fasta', {'find_outer_sequence': False}),
            ('long.fasta', {'find_outer_pair': True}),
            ('short.fasta', {'find_outer_pair': True}),
            ('long.fasta', {'find_outer_sequence': False, 'find_outer_pair': True}),
        ]
        for fasta_name, kwargs in cases:
            with self.subTest(fasta=fasta_name, kwargs=kwargs):
                with open(os.path.join(basepath, fasta_name)) as handle:
                    names, seqs = read_fasta(handle)

                gc = GeneConv(**kwargs)
                rust_result = gc.scan_alignment(names, seqs)

                backend.HAS_RUST = False
                try:
                    python_result = gc.scan_alignment(names, seqs)
                finally:
                    backend.HAS_RUST = True

                self.assertEqual(python_result, rust_result)

    def test_outer_sequence_fragments_found_by_default(self):
        """
        GENECONV's own documentation
        (https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html) states
        that "By default, GENECONV looks for significant inner and outer
        sequence fragments." An outer-sequence fragment is a maximal run of
        polymorphic sites where a single sequence has a unique base (shared
        with no other sequence), suggestive of gene conversion from outside
        the alignment. These are reported using the same `['-', '-']`
        parents sentinel already used elsewhere in this module (see
        `parse_output`) for "not a real pair".
        """
        basepath = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(basepath, 'long.fasta')) as handle:
            names, seqs = read_fasta(handle)

        gc = GeneConv(max_pvalue=1.0)
        results = gc.scan_alignment(names, seqs)
        outer = [r for r in results if list(r[1]) == ['-', '-']]
        inner = [r for r in results if list(r[1]) != ['-', '-']]
        self.assertTrue(outer, "expected at least one outer-sequence fragment")
        self.assertTrue(inner, "expected at least one inner (pairwise) fragment")
        for rec, parents, (start, end), pvalue in outer:
            self.assertIn(rec, names)
            self.assertEqual(['-', '-'], list(parents))
            self.assertLessEqual(start, end)
            self.assertGreaterEqual(float(pvalue), 0.0)
            self.assertLessEqual(float(pvalue), 1.0)

    def test_find_outer_sequence_false_disables_outer_fragments(self):
        basepath = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(basepath, 'long.fasta')) as handle:
            names, seqs = read_fasta(handle)

        gc = GeneConv(max_pvalue=1.0, find_outer_sequence=False)
        results = gc.scan_alignment(names, seqs)
        outer = [r for r in results if list(r[1]) == ['-', '-']]
        self.assertEqual([], outer)

    def test_outer_pair_fragments_not_found_by_default(self):
        """
        GENECONV's own documentation
        (https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html) states
        that outer-pair fragments are NOT searched for unless explicitly
        requested: "To have GENECONV look for significant outer pair or
        outer group fragments, enter -Outerpair or -Outergroup" (unlike
        outer-sequence fragments, which ARE on by default).
        """
        basepath = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(basepath, 'long.fasta')) as handle:
            names, seqs = read_fasta(handle)

        gc = GeneConv(max_pvalue=1.0)
        results = gc.scan_alignment(names, seqs)
        outer_pair = [r for r in results if r[1][0] == r[1][1] and r[1][0] != '-']
        self.assertEqual([], outer_pair)

    def test_outer_pair_fragments_found_when_enabled(self):
        """
        An outer-pair fragment is a maximal run of polymorphic sites where
        a PAIR of sequences DIFFER (the mirror image of an inner fragment,
        which requires agreement), suggestive of a gene conversion event
        from a third, possibly-unsampled sequence. Reported with
        `parents=[name, name]` (the second sequence's name duplicated in
        both slots) to distinguish it from an inner fragment's
        `[name, '-']` and an outer-sequence fragment's `['-', '-']`.
        """
        basepath = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(basepath, 'long.fasta')) as handle:
            names, seqs = read_fasta(handle)

        gc = GeneConv(max_pvalue=1.0, find_outer_pair=True)
        results = gc.scan_alignment(names, seqs)
        outer_pair = [r for r in results if r[1][0] == r[1][1] and r[1][0] != '-']
        self.assertTrue(outer_pair, "expected at least one outer-pair fragment")
        for rec, parents, (start, end), pvalue in outer_pair:
            self.assertIn(rec, names)
            self.assertEqual(parents[0], parents[1])
            self.assertIn(parents[0], names)
            self.assertNotEqual(rec.strip(), parents[0].strip())
            self.assertLessEqual(start, end)
            self.assertGreaterEqual(float(pvalue), 0.0)
            self.assertLessEqual(float(pvalue), 1.0)

    def test_outer_group_fragments_require_both_flag_and_groups(self):
        """
        GENECONV's own documentation
        (https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html) states
        that outer-group fragments "are defined only if an alignment has a
        group structure" AND are off by default like outer-pair fragments
        ("To have GENECONV look for significant outer pair or outer group
        fragments, enter -Outerpair or -Outergroup"). So neither
        find_outer_group alone nor groups alone should produce any
        outer-group fragments; both are required together.
        """
        basepath = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(basepath, 'long.fasta')) as handle:
            names, seqs = read_fasta(handle)
        groups = {'GroupA': [names[0], names[1]], 'GroupB': [names[2], names[3]]}

        def outer_group_fragments(results):
            return [r for r in results if list(r[1]) == ['GROUP', 'GROUP']]

        # find_outer_group=True but no groups set: no-op.
        gc_no_groups = GeneConv(max_pvalue=1.0, find_outer_group=True)
        self.assertEqual([], outer_group_fragments(gc_no_groups.scan_alignment(names, seqs)))

        # groups set but find_outer_group defaults to False: no-op.
        gc_no_flag = GeneConv(max_pvalue=1.0, groups=groups)
        self.assertEqual([], outer_group_fragments(gc_no_flag.scan_alignment(names, seqs)))

    def test_outer_group_fragments_found_when_enabled(self):
        """
        An outer-group fragment is a maximal run of polymorphic sites where
        a whole GROUP of sequences is polymorphic (varies internally),
        suggestive of a gene conversion event into that group from
        outside it. Reported with `rec` set to the group's label and
        `parents=['GROUP', 'GROUP']`, distinct from the inner,
        outer-sequence, and outer-pair conventions.
        """
        basepath = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(basepath, 'long.fasta')) as handle:
            names, seqs = read_fasta(handle)
        groups = {'GroupA': [names[0], names[1]], 'GroupB': [names[2], names[3]]}

        gc = GeneConv(max_pvalue=1.0, find_outer_group=True, groups=groups)
        results = gc.scan_alignment(names, seqs)
        outer_group = [r for r in results if list(r[1]) == ['GROUP', 'GROUP']]
        self.assertTrue(outer_group, "expected at least one outer-group fragment")
        for rec, parents, (start, end), pvalue in outer_group:
            self.assertIn(rec, groups.keys())
            self.assertEqual(['GROUP', 'GROUP'], list(parents))
            self.assertLessEqual(start, end)
            self.assertGreaterEqual(float(pvalue), 0.0)
            self.assertLessEqual(float(pvalue), 1.0)

    @staticmethod
    def _build_wraparound_alignment():
        """
        A synthetic alignment where sequences A and B agree on a run of
        sites that straddles the alignment boundary (the last 5 sites and
        the first 5 sites), but differ everywhere else. A third sequence C
        differs from both everywhere, just to keep every site polymorphic.
        Without circular scanning this run is split into two much weaker
        fragments (positions 1-5 and 36-40); with it enabled, it should be
        found as a single, more significant wrapped fragment.
        """
        n = 40
        seq_a = ['A'] * n
        seq_b = ['A'] * n
        seq_c = ['G'] * n
        wraparound_sites = list(range(35, 40)) + list(range(0, 5))
        for i in wraparound_sites:
            seq_a[i] = 'T'
            seq_b[i] = 'T'
        for i in range(5, 35):
            seq_a[i] = 'A'
            seq_b[i] = 'C'
        names = ['A', 'B', 'C']
        seqs = [''.join(seq_a), ''.join(seq_b), ''.join(seq_c)]
        return names, seqs

    def test_circular_false_by_default_splits_wraparound_run(self):
        names, seqs = self._build_wraparound_alignment()
        gc = GeneConv(max_pvalue=1.0, min_score=2, min_poly=2)
        self.assertFalse(gc.circular)
        results = gc.scan_alignment(names, seqs)
        # No fragment should have start > end (the only way a wrapped
        # fragment is represented) when circular scanning is off.
        for _rec, _parents, (start, end), _pvalue in results:
            self.assertLessEqual(start, end)

    def test_circular_true_finds_wraparound_fragment(self):
        """
        Matches GENECONV's `-Circular` option ("round-the-corner"
        fragments) for circular genomes. A wrapped fragment is reported
        with `start > end` (both real 1-based alignment positions).
        """
        names, seqs = self._build_wraparound_alignment()
        gc = GeneConv(max_pvalue=1.0, min_score=2, min_poly=2, circular=True)
        results = gc.scan_alignment(names, seqs)
        wrapped = [r for r in results if r[2][0] > r[2][1]]
        self.assertTrue(wrapped, "expected at least one wrapped (circular) fragment")
        rec, parents, (start, end), pvalue = wrapped[0]
        self.assertEqual('A', rec)
        self.assertEqual(['B', '-'], list(parents))
        self.assertEqual(36, start)
        self.assertEqual(5, end)
        # The merged wraparound fragment should be far more significant
        # than either of the two split halves found without circular
        # scanning (each had p ~= 0.11 in the non-circular case above).
        self.assertLess(float(pvalue), 0.01)

    def test_parse_results(self):
        random.seed(9)
        # Test small example with default settings
        long_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'long.fasta')
        exec_result = self.gc_default.execute(long_seq_path)
        self.assertTrue(exec_result)
        for rec, parents, locs, pvalue in exec_result:
            self.assertIsInstance(rec, str)
            self.assertEqual(2, len(parents))
            self.assertLessEqual(locs[0], locs[1])
            self.assertGreaterEqual(float(pvalue), 0.0)
            self.assertLessEqual(float(pvalue), 1.0)
        with tempfile.NamedTemporaryFile('w', suffix='.frags') as handle:
            handle.write('# header\n')
            handle.write('1 Test2;Test3 204 0.00002 1 204\n')
            handle.write('2 Test4 193 0.02202 151 193\n')
            handle.flush()
            expected = [('Test2', ['Test3', '-'], (1, 204), '0.00002'),
                        ('Test4', ['-', '-'], (151, 193), '0.02202')]
            result = self.gc_default.parse_output(handle.name)
            self.assertEqual(expected, result)

        # Test BC_07 with default settings
        hiv_seq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CRF_07_test.fasta')
        exec_result = self.gc_default.execute(hiv_seq_path)
        self.assertTrue(exec_result)
        for rec, parents, locs, pvalue in exec_result:
            self.assertIsInstance(rec, str)
            self.assertEqual(2, len(parents))
            self.assertLessEqual(locs[0], locs[1])
            self.assertGreaterEqual(float(pvalue), 0.0)
            self.assertLessEqual(float(pvalue), 1.0)


if __name__ == '__main__':
    unittest.main()
