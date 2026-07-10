import unittest

import numpy as np

from openrdp import backend


class TestRustBackend(unittest.TestCase):
    def test_as_bytes_handles_explicit_unicode_byte_order(self):
        expected = b"ACGT"
        for byte_order in ("<", ">"):
            array = np.array(list("ACGT"), dtype=f"{byte_order}U1")
            self.assertEqual(expected, backend._as_bytes(array))

    def test_backend_kernels_match_python_shapes(self):
        self.assertEqual(0.25, backend.percent_diff(np.array(list("ACGT")), np.array(list("ACGA"))))
        self.assertEqual(
            [[3, 1, 4], [3, 1, 4], [6, 2, 8]],
            backend.maxchi_table("ACGT", "ACGA", "AAAA", "AAAT").tolist()
        )
        self.assertEqual(
            [[2, 2, 4], [1, 3, 4], [3, 5, 8]],
            backend.chimaera_table([1, 0, 0, 0], [1, 1, 0, 0], 4)
        )

    def test_rayon_backend_is_available_when_extension_is_built(self):
        if backend.HAS_RUST:
            self.assertGreaterEqual(backend._rust.rayon_num_threads(), 1)

    def test_triplet_site_indices(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        sequences = np.array([
            list("AAAC"),
            list("AAGT"),
            list("ACGT"),
        ])
        poly_sites, info_sites, uninfo_sites = backend.triplet_site_indices(sequences)
        self.assertEqual([1, 2, 3], poly_sites)
        self.assertEqual([1, 2, 3], info_sites)
        self.assertEqual([0], uninfo_sites)

    def test_siscan_shuffle_zscore(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        parent1 = np.array(list("AGCTACTG"))
        parent2 = np.array(list("CGCTTGGT"))
        recombinant = np.array(list("GTGAAGGA"))
        out = np.array(list("TCTGCAAG"))
        zscore = backend.siscan_shuffle_zscore(parent1, parent2, recombinant, out, (True, 1), 64, 1)
        self.assertTrue(np.isfinite(zscore))

    def test_siscan_window_zscores(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        sequences = np.array([
            list("AGCTACTG"),
            list("CGCTTGGT"),
            list("GTGAAGGA"),
        ])
        out = np.array(list("TCTGCAAG"))
        pattern_values, sum_values = backend.siscan_window_zscores(sequences, out, 8, 4, 2, 32, 1)
        self.assertEqual(8, len(pattern_values))
        self.assertEqual(15, len(pattern_values[2]))
        self.assertEqual(8, len(sum_values))
        self.assertEqual(9, len(sum_values[2]))
        self.assertTrue(np.isfinite(pattern_values[2][0]))

    def test_siscan_dense_window_scan_preserves_compact_bounds(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        sequences = np.array([
            list("AGCTACTG"),
            list("CGCTTGGT"),
            list("GTGAAGGA"),
        ])
        out = np.array(list("TCTGCAAG"))
        dense_pattern, dense_sum, window_bounds = backend.siscan_window_scan_dense(
            sequences, out, 8, 4, 2, 32, 1
        )
        self.assertEqual((4, 15), dense_pattern.shape)
        self.assertEqual((4, 9), dense_sum.shape)
        np.testing.assert_array_equal(
            np.array([[0, 3], [2, 5], [4, 7], [6, 7]]),
            window_bounds,
        )

        public_pattern, public_sum = backend.siscan_window_zscores(sequences, out, 8, 4, 2, 32, 1)
        np.testing.assert_allclose(public_pattern[2], dense_pattern[0])
        np.testing.assert_allclose(public_pattern[4], dense_pattern[1])
        np.testing.assert_allclose(public_sum[2], dense_sum[0])
        np.testing.assert_allclose(public_sum[4], dense_sum[1])
        self.assertTrue(np.all(public_pattern[7] == 0.0))

    def test_bootscan_distances(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        rows = np.array([list("AAAA"), list("AAAT"), list("AATT")])
        distances = backend.bootscan_distances(rows, None, [0, 1, 2, 3])
        self.assertEqual(3, len(distances))
        self.assertGreater(distances[0], 0.0)
        self.assertGreater(distances[1], distances[0])

    def test_bootscan_distance_replicates(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        rows = np.array([list("AAAA"), list("AAAT"), list("AATT")])
        distances = backend.bootscan_distance_replicates(rows, None, [[0, 1, 2, 3], [0, 0, 1, 1]])
        self.assertIsInstance(distances, np.ndarray)
        self.assertEqual((2, 3), distances.shape)
        self.assertGreater(distances[0][1], distances[0][0])

    def test_geneconv_scan(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        names = ["A", "B", "C"]
        seqs = ["ACGTACGTACGTACGTACGT", "ACGTACGAACGTACGTACGT", "TCGTACGTACGTACGTACGA"]
        results = backend.geneconv_scan(names, seqs, 1.0, False, 1, 2, 2.0, 1, 199, 1)
        for rec, parents, locs, pvalue in results:
            self.assertIn(rec, names)
            self.assertEqual(2, len(parents))
            self.assertLessEqual(locs[0], locs[1])
            self.assertGreaterEqual(float(pvalue), 0.0)
            self.assertLessEqual(float(pvalue), 1.0)

    def test_merge_breakpoints_numeric(self):
        if not backend.HAS_RUST:
            self.skipTest("Rust backend is not built")
        raw_results = [
            ("R", ("B", "A"), 1, 5, 0.1),
            ("R", ("A", "B"), 4, 9, 0.2),
            ("R", ("A", "C"), 10, 12, 0.3),
        ]
        self.assertEqual(
            [
                ("R", ("A", "B"), 1, 9, 0.1),
                ("R", ("A", "C"), 10, 12, 0.3),
            ],
            backend.merge_breakpoints(raw_results),
        )


if __name__ == '__main__':
    unittest.main()
