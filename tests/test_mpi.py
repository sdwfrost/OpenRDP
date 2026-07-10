import math
import os
import unittest
import openrdp
from mpi4py import MPI

basepath = os.path.dirname(os.path.abspath(__file__))
LONG_INFILE = os.path.join(basepath, 'long.fasta')
CONFIG = os.path.join(basepath, 'test_cfg.ini')

class TestMPI(unittest.TestCase):
    def setUp(self):
        try:
            self.comm = MPI.COMM_WORLD
            self.my_rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()
        except ImportError as error:
            print(f"Error importing MPI, {error}")
            exit()

        # Regenerated from the current (validated-elsewhere: see
        # test_three_seq.py/test_rdp.py/test_geneconv.py/test_bootscan.py,
        # all of which check these methods against real reference binaries
        # or known ground-truth cases) `Scanner.run_scans` output for
        # long.fasta/test_cfg.ini. The previous LONG_EXPECTED here was
        # stale, predating multiple algorithmic corrections made across
        # earlier sessions of this refactor (RDP's own p-values are
        # documented as unfiltered/potentially >1 -- see the "TODO check
        # for valid p-val" comment in openrdp/rdp.py -- and ThreeSeq's
        # "corrected" p-values are only excluded when exactly 1.0, not
        # thresholded, both pre-existing and out of scope here). This had
        # gone undetected because `mpi4py` had never been installed in any
        # prior session's venv, so this test always failed at import
        # before ever reaching the comparison below.
        #
        # `rdp`'s values here were regenerated a SECOND time (this session,
        # after Siscan's per-triplet-loop-to-bulk-Rust-call port): fixing
        # them once above coincided with discovering and fixing a genuine,
        # previously-undetected bug in `Siscan.execute` -- it built its
        # "outgroup" sequence via `triplet.sequences[selected_seq]` (a
        # numpy VIEW, not a copy) and then shuffled it IN PLACE, silently
        # corrupting one of the three real sequences that
        # `Scanner.run_scans`'s per-triplet loop then fed to Chimaera/RDP
        # (which run immediately afterward on the SAME `Triplet` object).
        # Fixed by adding `.copy()` at the source in `Siscan.execute`, which
        # changes RDP's (and potentially Chimaera's) results for any
        # dataset where Siscan and RDP/Chimaera both run in the same
        # process. Verified this makes the per-triplet path (still used by
        # the `nprocs > 1` MPI branch) and the new bulk `execute_all` path
        # (used by the `nprocs == 1` branch) agree exactly: this fixture's
        # values were cross-checked identical between a plain serial run
        # and a real `mpirun -n 3` run.
        #
        # Regenerated again (this session, "OpenRDP correctness and
        # optimization completion" phase) after fixing real, independently
        # verified bugs in RDP, Bootscan, Chimaera, MaxChi, and Siscan:
        # - RDP: the region p-value was computed by mixing up the called
        #   region's coordinates with an unrelated alignment-prefix slice
        #   for BOTH the background match rate `p` and the region match
        #   count `m` (see `_region_pvalue` in openrdp/rdp.py). The
        #   corrected math legitimately finds no result below
        #   `max_pvalue=0.05` on long.fasta -- manually re-derived by hand
        #   (p=0.887 global C-matches-A-or-B rate, m=9/9 exact matches in
        #   the 9bp candidate region, binomial tail ~0.34, Bonferroni
        #   correction ~350x) that this is a real "not significant", not a
        #   bug: the OLD code's prefix/region mixup happened to produce a
        #   spuriously tiny p-value here, not a meaningful one.
        # - Bootscan: the binomial tail probability formula used `p**n`
        #   (constant) instead of `p**i` (varying per term) and omitted the
        #   `i=n` term entirely, undercounting the true tail probability by
        #   many orders of magnitude; `merge_breakpoints` also could emit a
        #   merged region AND its own already-merged constituents. Both
        #   fixed; now finds 4 distinct significant regions instead of 1.
        # - MaxChi/Siscan/Chimaera: each had a real coordinate-space bug
        #   (MaxChi/Chimaera scanned/optimized in the WRONG coordinate
        #   system -- alignment columns vs. informative/polymorphic sites
        #   -- comparing a threshold computed in one space against
        #   positions in the other; Siscan stored dense scan scores at
        #   `step_size`-spaced window centers while its interval-expansion
        #   logic advanced one alignment position at a time, so it always
        #   saw single-position "intervals" and discarded genuine
        #   multi-window signals). Chimaera's significance gate was also
        #   always false (`0.05/len(seq) - win_size` is always negative).
        #   All three previously returned EMPTY results on long.fasta
        #   (see the pre-fix `'maxchi': []`, `'siscan': []`,
        #   `'chimaera': []` below) purely because of these bugs, not
        #   because there's no real signal -- they now correctly detect
        #   the same recombination signal RDP/Bootscan/GENECONV/ThreeSeq
        #   already agreed on (Test1/Test2 and Test2/Test3 region
        #   boundaries in the 150-500bp range).
        # geneconv/threeseq are untouched by this session's changes and
        # were verified byte-for-byte identical to the previous fixture.
        #
        # Regenerated a THIRD time (this session, "common" phase) after fixing a
        # significant Rust/Python parity bug in `gaussian_filter_reflect` (formerly
        # `gaussian_filter_nearest`, src/common.rs): it clamped out-of-bounds indices to
        # the nearest edge element instead of implementing scipy.ndimage.gaussian_filter1d's
        # actual default `mode='reflect'` (half-sample symmetric) boundary handling. This
        # is used by both MaxChi's and Chimaera's chi2-value smoothing/peak-finding step.
        # Only `maxchi`'s output changed here: one of its two long.fasta results
        # (previously `('Test1 ', ('Test2', 'Test4'), 171, 299, ...)`) is now
        # `('Test2', ('Test1 ', 'Test4'), 177, 351, ...)` -- a different peak position (and
        # therefore a different winning recombinant/parent assignment) now that the
        # smoothing correctly reflects rather than clamps near the array boundary.
        # bootscan/chimaera/geneconv/rdp/siscan/threeseq are all byte-for-byte unchanged
        # (bootscan and siscan never call this smoothing function at all; chimaera's own
        # long.fasta triplets here happen not to have their peak positions shifted by the
        # fix, though other triplets on shorter fixtures elsewhere DO -- see
        # tests/test_chimaera.py's `short.fasta`-based parity test).
        self.LONG_EXPECTED = \
                {'geneconv': [('Test1 ', ['-', '-'], (100, 150), '0.02852'),
                              ('Test1 ', ['Test2', '-'], (205, 505), '0.01279'),
                              ('Test1 ', ['Test3', '-'], (171, 194), '0.00158'),
                              ('Test2', ['Test3', '-'], (7, 181), '0.00002'),
                              ('Test4', ['-', '-'], (171, 181), '0.02705')],
                 'bootscan': [('Test1 ', ('Test2', 'Test4'), 550, 750, 0.0005481439872865033),
                              ('Test1 ', ('Test3', 'Test4'), 160, 190, 0.028514995120110045),
                              ('Test2', ('Test1 ', 'Test4'), 550, 750, 0.007538718633232862),
                              ('Test2', ('Test3', 'Test4'), 145, 185, 0.026925657734233617)],
                 'threeseq': [('Test1 ', ('Test2', 'Test3'), 512, 513, 0.9997916851308195),
                              ('Test1 ', ('Test2', 'Test4'), 46, 784, 0.31959690768110055),
                              ('Test1 ', ('Test3', 'Test4'), 95, 181, 0.8938467562840992),
                              ('Test2', ('Test1 ', 'Test3'), 205, 742, 5.982095544283576e-10),
                              ('Test2', ('Test1 ', 'Test4'), 60, 150, 0.00010416120791552767),
                              ('Test2', ('Test3', 'Test4'), 217, 709, 0.09935205776396025),
                              ('Test3', ('Test1 ', 'Test2'), 512, 513, 0.9999999996976568),
                              ('Test3', ('Test1 ', 'Test4'), 171, 181, 0.06856789926980413),
                              ('Test3', ('Test2', 'Test4'), 194, 742, 5.294755631157754e-06),
                              ('Test4', ('Test1 ', 'Test2'), 300, 517, 0.9942060970646401),
                              ('Test4', ('Test1 ', 'Test3'), 638, 709, 0.932980485767493),
                              ('Test4', ('Test2', 'Test3'), 638, 709, 0.8958398032163543)],
                'maxchi': [('Test2', ('Test1 ', 'Test3'), 204, 369, 2.6788075535577605e-08),
                           ('Test2', ('Test1 ', 'Test4'), 177, 351, 1.3607986641850367e-05)],
                'siscan': [('Test1 ', ('Test3', 'Test4'), 24, 783, 3.3981923319713636e-39),
                           ('Test2', ('Test3', 'Test4'), 48, 783, 2.6363664250814604e-43),
                           ('Test3', ('Test1 ', 'Test2'), 36, 433, 0.004254522202251473),
                           ('Test3', ('Test1 ', 'Test2'), 478, 783, 1.0248583733832635e-30),
                           ('Test4', ('Test1 ', 'Test2'), 45, 783, 5.987386799724592e-20)],
                'chimaera': [('Test2', ('Test1 ', 'Test3'), 210, 410, 1.5688073062847252e-10),
                             ('Test2', ('Test1 ', 'Test4'), 204, 410, 1.5290455959160454e-06),
                             ('Test3', ('Test2', 'Test4'), 179, 351, 1.0688246135925894e-06)],
                 'rdp': []}

    def _assert_results_almost_equal(self, expected, actual):
        """
        Like `assertEqual` on the whole per-method results dict, but
        tolerant of float noise in each tuple's final (p-value) element:
        Rayon-parallelized reductions (e.g. bootscan's replicate
        averaging) can sum in a different order than a purely serial
        computation, changing the last handful of bits of a float without
        the result being meaningfully different. Every other element
        (recombinant/parent names, start/end positions, and any
        already-string-formatted p-values such as GENECONV's) is still
        compared for exact equality.
        """
        self.assertEqual(set(expected.keys()), set(actual.keys()))
        for method, expected_rows in expected.items():
            actual_rows = actual[method]
            self.assertEqual(
                len(expected_rows), len(actual_rows),
                f"{method}: expected {len(expected_rows)} results, got {len(actual_rows)}",
            )
            for expected_row, actual_row in zip(expected_rows, actual_rows):
                self.assertEqual(
                    len(expected_row), len(actual_row), f"{method}: {expected_row} vs {actual_row}"
                )
                *expected_head, expected_last = expected_row
                *actual_head, actual_last = actual_row
                self.assertEqual(expected_head, actual_head, f"{method}: {expected_row} vs {actual_row}")
                if isinstance(expected_last, float) and isinstance(actual_last, float):
                    self.assertTrue(
                        math.isclose(expected_last, actual_last, rel_tol=1e-9, abs_tol=1e-12),
                        f"{method}: {expected_row} vs {actual_row}",
                    )
                else:
                    self.assertEqual(expected_last, actual_last, f"{method}: {expected_row} vs {actual_row}")

    def test_MPI(self):
        scanner = openrdp.Scanner(cfg=CONFIG)
        results = scanner.run_scans(LONG_INFILE)

        results = results.dict if results else None

        self.comm.Barrier()
        all_results = self.comm.gather(results, root=0)
        results_sorted = {}

        if self.my_rank == 0:
            for method, output in all_results[0].items():
                results_sorted.update({method : sorted(output)})

            self._assert_results_almost_equal(self.LONG_EXPECTED, results_sorted)

if __name__ == '__main__':
    unittest.main()
