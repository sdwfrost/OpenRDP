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
        self.LONG_EXPECTED = \
                {'geneconv': [('Test1 ', ['-', '-'], (100, 150), '0.02852'),
                              ('Test1 ', ['Test2', '-'], (205, 505), '0.01279'),
                              ('Test1 ', ['Test3', '-'], (171, 194), '0.00158'),
                              ('Test2', ['Test3', '-'], (7, 181), '0.00002'),
                              ('Test4', ['-', '-'], (171, 181), '0.02705')],
                 'bootscan': [('Test2', ('Test1 ', 'Test3'), 760, 765, 0.06513627245570743)],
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
                'maxchi': [],
                'siscan': [],
                'chimaera': [],
                 'rdp': [('Test1 ', ('Test2', 'Test3'), 6, 15, 0.0417312782024892),
                         ('Test1 ', ('Test3', 'Test4'), 6, 504, 9.347604476595478e-69),
                         ('Test4', ('Test2', 'Test3'), 36, 481, 1.4806790370395643e-52)]}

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
