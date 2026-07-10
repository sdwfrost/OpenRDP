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
        self.comm = MPI.COMM_WORLD
        self.my_rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()

        # Method-level tests validate the statistical and coordinate oracles;
        # this fixture locks the complete serial/MPI orchestration output.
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
        """Compare result structure exactly, allowing only p-value roundoff."""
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
                self.assertEqual(
                    expected_head, actual_head, f"{method}: {expected_row} vs {actual_row}"
                )
                if isinstance(expected_last, float) and isinstance(actual_last, float):
                    self.assertTrue(
                        math.isclose(expected_last, actual_last, rel_tol=1e-9, abs_tol=1e-12),
                        f"{method}: {expected_row} vs {actual_row}",
                    )
                else:
                    self.assertEqual(
                        expected_last, actual_last, f"{method}: {expected_row} vs {actual_row}"
                    )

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
