import os
import unittest
import warnings
from unittest import mock

from openrdp.common import read_fasta
from openrdp import Scanner, _configure_rayon_threads_for_mpi
from io import StringIO


class TestMain(unittest.TestCase):
    def setUp(self):
        self.scanner = Scanner()

    def test_convert_fasta(self):
        test_fasta = ">A\nATGCTGACGACGTAGCAGGTAA\n>B\nAACCTTGGTGCGAAATGCAAGT\n" \
                     ">C\nAGCTGACAGCGATGAGCGAATG\n>D\nATGCGACTAGCTAGCTAGAGGC\n" \
                     ">E\nACCGAGCGATATCGATCGATGA\n"
        exp_names = ['A', 'B', 'C', 'D', 'E']
        exp_seqs = ['ATGCTGACGACGTAGCAGGTAA',
                    'AACCTTGGTGCGAAATGCAAGT',
                    'AGCTGACAGCGATGAGCGAATG',
                    'ATGCGACTAGCTAGCTAGAGGC',
                    'ACCGAGCGATATCGATCGATGA']
        res_names, res_seqs = read_fasta(StringIO(test_fasta))
        self.assertEqual(exp_names, res_names)
        self.assertEqual(exp_seqs, res_seqs)

    def test_valid_alignment(self):
        aln1 = StringIO(">seq1\nATGCGCGC\n>seq2\nATGCTCGC\n")
        self.scanner._import_data(aln1)

        aln2 = StringIO(">seq3\nATGCGCGC\n>seq4\nTGACACAATGC\n")
        with self.assertRaises(SystemExit):
            self.scanner._import_data(aln2)

    def test_valid_chars(self):
        aln3 = StringIO('>seq1\nZXCXZATC\n>seq2\nATCATATC\n>seq3\nTGTTCAGA\n')
        with self.assertRaises(SystemExit):
            self.scanner._import_data(aln3)


class TestRunScansRefMode(unittest.TestCase):
    """
    First end-to-end (Scanner.run_scans) test of reference-alignment mode.
    Before this, only unit/constructor-level tests exercised `ref_align`
    (test_bootscan.py, test_common.py, test_rdp.py) -- nothing called
    `run_scans(infile, ref_file=...)` itself, so the whole pipeline (UPGMA
    tree setup, per-method ref-mode dispatch, and the ThreeSeq/GENECONV
    ref_file gap below) had zero regression coverage.
    """
    basepath = os.path.dirname(os.path.abspath(__file__))
    SHORT_INFILE = os.path.join(basepath, 'short.fasta')
    SHORT_REFFILE = os.path.join(basepath, 'short_ref.fasta')
    CONFIG = os.path.join(basepath, 'test_cfg.ini')

    def test_ref_file_runs_end_to_end_and_warns_for_unsupported_methods(self):
        # bootscan supports ref-mode; threeseq does not (see the ref_file
        # handling in Scanner.run_scans) -- selecting both in the same run
        # exercises both the normal ref-mode path and the new warning.
        scanner = Scanner(cfg=self.CONFIG, methods=['bootscan', 'threeseq'])

        with self.assertWarns(UserWarning) as cm:
            results = scanner.run_scans(self.SHORT_INFILE, ref_file=self.SHORT_REFFILE)

        self.assertIn('threeseq', str(cm.warning))
        self.assertIn('ref_file', str(cm.warning))

        # Doesn't crash, and both methods still produce a (possibly empty)
        # results list keyed by their alias.
        self.assertIn('bootscan', results.dict)
        self.assertIn('threeseq', results.dict)
        self.assertIsInstance(results.dict['bootscan'], list)
        self.assertIsInstance(results.dict['threeseq'], list)

    def test_ref_file_does_not_warn_when_only_ref_mode_methods_selected(self):
        scanner = Scanner(cfg=self.CONFIG, methods=['bootscan'])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            scanner.run_scans(self.SHORT_INFILE, ref_file=self.SHORT_REFFILE)

        self.assertEqual([], caught)


class TestRunScansWorkAvoidance(unittest.TestCase):
    basepath = os.path.dirname(os.path.abspath(__file__))
    SHORT_INFILE = os.path.join(basepath, 'short.fasta')
    CONFIG = os.path.join(basepath, 'test_cfg.ini')

    def test_skips_upgma_when_siscan_is_not_selected(self):
        scanner = Scanner(cfg=self.CONFIG, methods=['threeseq'])
        with mock.patch('openrdp.setup_upgma') as setup_upgma:
            scanner.run_scans(self.SHORT_INFILE)
        setup_upgma.assert_not_called()


class TestConfigureRayonThreadsForMpi(unittest.TestCase):
    """
    Tests for `_configure_rayon_threads_for_mpi`, which sizes the Rust
    backend's Rayon thread pool per-MPI-rank to avoid oversubscribing a
    node's CPUs when multiple ranks share it (see that function's
    docstring in openrdp/__init__.py for the full rationale). Uses a
    lightweight fake `comm` (not real mpi4py) for the ranks-per-node
    arithmetic, but skips if mpi4py itself isn't importable, since the
    function imports `mpi4py.MPI` internally to reference
    `MPI.COMM_TYPE_SHARED`.
    """

    class _FakeNodeComm:
        def __init__(self, size):
            self._size = size
            self.freed = False

        def Get_size(self):
            return self._size

        def Free(self):
            self.freed = True

    class _FakeComm:
        """Duck-types just enough of mpi4py.Comm's interface for
        `_configure_rayon_threads_for_mpi`: a `Split_type` call that
        returns a node-local sub-communicator of a fixed, test-controlled
        size."""

        def __init__(self, ranks_per_node):
            self.node_comm = TestConfigureRayonThreadsForMpi._FakeNodeComm(ranks_per_node)

        def Split_type(self, split_type):
            return self.node_comm

    def setUp(self):
        try:
            import mpi4py  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("mpi4py is not installed")
        self._saved_env = os.environ.pop('RAYON_NUM_THREADS', None)

    def tearDown(self):
        if self._saved_env is None:
            os.environ.pop('RAYON_NUM_THREADS', None)
        else:
            os.environ['RAYON_NUM_THREADS'] = self._saved_env

    def test_divides_cores_evenly_across_ranks_on_the_node(self):
        fake_comm = self._FakeComm(ranks_per_node=4)
        with mock.patch('os.cpu_count', return_value=10):
            _configure_rayon_threads_for_mpi(fake_comm)
        # 10 cores // 4 ranks-per-node == 2 threads/rank (matches a real
        # 4-rank/10-core run verified manually with `mpirun -n 4`).
        self.assertEqual('2', os.environ['RAYON_NUM_THREADS'])
        self.assertTrue(fake_comm.node_comm.freed)

    def test_never_rounds_down_to_zero_threads(self):
        # More ranks-per-node than cores (e.g. an oversubscribed/tiny
        # node) must still leave every rank at least 1 thread, not 0.
        fake_comm = self._FakeComm(ranks_per_node=32)
        with mock.patch('os.cpu_count', return_value=10):
            _configure_rayon_threads_for_mpi(fake_comm)
        self.assertEqual('1', os.environ['RAYON_NUM_THREADS'])

    def test_single_rank_per_node_uses_all_cores(self):
        fake_comm = self._FakeComm(ranks_per_node=1)
        with mock.patch('os.cpu_count', return_value=10):
            _configure_rayon_threads_for_mpi(fake_comm)
        self.assertEqual('10', os.environ['RAYON_NUM_THREADS'])

    def test_respects_explicit_user_override(self):
        os.environ['RAYON_NUM_THREADS'] = '7'
        fake_comm = self._FakeComm(ranks_per_node=4)
        with mock.patch('os.cpu_count', return_value=10):
            _configure_rayon_threads_for_mpi(fake_comm)
        self.assertEqual('7', os.environ['RAYON_NUM_THREADS'])
        # Should not even need to query the (fake) communicator when an
        # override is already present.
        self.assertFalse(fake_comm.node_comm.freed)


if __name__ == '__main__':
    unittest.main()
