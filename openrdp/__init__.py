import _io
import sys
import os
import configparser
import warnings
import numpy as np
from collections import OrderedDict
from scipy.special import comb as ncomb

from openrdp import __path__ as basepath
from openrdp.bootscan import Bootscan
from openrdp.chimaera import Chimaera
from openrdp.common import TripletGenerator, Triplet, read_fasta
from openrdp.geneconv import GeneConv
from openrdp.maxchi import MaxChi
from openrdp.rdp import RdpMethod
from openrdp.siscan import Siscan
from openrdp.threeseq import ThreeSeq
from openrdp.common import *


# list of all recombination detection methods
aliases = {
    'geneconv': {'key': "Geneconv", 'method': GeneConv},
    'bootscan': {'key': 'Bootscan', 'method': Bootscan},
    'maxchi': {'key': 'MaxChi', 'method': MaxChi},
    'siscan': {'key': 'Siscan', 'method': Siscan},
    'chimaera': {'key': "Chimaera", 'method': Chimaera},
    'threeseq': {'key': "3Seq", 'method': ThreeSeq},
    'rdp': {'key': "RDP", 'method': RdpMethod}
}
DNA_ALPHABET = ['A', 'T', 'G', 'C', '-', 'N']


def _configure_rayon_threads_for_mpi(comm):
    """
    Size the Rust backend's Rayon thread pool to avoid oversubscription
    when running under MPI with multiple ranks per node.

    The Rust backend (`openrdp._rust`) parallelizes its own hot kernels
    (`siscan_window_zscores`, `threeseq_scan`, `geneconv_scan`, etc.) with
    Rayon, which lazily builds a single global thread pool on first use,
    sized to `RAYON_NUM_THREADS` if set, else to the number of logical
    CPUs on the machine (see `rayon::current_num_threads`, exposed via
    `openrdp._rust.rayon_num_threads()`). This sizing is entirely
    per-process and has no awareness of MPI: each MPI rank is a separate
    OS process that independently imports the extension and builds its
    own full-machine-sized pool. If multiple ranks share a node (the
    common case for `mpiexec -n N` without one rank per node), every rank
    would otherwise try to use ALL of that node's cores at once --
    `ranks_per_node * ncores` threads contending for `ncores` cores,
    which oversubscribes the CPU and can make the MPI run slower than
    running fewer, unconstrained ranks.

    This splits `comm` by shared-memory locality (`MPI.COMM_TYPE_SHARED`,
    i.e. "which ranks are on the same physical node as me") to count
    `ranks_per_node`, then sets `RAYON_NUM_THREADS` (if the user hasn't
    already set it explicitly) to `ncores // ranks_per_node` for this
    process, so all ranks on a node collectively use roughly one thread
    per core rather than each independently claiming all of them. This
    must happen before any Rust backend call in this process, since
    Rayon's global pool is built lazily on first use and reads the env
    var at that point, not afterwards; `run_scans` calls this
    immediately after determining `nprocs`/`my_rank`, before any
    `backend.*` call (triplet/tree construction at this point is pure
    Python/numpy).
    """
    if 'RAYON_NUM_THREADS' in os.environ:
        # Respect an explicit user override unconditionally.
        return
    from mpi4py import MPI
    node_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    ranks_per_node = node_comm.Get_size()
    node_comm.Free()
    ncores = os.cpu_count() or 1
    threads_per_rank = max(1, ncores // max(1, ranks_per_node))
    os.environ['RAYON_NUM_THREADS'] = str(threads_per_rank)


class ScanResults:
    """ Object to return from Scanner, derived from dict """
    def __init__(self, d):
        self.dict = d

    def write(self, outfile):
        """
        Return CSV-formatted string suitable for writing to a file
        :param outfile:  file to write output
        """
        outfile.write('Method,Start,End,Recombinant,Parent1,Parent2,Pvalue\n')
        for method, events in self.dict.items():
            for e in events:
                if method == 'geneconv':
                    outfile.write(f'Geneconv,{e[2][0]},{e[2][1]},{e[0]},{e[1][0]},{e[1][1]},{e[3]}\n')
                else:
                    outfile.write(f'{method.title()},{e[2]},{e[3]},{e[0]},{e[1][0]},{e[1][1]},{e[4]}\n')

    def __str__(self):
        """ Print results to console """
        outstr = '\n' + '\t'.join([
            'Method  ', 'Start', 'End', 'Recombinant', 'Parent1', 'Parent2',
            'Pvalue']) + '\n' + '-'*72 + '\n'

        for method, events in self.dict.items():
            key = aliases[method]['key']
            for e in events:
                if method == 'geneconv':
                    outstr += f"{key:<8}\t{e[2][0]}\t{e[2][1]}\t{e[0]:<11}\t" \
                              f"{e[1][0]:<7}\t{e[1][1]:<7}\t{float(e[3]):.2E}\n"
                else:
                    outstr += f"{key:<8}\t{e[2]}\t{e[3]}\t{e[0]:<11}\t" \
                              f"{e[1][0]:<7}\t{e[1][1]:<7}\t{float(e[4]):.2E}\n"
        return outstr

    def __getitem__(self, key):
        events = self.dict.get(key, None)
        if key == 'geneconv':
            return [{'start': e[2][0], 'end': e[2][1], 'recombinant': e[0],
                     'parent1': e[1][0], 'parent2': e[1][1], 'pvalue': float(e[3])}
                    for e in events]
        else:
            return [{'start': e[2], 'end': e[3], 'recombinant': e[0],
                     'parent1': e[1][0], 'parent2': e[1][1], 'pvalue': float(e[4])}
                    for e in events]

    def keys(self):
        return self.dict.keys()


class Scanner:
    def __init__(self, cfg=None, methods=None, verbose=False, seed=None, fail=None):
        """
        :param cfg:  str, path to configuration file.  Defaults to None, causing
                     each method to use default settings.
        :param methods:  tuple, names of methods to setup and run
        :param verbose:  bool, if True, type console messages
        """
        # Check that the OS is valid
        sp = sys.platform
        if sp not in ['win32', 'cygwin', 'darwin', 'linux']:
            print(f"Error: binaries do not support {sp} - please contact "
                  f"the developers at https://github.com/PoonLab/OpenRDP.")
            sys.exit()

        if methods is None:
            methods = list(aliases.keys())
        self.methods = methods
        self.verbose = verbose
        
        if seed is None:
            self.seed = 3
        else:
            self.seed = int(seed)

        if fail is None:
            self.fail = 100
        else:
            self.fail = int(fail)

        self.config = configparser.ConfigParser()
        self.cfg_file = cfg
        if self.cfg_file is None:
            # load default configuration from package file
            self.cfg_file = os.path.join(basepath[0], 'default.ini')
        self.print(f"Loading configuration from {self.cfg_file}")
        self.config.read(self.cfg_file)

        self.seq_names = []
        self.alignment = None  # np.array
        self.ref_names = []
        self.ref_align = None  # np.array

    def print(self, msg):
        """ Implements self.quiet """
        if self.verbose:
            print(msg)

    def get_config(self):
        """ Return ConfigParser as dict """
        d = {}
        for section in self.config.sections():
            d.update({section: {}})
            for key, val in self.config[section].items():
                if val.isnumeric() or val in ['True', 'False']:
                    val = eval(val)
                d[section].update({key: val})
        return d

    def set_config(self, usr):
        """
        Modify configuration by passing a dict with same structure
        :param usr:  dict, should be same structure as return value of get_config()
        """
        for section in self.config.sections():
            if section not in usr:
                continue
            for key in self.config[section]:
                if key not in usr[section]:
                    continue
                self.config[section][key] = str(usr[section][key])

    def _import_data(self, infile, is_ref=False):
        """
        Import labels and sequences from FASTA file and do some quality control.
        Stores sequences as a character matrix.
        :param infile:  str or File, input FASTA
        :param is_ref:  bool, specifies if infile is a query sequence or a reference
        """
        if type(infile) == str:
            if not os.path.exists(infile):
                print(f"Error: No file found at path {infile}")
                sys.exit(1)
            with open(infile) as handle:
                names, aln = read_fasta(handle)
        elif hasattr(infile, "read"):
            names, aln = read_fasta(infile)
        else:
            print(f"Error: Scanner.run_scans() must be called with a file path or File")
            sys.exit(1)

        # validate alignment
        seqlens = [len(s) for s in aln]
        if len(set(seqlens)) > 1:
            print(f"Error: {infile} does not appear to contain a valid alignment!")
            sys.exit(1)

        # Remove identical sequences
        unique = OrderedDict()  # remembers order that entries were added
        for label, seq in zip(names, aln):
            if seq not in unique:
                # validate sequence
                charset = set(seq)
                invalid = charset.difference(DNA_ALPHABET)
                if invalid:
                    print(f"Alignment contains invalid characters {''.join(invalid)}.")
                    print(f"Sequences can only contain {','.join(DNA_ALPHABET)}.")
                    sys.exit(1)
                unique.update({seq: []})
            unique[seq].append(label)

        new_aln = []
        if is_ref:
            self.ref_names = []
        else:
            self.seq_names = []
        for seq, labels in unique.items():
            if is_ref:
                self.ref_names.append(labels[0])
            else:
                self.seq_names.append(labels[0])
            if len(labels) > 1:
                for label in labels[1:]:
                    self.print(f"{label} is a duplicate of {labels[0]}")
            new_aln.append(seq)

        # Create an m x n array of sequences
        alignment = np.array(list(map(list, new_aln)))
        if is_ref:
            self.ref_align = alignment
        else:
            self.alignment = alignment

    def run_scans(self, infile, ref_file=None):  # pragma: no cover
        """
        Run the selected recombination detection analyses
        :param infile:  str, path to input FASTA file
        :param ref_file:  str, path to input FASTA reference file
        """
        # prepare return value
        results = ScanResults(dict([(method, {}) for method in aliases.keys()]))

        # Exit early if 3Seq and Geneconv are the only methods selected
        check = set(aliases.keys()).intersection(self.methods)
        if len(check) == 0:
            return results

        # Run internal methods
        self._import_data(infile)  # sets seq_names and alignment
        if ref_file:
            self._import_data(ref_file, True)

            # ThreeSeq and GeneConv have no reference-alignment mode at all
            # (neither ThreeSeq.__init__/execute nor GeneConv.__init__/execute
            # accepts a ref_align/ref_file-like parameter -- see the plain
            # `ThreeSeq(infile)` / `geneconv.execute(infile)` calls below,
            # which only ever see `infile`). Previously `ref_file` was
            # silently ignored for these two methods with no indication to
            # the caller, so a user selecting e.g. methods=['bootscan',
            # 'threeseq'] with a ref_file would get correct reference-mode
            # Bootscan results sitting right next to ThreeSeq results
            # computed over the *entire* (non-reference) alignment, with no
            # warning that the two used different inputs.
            ignored = [alias for alias in ('threeseq', 'geneconv') if alias in self.methods]
            if ignored:
                warnings.warn(
                    "ref_file was provided, but {} do{} not support reference-alignment mode "
                    "and will scan the full input alignment instead, ignoring ref_file.".format(
                        ' and '.join(ignored), 'es' if len(ignored) == 1 else ''),
                    stacklevel=2)

        tmethods = {}
        for alias, a in aliases.items():
            
            # handle bootsacn with mpi, not here
            if alias in ['threeseq', 'geneconv'] or alias not in self.methods:
                continue

            self.print(f"Setting up {alias} analysis...")
            
            if alias == 'bootscan':
                if self.config:
                    bootset = dict(self.config.items(a['key']))
                else:
                    bootset = None

            if self.config:
                settings = dict(self.config.items(a['key']))
                tmethod = a['method'](self.alignment, settings=settings, verbose=self.verbose,
                                    ref_align=self.ref_align if ref_file else None)
            else:
                tmethod = a['method'](self.alignment, verbose=self.verbose,
                                    ref_align=self.ref_align if ref_file else None)
            tmethods.update({alias: tmethod})

        # iterate over all triplets in the alignment
        if ref_file:
            total_num_trps = self.alignment.shape[0] * int(ncomb(self.ref_align.shape[0], 2))
        else:
            total_num_trps = int(ncomb(self.alignment.shape[0], 3))


        triplets = TripletGenerator(self.alignment, self.seq_names,
                                    ref_align=self.ref_align if ref_file else None,
                                    ref_names=self.ref_names if ref_file else None)

        # attempt at parallel processing
        try:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
            nprocs = comm.Get_size()
            my_rank = comm.Get_rank()

            if nprocs > 1:
                _configure_rayon_threads_for_mpi(comm)

        except ModuleNotFoundError:
            sys.stderr.write('Running in serial mode')
            nprocs = 1
            my_rank = 0

        
        # stops them from running over and over in every process
        # Run methods with external binaries
        if my_rank == 0: 

            # do upgma clustering to find major and minor parents
            tree, upgma_mat = setup_upgma(self.alignment, self.seq_names)
            tree, upgma_mat = upgma(tree, upgma_mat)

            # debugging            
            # def dfs(node):
            #     print(node.name, node.dist, node.p_dist)
            #     if not node.terminal:
            #         dfs(node.left)
            #         dfs(node.right)
            # dfs(tree[0])

            if 'threeseq' in self.methods:
                three_seq = ThreeSeq(infile)
                self.print("Starting 3Seq Analysis")
                results.dict['threeseq'] = three_seq.execute()
                self.print("Finished 3Seq Analysis")

            if 'geneconv' in self.methods:
                # Parse output file if available
                if self.config:
                    geneconv = GeneConv(settings=dict(self.config.items('Geneconv')))
                else:
                    geneconv = GeneConv()  # default config

                self.print("Starting GENECONV Analysis")
                results.dict['geneconv'] = geneconv.execute(infile)
                self.print("Finished GENECONV Analysis")


        if nprocs == 1:
            boot = None
            if 'bootscan' in self.methods:
                if bootset:
                    boot = aliases['bootscan']['method'](self.alignment, settings = bootset,
                                                        verbose=self.verbose, ref_align=self.ref_align if ref_file else None)
                else:
                    boot = aliases['bootscan']['method'](self.alignment,
                                                        verbose=self.verbose, ref_align=self.ref_align if ref_file else None)
                tmethods.update({'bootscan': boot})

            # Bulk, all-triplets Siscan path (see `Siscan.execute_all`'s
            # docstring / `siscan_scan_all`'s doc comment in src/siscan.rs
            # for the full rationale): scans every triplet combination in
            # ONE Rust call instead of once per triplet from this loop,
            # eliminating O(n^3)-multiplied per-triplet Python overhead.
            # Only applicable to the plain (non-reference-alignment) triplet
            # structure this loop otherwise assumes for siscan; falls back
            # to the per-triplet loop below if a reference alignment is in
            # use, or if the Rust extension isn't available.
            use_bulk_siscan = 'siscan' in tmethods and not ref_file
            if use_bulk_siscan:
                self.print("Starting Siscan Analysis")
                use_bulk_siscan = tmethods['siscan'].execute_all(self.seq_names, tree, self.seed)
                if use_bulk_siscan:
                    self.print("Finished Siscan Analysis")

            # Bulk, all-triplets RDP/MaxChi/Chimaera paths -- same
            # rationale as use_bulk_siscan above (see each method's own
            # execute_all docstring). MaxChi/Chimaera additionally require
            # fixed_win_size, matching their own per-triplet execute()'s
            # Rust-fast-path gating (the Rust kernel doesn't implement the
            # variable-window algorithm).
            use_bulk_rdp = 'rdp' in tmethods and not ref_file
            if use_bulk_rdp:
                self.print("Starting RDP Analysis")
                use_bulk_rdp = tmethods['rdp'].execute_all(self.seq_names)
                if use_bulk_rdp:
                    self.print("Finished RDP Analysis")

            use_bulk_maxchi = (
                'maxchi' in tmethods and not ref_file and tmethods['maxchi'].fixed_win_size
            )
            if use_bulk_maxchi:
                self.print("Starting MaxChi Analysis")
                use_bulk_maxchi = tmethods['maxchi'].execute_all(self.seq_names, fail=self.fail)
                if use_bulk_maxchi:
                    self.print("Finished MaxChi Analysis")

            use_bulk_chimaera = (
                'chimaera' in tmethods and not ref_file and tmethods['chimaera'].fixed_win_size
            )
            if use_bulk_chimaera:
                self.print("Starting Chimaera Analysis")
                use_bulk_chimaera = tmethods['chimaera'].execute_all(self.seq_names, fail=self.fail)
                if use_bulk_chimaera:
                    self.print("Finished Chimaera Analysis")

            # Bulk, all-triplets Bootscan path -- same rationale as the
            # other use_bulk_* paths above (see `Bootscan.execute_all`'s
            # docstring / `bootscan_execute_all`'s doc comment in
            # src/bootscan.rs). Unlike the others, this calls
            # `scan_in_memory` itself internally, so `bootscan_dists_by_window`
            # is only computed below as a fallback when bulk isn't usable.
            use_bulk_bootscan = 'bootscan' in tmethods and not ref_file
            if use_bulk_bootscan:
                self.print("Starting Bootscan Analysis")
                use_bulk_bootscan = tmethods['bootscan'].execute_all(self.seq_names)
                if use_bulk_bootscan:
                    self.print("Finished Bootscan Analysis")

            bootscan_dists_by_window = None
            if 'bootscan' in self.methods and not use_bulk_bootscan:
                # Single-process fast path: keep bootstrap-replicate distance
                # arrays in memory instead of round-tripping them through
                # per-window HDF5 temp files (that file-based design exists
                # only to support the MPI path below, where results must be
                # serialized between worker processes; see
                # Bootscan.scan_in_memory's docstring).
                bootscan_dists_by_window = [
                    boot.scan_in_memory(i) for i in range(0, self.alignment.shape[1], boot.step_size)
                ]

            # Every per-triplet-loop method (bootscan/siscan/rdp/maxchi/
            # chimaera) now supports a bulk, all-triplets Rust path. When
            # every method actually present is using its bulk path, the
            # per-triplet loop below has nothing left to do -- skip
            # iterating `triplets` entirely, avoiding the cost of
            # constructing a `Triplet` object (itself an FFI call into
            # `triplet_site_indices` plus two site-classification passes)
            # for every one of the O(n^3) triplets, only to immediately
            # discard it.
            bulk_flags = {
                'bootscan': use_bulk_bootscan, 'siscan': use_bulk_siscan,
                'rdp': use_bulk_rdp, 'maxchi': use_bulk_maxchi, 'chimaera': use_bulk_chimaera,
            }
            need_per_triplet_loop = any(
                not bulk_flags.get(alias, False) for alias in tmethods
            )

            temp = [] # just for bootscan
            if need_per_triplet_loop:
                for trp_count, triplet in enumerate(triplets):
                    self.print("Scanning triplet {} / {}".format(trp_count + 1, total_num_trps))
                    for alias, tmethod in tmethods.items():
                        if alias == 'bootscan':
                            if use_bulk_bootscan:
                                continue
                            temp.append(tmethod.execute_in_memory((trp_count, triplet), bootscan_dists_by_window))
                        elif alias == 'siscan':
                            if use_bulk_siscan:
                                continue
                            tmethod.execute(triplet, tree = tree, random_seed=self.seed)
                        elif alias == 'rdp':
                            if use_bulk_rdp:
                                continue
                            tmethod.execute(triplet)
                        elif alias in ('maxchi', 'chimaera'):
                            if (alias == 'maxchi' and use_bulk_maxchi) or (alias == 'chimaera' and use_bulk_chimaera):
                                continue
                            tmethod.execute(triplet, fail=self.fail)
                        else:
                            tmethod.execute(triplet)

            if 'bootscan' in self.methods and not use_bulk_bootscan:
                tmethods['bootscan'].raw_results = [l for j in temp for l in j]

            for alias, tmethod in tmethods.items():
                if not isinstance(tmethod.raw_results, list):
                    tmethod.raw_results = list(tmethod.raw_results)
                if alias == 'bootscan':
                    results.dict[alias] = tmethod.merge_breakpoints()
                else:
                    results.dict[alias] = merge_breakpoints(tmethod.raw_results)
            return results


        elif nprocs > 1:
            # make everyone get the tree so siscan can run
            if not my_rank == 0:
                tree = None

            comm.Barrier()
            tree = comm.bcast(tree, root=0)

            if 'bootscan' in self.methods:
                if bootset:
                    boot = aliases['bootscan']['method'](self.alignment, settings = bootset,
                                                        verbose=self.verbose, ref_align=self.ref_align if ref_file else None)
                else:
                    boot = aliases['bootscan']['method'](self.alignment,
                                                        verbose=self.verbose, ref_align=self.ref_align if ref_file else None)

                # manually iterate what multiprocess would've done to scan
                temp = []
                which_process = 0 # since stepsize isn't always 1, use this for mpi
                for i in range(0, self.alignment.shape[1], boot.step_size):
                    if which_process % nprocs == my_rank: 
                        temp.append(boot.scan(i))
                    which_process += 1

                comm.Barrier()
                total_ranks = comm.gather(temp, root=0)

                # generate the dt_matrix_file by collecting the files and then regiving them out
                if my_rank == 0:
                    boot_scan = []
                    for i in total_ranks:
                        boot_scan += i
                    boot_scan = boot.collate_scanning_phase(boot_scan)
                else:
                    boot_scan = None

                # give dt_matrix to all processes so execute can run
                boot_scan = comm.bcast(boot_scan, root=0)

                boot.dt_matrix_file = boot_scan 
                tmethods.update({'bootscan': boot})

            temp = [] # hold all results from execute
            for trp_count in range(total_num_trps):
                if trp_count % nprocs == my_rank:
                    triplet = next(triplets)
                    if self.verbose:
                        self.print("Scanning triplet {} / {}".format(trp_count + 1, total_num_trps))
                    for alias, tmethod in tmethods.items():
                        if alias == 'bootscan':
                            temp.append(tmethod.execute((trp_count, triplet)))
                        elif alias == 'siscan':
                            tmethod.execute(triplet, tree=tree, random_seed = self.seed)
                        elif alias in ('maxchi', 'chimaera'):
                            tmethod.execute(triplet, fail=self.fail)
                        else:
                            tmethod.execute(triplet)
                else:
                    # Skip past this triplet's indices without building the
                    # (relatively expensive) Triplet object -- see
                    # TripletGenerator.skip's docstring in openrdp/common.py.
                    # Previously every rank built EVERY triplet (via the shared
                    # `for trp_count, triplet in enumerate(triplets):` iteration)
                    # even though it only ever used its own 1/nprocs share,
                    # defeating the point of MPI-parallelizing this phase.
                    triplets.skip()

            if 'bootscan' in self.methods:
                # manual execute_all()
                tmethods['bootscan'].raw_results = [l for j in temp for l in j]

            rank_result = {}
            # Process results by joining breakpoint locations that overlap
            # do this per process, then join them all up into a single results dict
            for alias, tmethod in tmethods.items():
                if not isinstance(tmethod.raw_results, list):
                    tmethod.raw_results = list(tmethod.raw_results)
                if alias == 'bootscan':
                    rank_result[alias] = tmethod.merge_breakpoints()
                else:
                    rank_result[alias] = merge_breakpoints(tmethod.raw_results)
            comm.Barrier()
            total_ranks = comm.gather(rank_result, root=0)


            if my_rank == 0:
                if 'bootscan' in self.methods:
                    if os.path.exists(tmethods['bootscan'].dt_matrix_file): 
                        os.remove(tmethods['bootscan'].dt_matrix_file)
                for process in total_ranks:
                    for alias in process:
                        # it is initally an empty dictionary that we turn into a [] anyways
                        if not results.dict[alias]: 
                            results.dict[alias] = []
                        results.dict[alias] += process[alias]

            # results = comm.bcast(results, root=0) # just for unittesting
            # return results
                return results
