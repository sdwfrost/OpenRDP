# Copilot instructions for OpenRDP

## Build, test, and lint commands

Work from the `OpenRDP/` repository root. Use a local virtual environment; Python 3.12 is suitable for development.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

Run the test suite with `unittest`:

```sh
python -m unittest discover -s tests -p 'test_*.py'
```

Run one test module or one test method:

```sh
python -m unittest tests.test_openrdp
python -m unittest tests.test_openrdp.TestMain.test_convert_fasta
```

`tests/test_mpi.py` imports `mpi4py`; install MPI support before running MPI tests. There is no dedicated lint or formatting configuration in this repository.

## High-level architecture

OpenRDP is a Python package plus CLI that reimplements recombination detection methods from RDP. The console script is `bin/openrdp`; it parses arguments, validates the config path, creates `openrdp.Scanner`, runs scans, prints `ScanResults`, and optionally writes CSV output.

`openrdp/__init__.py` is the orchestration layer. It defines the method alias registry (`geneconv`, `bootscan`, `maxchi`, `siscan`, `chimaera`, `threeseq`, `rdp`), loads `default.ini` or a user config, imports FASTA alignments into NumPy character arrays, removes duplicate sequences while preserving first labels, creates triplets, dispatches each method, and merges raw breakpoints into `ScanResults`.

Internal methods (`Bootscan`, `MaxChi`, `Chimaera`, `Siscan`, `RdpMethod`) operate on `Triplet` objects from `openrdp/common.py`. `Triplet` precomputes polymorphic and informative-site alignments and keeps original alignment indices so method outputs can map back to nucleotide coordinates. `TripletGenerator` yields all query triplets, or one query sequence plus two reference sequences when a reference FASTA is supplied.

`GeneConv` and `ThreeSeq` are wrappers around packaged platform-specific binaries under `openrdp/bin/`. `GeneConv.execute()` writes a temporary `geneconv.cfg`, runs the selected GENECONV executable, parses `.frags` output, and removes the config. `ThreeSeq.execute()` runs the selected 3Seq executable with a temporary output prefix and parses `.3s.rec`/CSV output.

Bootscan has a two-phase workflow: scan windows first into temporary HDF5 distance-matrix files, collate those files, then execute per-triplet analysis using the collated matrix. `Scanner.run_scans()` has separate serial and MPI paths; MPI partitions Bootscan windows and triplets across ranks, gathers per-rank merged results on rank 0, and only rank 0 returns final `ScanResults`.

## Key conventions

Configuration values come from INI files as strings. Method constructors usually accept a `settings` dict, call `set_options_from_config()`, then `validate_options()`, converting types inside the method rather than in `Scanner`.

Method result tuples are intentionally shape-specific. Most internal methods append raw results as `(recombinant, parents, start, end, pvalue)`. `GeneConv` uses `(recombinant, parents, (start, end), pvalue)`. `ScanResults.__str__()`, `ScanResults.write()`, and `ScanResults.__getitem__()` special-case GeneConv, so keep this shape or update all three surfaces together.

Use lowercase alias keys from `openrdp.aliases` for method selection and `ScanResults.dict` keys. Human-readable display names come from each alias entry's `key`.

Coordinates reported to users are alignment coordinates derived from original site indices, not positions in reduced polymorphic/informative arrays. Preserve `Triplet.poly_sites`, `Triplet.info_sites`, and related mappings when changing window or breakpoint logic.

Randomness is controlled per method. `Scanner(seed=...)` is passed to Siscan execution; Bootscan reads `random_seed` from its config and seeds both `random` and `numpy.random`. Keep tests deterministic by setting seeds explicitly in configs or constructor settings.

The default CLI and `Scanner` run all seven methods unless a method list is supplied. Internal-method-only tests can instantiate classes directly with small `settings` dicts and `read_fasta()` fixtures from `tests/`.
