# OpenRDP

OpenRDP is an open-source project to re-implement functionality from the [RDP](http://web.cbio.uct.ac.za/~darren/rdp.html) recombination detection program.
RDP is a widely popular program for detecting recombination using a suite of methods to compare each sequence to other sequences in a multiple alignment.
However, it has only been available as Windows binaries, with limited support for the most recent versions of that OS.
We are grateful to the developers of RDP, specifically [Darren Martin](http://www.idm.uct.ac.za/Darren_Martin), for providing source code for ([RDP](https://academic.oup.com/ve/article/7/1/veaa087/6020281)).

We have re-implemented methods from RDP in the [Python](https://python.org) programming language, including the statistical approaches underlying the standalone third-party programs [3Seq](https://mol.ax/software/3seq/) and [GENECONV](https://www.math.wustl.edu/~sawyer/geneconv/index.html). These are independent, from-scratch implementations based on the methods' public documentation and papers (Boni, Posada & Feldman 2007 for 3Seq; Sawyer's GENECONV documentation), not derived from either program's source code, so OpenRDP has no runtime dependency on either tool or its restrictive licenses.

Most performance-sensitive computations also have an optional Rust backend that is used automatically when available and falls back to pure Python/NumPy otherwise; see the "Rust backend" section below.


### **CAVEATS** 

__OpenRDP is still under development and testing__.
Although it is a public repository, it is probably not yet ready for practical use.
Please verify any results if you wish to use OpenRDP for research.
We have done some testing with sequences with and without recombination and have obtained reasonable results, but this testing was far from exhaustive.
OpenRDP is **not** a replacement for [RDP](http://web.cbio.uct.ac.za/~darren/rdp.html). 
We hope to build a reasonable approximation as a community resource, but it has not been feasible to reproduce the original program exactly and completely.

#### General Notes
* We do not filter out false positives, however, we do use Bonferroni correction to adjust for multiple testing.
* RDP4 uses a hidden Markov model (HMM), BURT, to assist in finding/refining breakpoint positions; we do not use an HMM.  We currently only report breakpoint predictions from the different methods in RDP.
* Our methods are adapted from the documentation and source files of RDP4, but are not a 1-1 replica. Some values, detailed below, are different.
* We currently do not have implementations for the LARD, PhylPro, or VISRD methods.
* Changing the default window sizes/step sizes for any method can dramatically change results. We highly recommend users to adjust the values based on their input. Current values are based on the default RDP4 settings.
* Most of these methods are computationally intensive. An optional Rust backend (see "Rust backend" below) accelerates the hottest kernels substantially -- we still recommend MPI for very large alignments or alignments with many sequences, since the number of triplets scanned grows combinatorially with sequence count.

#### Method Specific Notes
* MaxChi
  * Within each triplet of sequences, there are 3 pairwise comparisons made. Currently, we only take the strongest single between each comparison which may cause it to miss some signals.
  * The method we use to determine which sequence (in a given triplet) is a recombinant is currently not reliable, *i.e.*, if the program output says sequence A/B are the parents to sequence C, there is chance that either A or B could be the real recombinant.
  * After running the main method described in the original MaxChi paper (Maynard Smith, 1992), we follow RDP4/5 in running a window optimization method that tries to maximize the value of the test statistic over a given window. This method continues to change nucleotide positions one by one until it fails to increase the optimized value of the window 100 times. This value can be changed, and like window size, may change the final breakpoint indexes.
* Chimaera:
  * Same as MaxChi for the window finding function.
* SiScan:
  *   We use an UPGMA tree to determine which sequences are most closely related to each other in the triplet for downstream tests. We do not offer alternatives. This method also generates a null distribution of its test statistic and this step is seeded in numpy for reproducibility.
  *   RDP4/5 use an additional sequence found in the alignment as an outgroup; we use a random permuation of one of the sequences as the outgroup, which Gibbs et al., 2000 provided as an option as well.


## Dependencies 
* Python 3.8-3.12
* `numpy` 1.17.4 or later in the 1.x series
* `scipy` version [1.5.0](https://docs.scipy.org/doc/scipy/reference/release.1.5.0.html) or later
* `h5py` 3.8-3.12
* `mpi4py` version 3.0 or later, optional, for parallel processing under `mpirun`/`mpiexec` (also requires a system MPI implementation such as OpenMPI or MPICH); install with `pip install .[mpi]`
* A Rust toolchain is optional. When available, installation builds the PyO3 backend with `setuptools-rust`; otherwise installation succeeds with the Python implementations.

## Rust backend

`pip install .`/`pip install -e .` attempts to build `openrdp._rust` with [`setuptools-rust`](https://setuptools-rust.readthedocs.io/). The extension is optional: if no Rust toolchain is available or compilation fails, installation still produces a working Python-only package. When present, the extension automatically accelerates hot kernels; otherwise OpenRDP uses the equivalent Python/NumPy implementations. You can check which path is active with:
```python
>>> from openrdp import backend
>>> backend.HAS_RUST
True
```
Measured speedups over the pure-Python fallback on representative fixtures: RDP ~3.7x, MaxChi ~27.7x, Chimaera ~17.4x, Siscan ~6.2x, and Bootscan window scan ~2.9x. GeneConv and 3Seq additionally use bulk Rust implementations for their full scans. Both 3Seq backends use the exact hypergeometric-walk dynamic program through 3,000 informative sites before switching to the calibrated large-N approximation.

## Installation

1. Clone the OpenRDP repository:
```console
git clone https://github.com/PoonLab/OpenRDP
```
If you do not have `git` installed, you can [download a release](https://github.com/PoonLab/OpenRDP/releases).

2. Switch into the package directory (`cd OpenRDP`) and run the installation script using either:
```
python3 -m pip install --user . 
```
or if you want to make `openrdp` available system-wide and you have super-user privileges on the computer:
```
sudo python3 -m pip install .
```
to do a local (single user) install.

## Usage

### Command-line interface (CLI)

```console
art@Wernstrom OpenRDP % openrdp -h
usage: openrdp [-h] [-r REF] [-o OUTFILE] [-c CFG] [-m  [...]] [-v] [-s SEED]
               [-f FAIL]
               infile

An open source implementation of RDP5.

positional arguments:
  infile                File containing sequence alignment (FASTA or CLUSTAL)
                        format

options:
  -h, --help            show this help message and exit
  -r REF, --ref REF     File containing parental reference sequence.
  -o OUTFILE, --outfile OUTFILE
                        Path to write CSV output
  -c CFG, --cfg CFG     Path to file that contains parameters. Defaults to
                        default.ini.
  -m  [ ...], --methods  [ ...]
                        Space-delimited list of recombination methods to run.
                        Permitted values are: {geneconv bootscan maxchi siscan
                        chimaera threeseq rdp}. All methods are run if not
                        specified.
  -v, --verbose         Show progress messages
  -s SEED, --seed SEED  set seed integer for siscan permutation. Defaults to 3
  -f FAIL, --fail FAIL  set the number of times to run MaxChi/Siscan to try
                        and maximize the Chi2 value with a given window.
                        Defaults to 100
```


The simplest command will run all seven recombination detection methods under the default settings, and prints the results to the console:
```
openrdp <input FASTA>
```

You can specify a different [configuration file](https://docs.python.org/3/library/configparser.html#supported-ini-file-structure) using the `-c` flag.  For example:
```console
art@Wernstrom OpenRDP % openrdp -c tests/test_cfg.ini tests/test_neisseria.fasta

Method          Start   End     Recombinant     Parent1 Parent2 Pvalue
--------------------------------------------------------------------------
Geneconv        205     505     X64860          X64866  -       1.28E-02
Geneconv        7       181     X64866          X64869  -       2.00E-05
Geneconv        171     194     X64860          X64869  -       1.58E-03
Geneconv        100     150     X64860          -       -       2.85E-02
Geneconv        171     181     X64873          -       -       2.71E-02
Bootscan        550     750     X64860          X64866  X64873  5.48E-04
Bootscan        160     190     X64860          X64869  X64873  2.85E-02
Bootscan        550     750     X64866          X64860  X64873  7.54E-03
Bootscan        145     185     X64866          X64869  X64873  2.69E-02
MaxChi          204     369     X64866          X64860  X64869  2.68E-08
MaxChi          177     351     X64866          X64860  X64873  1.36E-05
Siscan          24      783     X64860          X64869  X64873  3.40E-39
Siscan          48      783     X64866          X64869  X64873  2.64E-43
Siscan          36      433     X64869          X64860  X64866  4.25E-03
Siscan          478     783     X64869          X64860  X64866  1.02E-30
Siscan          45      783     X64873          X64860  X64866  5.99E-20
Chimaera        210     410     X64866          X64860  X64869  1.57E-10
Chimaera        204     410     X64866          X64860  X64873  1.53E-06
Chimaera        179     351     X64869          X64866  X64873  1.07E-06
3Seq            512     513     X64860          X64866  X64869  1.00E+00
3Seq            46      784     X64860          X64866  X64873  3.20E-01
3Seq            95      181     X64860          X64869  X64873  8.94E-01
3Seq            205     742     X64866          X64860  X64869  5.98E-10
3Seq            60      150     X64866          X64860  X64873  1.04E-04
3Seq            217     709     X64866          X64869  X64873  9.94E-02
3Seq            512     513     X64869          X64860  X64866  1.00E+00
3Seq            171     181     X64869          X64860  X64873  6.86E-02
3Seq            194     742     X64869          X64866  X64873  5.29E-06
3Seq            300     517     X64873          X64860  X64866  9.94E-01
3Seq            638     709     X64873          X64860  X64869  9.33E-01
3Seq            638     709     X64873          X64866  X64869  8.96E-01
```

You can also provide a parental reference sequence using the `-r` flag. For example:
```console
(venv) sandeep@Jesry:~/OpenRDP$ openrdp -c tests/test_cfg.ini tests/short.fasta -r tests/short_ref.fasta

Method          Start   End     Recombinant     Parent1 Parent2 Pvalue
--------------------------------------------------------------------------
Siscan          13      19      A               J       K       1.09E-01
Siscan          12      13      C               K       R       7.86E-02
Siscan          12      20      D               K       R       1.59E-01
3Seq            5       14      A               B       D       1.00E+00
3Seq            4       14      A               B       E       1.00E+00
3Seq            9       13      A               C       E       1.00E+00
3Seq            2       17      A               D       E       1.00E+00
3Seq            4       14      B               A       C       9.12E-01
3Seq            4       14      B               A       E       1.00E+00
3Seq            9       13      C               A       D       1.00E+00
3Seq            9       13      C               A       E       1.00E+00
3Seq            5       14      C               B       D       1.00E+00
3Seq            7       18      C               B       E       1.00E+00
3Seq            5       6       C               D       E       1.00E+00
3Seq            7       21      D               A       E       1.00E+00
3Seq            9       21      D               C       E       1.00E+00
3Seq            3       19      E               A       C       1.00E+00
3Seq            7       19      E               A       D       1.00E+00
```
Note that `threeseq` and `geneconv` do not support reference-alignment mode and will scan the full input alignment instead of using `-r`, emitting a warning to that effect.
To change the seed and the number of times you let MaxChi/Chimaera fail while trying to maximize the window size, you can use the flags, `-s` and `-f` respectively. The following example sets the seed to 100 and the number fails to 100 as well.
```
(test) will@Mac OpenRDP % openrdp tests/CRF_07_test.fasta -s 100 -f 100

Method          Start   End     Recombinant     Parent1 Parent2 Pvalue
--------------------------------------------------------------------------
Geneconv        1       460     07_BC           -       -       0.00E+00
Geneconv        1       460     B               C       -       0.00E+00
Geneconv        461     629     C               -       -       0.00E+00
Geneconv        461     624     B               07_BC   -       0.00E+00
Geneconv        3671    5687    B               -       -       0.00E+00
Geneconv        9168    9805    B               -       -       0.00E+00
Geneconv        6711    8781    B               -       -       0.00E+00
Geneconv        3671    5115    C               07_BC   -       0.00E+00
Geneconv        8049    8781    C               07_BC   -       0.00E+00
Geneconv        661     1215    B               -       -       0.00E+00
Geneconv        9755    9805    C               07_BC   -       0.00E+00
Geneconv        661     1215    C               07_BC   -       0.00E+00
Geneconv        6650    6679    07_BC           -       -       0.00E+00
Geneconv        8988    9115    C               -       -       0.00E+00
Geneconv        8988    9108    B               07_BC   -       0.00E+00
Geneconv        7178    7360    C               07_BC   -       6.00E-05
Geneconv        2193    2336    C               -       -       0.00E+00
Geneconv        1875    1962    C               07_BC   -       2.60E-04
Geneconv        6849    6918    C               07_BC   -       4.85E-03
Geneconv        7529    7543    C               07_BC   -       4.36E-02
Geneconv        2200    2336    B               07_BC   -       1.50E-04
Geneconv        7482    7493    B               07_BC   -       1.50E-04
Geneconv        7482    7493    C               -       -       2.37E-03
Geneconv        5703    5771    C               -       -       2.58E-02
Geneconv        5932    5957    B               07_BC   -       1.05E-02
Bootscan        580     1260    07_BC           B       C       6.34E-09
Bootscan        1280    1340    07_BC           B       C       3.10E-02
Bootscan        2060    2560    07_BC           B       C       8.23E-06
Bootscan        2620    2900    07_BC           B       C       3.03E-07
Bootscan        3000    3160    07_BC           B       C       5.25E-03
Bootscan        3260    5680    07_BC           B       C       2.02E-38
Bootscan        8960    9140    07_BC           B       C       1.52E-03
Bootscan        100     560     B               07_BC   C       5.67E-19
Bootscan        1280    1340    B               07_BC   C       2.80E-02
Bootscan        2060    2560    B               07_BC   C       1.23E-10
Bootscan        3000    3160    B               07_BC   C       9.89E-08
Bootscan        8960    9140    B               07_BC   C       2.66E-05
Bootscan        2620    2900    C               07_BC   B       3.34E-04
Bootscan        3260    5680    C               07_BC   B       1.66E-32
MaxChi          462     538     B               07_BC   C       0.00E+00
Siscan          613     9779    B               07_BC   C       0.00E+00
Chimaera        628     1229    07_BC           B       C       0.00E+00
Chimaera        507     2959    B               07_BC   C       0.00E+00
Chimaera        538     1323    C               07_BC   B       0.00E+00
3Seq            2031    2617    07_BC           B       C       1.64E-12
3Seq            3294    5374    B               07_BC   C       6.99E-02
3Seq            2897    3183    C               07_BC   B       2.37E-02
RDP             6655    9748    07_BC           B       C       1.97E-08
RDP             431     6337    B               07_BC   C       2.85E-56
```
If you wish to run openrdp with `mpi4py`, you can do so with the following commands, where `-n` is the number of cores. Given the excessive text output, messages are mute. If you wish to display them anyways, use `-v`
```console
(myenv) [will@Paphlagon OpenRDP]$ mpirun -n 4 openrdp tests/long.fasta

Method          Start   End     Recombinant     Parent1 Parent2 Pvalue
--------------------------------------------------------------------------
Geneconv        205     505     Test1           Test2   -       1.28E-02
Geneconv        7       181     Test2           Test3   -       2.00E-05
Geneconv        171     194     Test1           Test3   -       1.58E-03
Geneconv        100     150     Test1           -       -       2.85E-02
Geneconv        171     181     Test4           -       -       2.71E-02
Bootscan        100     160     Test2           Test3   Test4   2.95E-02
Siscan          36      783     Test3           Test1   Test2   3.74E-04
Siscan          45      783     Test4           Test1   Test2   5.81E-23
Siscan          24      783     Test1           Test3   Test4   3.09E-74
Siscan          48      783     Test2           Test3   Test4   1.60E-29
Chimaera        216     410     Test2           Test1   Test3   1.57E-10
Chimaera        243     440     Test2           Test1   Test4   2.59E-06
Chimaera        453     708     Test2           Test3   Test4   6.42E-07
Chimaera        180     351     Test3           Test2   Test4   8.03E-08
3Seq            512     513     Test1           Test2   Test3   1.00E+00
3Seq            46      784     Test1           Test2   Test4   3.20E-01
3Seq            95      181     Test1           Test3   Test4   8.94E-01
3Seq            205     742     Test2           Test1   Test3   5.98E-10
3Seq            60      150     Test2           Test1   Test4   1.04E-04
3Seq            217     709     Test2           Test3   Test4   9.94E-02
3Seq            512     513     Test3           Test1   Test2   1.00E+00
3Seq            171     181     Test3           Test1   Test4   6.86E-02
3Seq            194     742     Test3           Test2   Test4   5.29E-06
3Seq            300     517     Test4           Test1   Test2   9.94E-01
3Seq            638     709     Test4           Test1   Test3   9.33E-01
3Seq            638     709     Test4           Test2   Test3   8.96E-01
```
### Using OpenRDP as a Python module 

OpenRDP can be used as a Python module.  In a typical workflow, we would start by creating an instance of the object class `Scanner`:
```python
>>> from openrdp import Scanner
>>> scanner = Scanner(cfg="tests/test_cfg.ini")
```
Calling an instance of Scanner with no arguments, *i.e.*, `Scanner()` loads the default package configuration file, `default.ini`.
We can also extract the configuration and modify specific settings:
```python
>>> cfg = scanner.get_config()
>>> cfg
{'Geneconv': {'indels_as_polymorphisms': False, 'mismatch_penalty': 1, 'min_len': 1, 'min_poly': 2, 'min_score': 2, 'max_num': 1}, 'MaxChi': {'max_pvalue': '0.05', 'win_size': 40, 'strip_gaps': False, 'fixed_win_size': True, 'num_var_sites': 70, 'frac_var_sites': '0.1'}, 'Chimaera': {'max_pvalue': '0.05', 'win_size': 40, 'strip_gaps': False, 'fixed_win_size': True, 'num_var_sites': 70, 'frac_var_sites': '0.1'}, 'RDP': {'max_pvalue': '0.05', 'reference_sequence': 'None', 'window_size': 40, 'min_identity': 0, 'max_identity': 100}, 'Bootscan': {'max_pvalue': '0.1', 'win_size': 20, 'step_size': 5, 'num_replicates': 100, 'random_seed': 3, 'cutoff_percentage': '0.7', 'scan': 'distances', 'np': 2}, 'Siscan': {'max_pvalue': '0.8', 'win_size': 40, 'step_size': 5, 'strip_gaps': True, 'pvalue_perm_num': 1000, 'scan_perm_num': 100}}
>>> cfg["Siscan"]["win_size"] = 50
>>> scanner.set_config(cfg)
```

The Scanner object has a `run_scans` method that takes the input file path as its only argument:
```python
>>> results = scanner.run_scans("tests/test_neisseria.fasta")
```

Scanner returns an instance of the object class ScanResults, which has a custom `__str__` attribute:
```python
>>> print(results)
Method  	Start	End	Recombinant	Parent1	Parent2	Pvalue
------------------------------------------------------------------------
Geneconv	205	505	X64860     	X64866 	-      	1.28E-02
Geneconv	7	181	X64866     	X64869 	-      	2.00E-05
Geneconv	171	194	X64860     	X64869 	-      	1.58E-03
Geneconv	100	150	X64860     	-      	-      	2.85E-02
Geneconv	171	181	X64873     	-      	-      	2.71E-02
Bootscan	550	750	X64860     	X64866 	X64873 	5.48E-04
Bootscan	160	190	X64860     	X64869 	X64873 	2.85E-02
Bootscan	550	750	X64866     	X64860 	X64873 	7.54E-03
Bootscan	145	185	X64866     	X64869 	X64873 	2.69E-02
MaxChi  	204	369	X64866     	X64860 	X64869 	2.68E-08
MaxChi  	177	351	X64866     	X64860 	X64873 	1.36E-05
Siscan  	24	783	X64860     	X64869 	X64873 	3.40E-39
Siscan  	48	783	X64866     	X64869 	X64873 	2.64E-43
Siscan  	36	433	X64869     	X64860 	X64866 	4.25E-03
Siscan  	478	783	X64869     	X64860 	X64866 	1.02E-30
Siscan  	45	783	X64873     	X64860 	X64866 	5.99E-20
Chimaera	210	410	X64866     	X64860 	X64869 	1.57E-10
Chimaera	204	410	X64866     	X64860 	X64873 	1.53E-06
Chimaera	179	351	X64869     	X64866 	X64873 	1.07E-06
3Seq    	512	513	X64860     	X64866 	X64869 	1.00E+00
3Seq    	46	784	X64860     	X64866 	X64873 	3.20E-01
3Seq    	95	181	X64860     	X64869 	X64873 	8.94E-01
3Seq    	205	742	X64866     	X64860 	X64869 	5.98E-10
3Seq    	60	150	X64866     	X64860 	X64873 	1.04E-04
3Seq    	217	709	X64866     	X64869 	X64873 	9.94E-02
3Seq    	512	513	X64869     	X64860 	X64866 	1.00E+00
3Seq    	171	181	X64869     	X64860 	X64873 	6.86E-02
3Seq    	194	742	X64869     	X64866 	X64873 	5.29E-06
3Seq    	300	517	X64873     	X64860 	X64866 	9.94E-01
3Seq    	638	709	X64873     	X64860 	X64869 	9.33E-01
3Seq    	638	709	X64873     	X64866 	X64869 	8.96E-01
```

This object also has a method to write CSV-formatted results to a file:
```python
>>> with open("results.csv", 'w') as outfile:
...     results.write(outfile)
...
```

A `ScanResults` object also behaves like a dictionary for accessing specific results, which are stored as a list of `dict` objects for each detection method:
```python
>>> list(results.keys())
['geneconv', 'bootscan', 'maxchi', 'siscan', 'chimaera', 'threeseq', 'rdp']
>>> results["geneconv"]
[{'start': 205, 'end': 505, 'recombinant': 'X64860', 'parent1': 'X64866', 'parent2': '-', 'pvalue': 0.01279}, {'start': 7, 'end': 181, 'recombinant': 'X64866', 'parent1': 'X64869', 'parent2': '-', 'pvalue': 2e-05}, {'start': 171, 'end': 194, 'recombinant': 'X64860', 'parent1': 'X64869', 'parent2': '-', 'pvalue': 0.00158}, {'start': 100, 'end': 150, 'recombinant': 'X64860', 'parent1': '-', 'parent2': '-', 'pvalue': 0.02852}, {'start': 171, 'end': 181, 'recombinant': 'X64873', 'parent1': '-', 'parent2': '-', 'pvalue': 0.02705}]
```
The actual dictionary can be accessed from `ScanResults.dict`.

### Docker

If you prefer to use Docker to run OpenRDP, a Dockerfile has been included in this repository.

To build the Docker image, navigate to the location of the Dockerfile and run the following command:

`docker build . -t openrdp`

The following command can then be used to run all seven recombination detection methods under the default settings:

`cat <input FASTA> | docker run -i --rm openrdp > <output CSV file>`

The image builds the Rust backend as part of the Docker build, so containerized runs get the same speedups described in the "Rust backend" section above.
