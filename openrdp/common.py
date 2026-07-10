from itertools import combinations, product
import numpy as np
from scipy.stats import chi2_contingency
from scipy.stats import pearsonr
import copy
import sys
from . import backend

class node:
    """
    node class for UPGMA tree
    """
    def __init__(self, name=None, left=None, right=None, dist=0, p_dist=0, terminal=True, size=1):
        self.left = left
        self.right = right
        self.name = name
        self.dist = dist
        self.p_dist = p_dist # distance from parent node to this node
        self.terminal = terminal # is terminal branch 
        self.size = size # number of leaf sequences in this cluster, used for UPGMA's
                          # size-weighted distance averaging (see `recalculate_dist`)

        
def merge_breakpoints(raw_results):
    """
    took from siscan
    added max_pvalue clause
    """
    rust_results = backend.merge_breakpoints(raw_results)
    if rust_results is not None:
        return rust_results

    results_dict = {}
    results = []

    raw_results = sorted(raw_results)

    # Gather all regions with the same recombinant
    for i, bp in enumerate(raw_results):
        rec_name = raw_results[i][0]
        parents = tuple(sorted(raw_results[i][1]))
        key = (rec_name, parents)
        if key not in results_dict:
            results_dict[key] = []
        results_dict[key].append(raw_results[i][2:])

    # Merge any locations that overlap - eg [1, 5] and [3, 7] would become [1, 7]
    # Sort each recombinant's regions by start (then end) and do a single linear scan,
    # extending the last merged region whenever the next one overlaps it. This is the
    # standard "merge overlapping intervals" algorithm (mirroring the Rust
    # `merge_breakpoints_numeric` this falls back from) and is immune to the previous
    # implementation's bug: it mutated `results_dict[key]` while iterating over the same
    # list (via `.remove()` inside a `for region in results_dict[key]:` loop), which could
    # both skip elements and, depending on processing order, fail to transitively merge a
    # chain like [1, 3], [3, 5], [5, 7] into a single [1, 7] region.
    for key, regions in results_dict.items():
        sorted_regions = sorted(regions, key=lambda region: (region[0], region[1]))
        merged_regions = []
        for region in sorted_regions:
            region = list(region)
            # Regions are sorted by start, so an overlapping region can only extend the
            # last merged region's end (its start and p-value -- taken from whichever
            # region started the merged group -- never need to change). This matches the
            # Rust `merge_breakpoints_numeric` this falls back from exactly.
            if merged_regions and region[0] <= merged_regions[-1][1]:
                merged_regions[-1][1] = max(merged_regions[-1][1], region[1])
            else:
                merged_regions.append(region)

        # Output the results
        for region in merged_regions:
            rec_name = key[0]
            parents = key[1]
            start = region[0]
            end = region[1]
            p_value = region[2]
            results.append((rec_name, parents, start, end, p_value))

    return results



def read_fasta(handle):
    """
    Converts a FASTA formatted file to a tuple containing a list of headers and sequences
    :param handle: file stream for the FASTA file
    :return: tuple of headers (list) and sequences (list)
    """
    # Verifies file have the correct formatting
    if hasattr(handle, "seek"):
        found = False
        for line in handle:
            if line.startswith('>'):
                found = True
                break
        if not found:
            print(f"Error: Input {handle.name} does not appear to be in a FASTA format.")
            sys.exit(1)
        handle.seek(0)  # Reset pointer to beginning of file

    headers, seqs = [], []
    sequence, h = '', ''
    for line in handle:
        if line.startswith('>'):
            if len(sequence) > 0:
                headers.append(h)
                seqs.append(sequence)
                sequence = ''
            h = line.strip('>\t\n\r')
        else:
            sequence += line.strip('\n\r').upper()

    # Handle the last entry
    seqs.append(sequence)
    headers.append(h)
    return headers, seqs


def calculate_chi2(c_table):
    """
    Computes the chi-squared value and returns the chi-squared and p-value if the difference is significant
    :param c_table: a 2x2 (or Chimaera/MaxChi's 3x3-with-marginals) contingency table
    :return: a tuple containing the chi-squared value and p-value, or (None, None) if the
        table is degenerate (any expected frequency would be zero, making the test undefined)

    A chi-squared test is only defined when every expected frequency (row_sum * col_sum /
    total) is non-zero, i.e. when neither region is empty and neither outcome (e.g.
    match/mismatch) is completely absent overall. The previous guard,
    ``(c_table[0][0] > 0 and c_table[0][1] > 0) or (c_table[1][0] > 0 and c_table[1][1] > 0)``,
    checked raw cell counts instead of margins: it let genuinely degenerate tables (e.g. an
    empty row, ``[[5, 5], [0, 0]]``) through to scipy, which then raises an uncaught
    ``ValueError`` ("zero element" in the expected frequencies); and it wrongly rejected
    valid, highly significant tables such as ``[[0, 5], [5, 0]]`` (perfect discordance
    between the two rows), silently discarding real signal.
    """
    row0_sum = c_table[0][0] + c_table[0][1]
    row1_sum = c_table[1][0] + c_table[1][1]
    col0_sum = c_table[0][0] + c_table[1][0]
    col1_sum = c_table[0][1] + c_table[1][1]
    if row0_sum == 0 or row1_sum == 0 or col0_sum == 0 or col1_sum == 0:
        return None, None

    # `c_table` may carry a 3rd row/column of precomputed marginal totals (as produced by
    # Chimaera/MaxChi's own `compute_contingency_table`); feeding that padded shape
    # directly to scipy makes it treat the marginals as independent categories and report 4
    # degrees of freedom instead of the correct 1 for what is really a 2x2 table. Passing
    # only the real 2x2 sub-table fixes the p-value's degrees of freedom, but scipy also
    # silently applies Yates' continuity correction by default for a literal 2x2 shape
    # (unlike the padded 3x3 shape, which bypasses it) -- `correction=False` keeps the
    # chi-squared statistic itself numerically identical to the previous behavior (which
    # callers such as Chimaera/MaxChi's window scans actually consume), while only the
    # (previously unused) degrees of freedom used to derive `p_value` is corrected.
    table_2x2 = [[c_table[0][0], c_table[0][1]], [c_table[1][0], c_table[1][1]]]
    chi2, p_value, _, _ = chi2_contingency(table_2x2, correction=False)
    return chi2, p_value


def reduce_to_unique_seqs(aln):
    """
    Remove identical sequences
    :param aln: list of aligned sequences
    :return: a list of unique sequences
    """
    return list(set(aln))


def percent_diff(s1, s2):
    return backend.percent_diff(s1, s2)


def jc_distance(s1, s2):
    """
    Calculate the pairwise Jukes-Cantor distance between 2 sequences
    :param s1: the first sequence
    :param s2: the second sequence
    :return: the pairwise JC69 distance between 2 sequences
    """
    return backend.jc_distance(s1, s2)


def find_parent(id1, id2, id3, root):
    """
    determine which of the two are the closest related

    id1, id2, id3: names of the sequences in the triplet
    root: root node of dendrogram

    return: two seq ids
    """
    d1 = find_dist(root, id1, id2)
    d2 = find_dist(root, id1, id3)
    d3 = find_dist(root, id2, id3)

    res = [(d1, id1, id2), (d2, id1, id3), (d3, id2, id3)]

    # return the two ids that are the smallest, these are the major parents
    # should probably clean this up
    return res[list(map(lambda x:x[0], res)).index(min(map(lambda x:x[0], res)))][1:]


def setup_upgma(seqs, names):
    """
    calculate the pairwise distance matrix for upgma and get list of tree nodes
    
    :param seqs: list of nucleotide sequence from import_data
    :param names: list of sequence names from import_data

    :return tree: list, nodes
    :return matrix: pairwise distance matrix where [y][x] is the two sequences indexed by tree
    """

    # get list of of ndoes, all are terminal with names of seuqences
    tree = [node(name=name) for name in names]

    # Bulk Rust path: the same all-pairs raw mismatch-count matrix as the
    # pure-Python loop below, computed in one parallelized call instead of
    # a Python-level O(n^2) nested loop (each iteration re-converting a row
    # to a fresh np.array). This runs once per Scanner.run_scans call, not
    # per-triplet, but was still measured at ~4s on a 232-sequence
    # alignment -- a real, if smaller, target for the same Rust/Rayon
    # treatment applied to the per-triplet methods.
    flat = backend.upgma_hamming_matrix(seqs)
    if flat is not None:
        n = len(names)
        matrix = np.array(flat, dtype=float).reshape(n, n)
        return tree, matrix

    matrix = [[0.000 for j in names] for i in names] # emtpy distance matrix with size of len(seq)

    for y, seq in enumerate(seqs):
        seq = np.array(seq)
        for x, seq2 in enumerate(seqs[y:]):
            x += y
            seq2 = np.array(seq2)

            matrix[y][x] = sum(seq!=seq2)


    matrix = np.array([np.array(row) for row in matrix])
    matrix += matrix.T
    return tree, matrix

def print_tree(n, indent=0):
    print('  ' * indent + f"{n.name} (dist={n.dist:.2f}, p_dist={n.p_dist:.2f})")
    if n.left: print_tree(n.left, indent + 1)
    if n.right: print_tree(n.right, indent + 1)

def recalculate_dist(matrix, pos1, pos2, sizes=None):
    """
    Recalculate the distance matrix after merging two clusters.

    Parameters:
    matrix (np.ndarray): Pairwise distance matrix.
    pos1 (int): Index of the first cluster
    pos2 (int): Index of the second cluster
    sizes (list, optional): Leaf counts parallel to matrix's rows/columns. When
        provided, the distance from the merged cluster to every other cluster is the
        UPGMA size-weighted average (weighted by each merged cluster's leaf count)
        rather than a plain, unweighted average of the two old distances -- the latter
        is WPGMA, a different (and here unintended) clustering method that silently
        biases the tree once any cluster becomes compound. Defaults to treating every
        cluster as size 1, which reduces to the original unweighted average.

    Returns:
    np.ndarray: Updated distance matrix.
    """
    if sizes is None:
        sizes = [1] * len(matrix)
    if pos1 > pos2:
        pos1, pos2 = pos2, pos1
    # Create a copy of the distance matrix
    new_dist_mat = matrix.copy()
    size1, size2 = sizes[pos1], sizes[pos2]

    # Update distances for the merged cluster
    for i in range(len(matrix)):
        if i != pos1 and i != pos2:
            dist1 = matrix[pos1, i]
            dist2 = matrix[pos2, i]
            avg = (size1 * dist1 + size2 * dist2) / (size1 + size2)
            new_dist_mat[pos1, i] = avg
            new_dist_mat[i, pos1] = avg
    # Remove the row and column corresponding to pos2
    new_dist_mat = np.delete(new_dist_mat, pos2, axis=0)
    new_dist_mat = np.delete(new_dist_mat, pos2, axis=1)
    return new_dist_mat

def upgma(headers, matrix, sizes=None):
    """
    headers: list of node objects
    matrix: numpy 2D array of distances
    sizes: parallel list of cluster leaf counts, threaded through the recursion so each
        merge's distance to the remaining clusters is properly size-weighted (true
        UPGMA). Defaults to each header's own `.size` (all 1 for a fresh leaf-only tree).
    Returns: root node of the tree
    """
    if sizes is None:
        sizes = [h.size for h in headers]

    if len(headers) == 1:
        return headers[0], matrix

    # Get closest pair
    (x, y), smallest = find_min(matrix)
    x, y = min(x, y), max(x, y)
    b_len = smallest / 2

    id1, id2 = headers[x], headers[y]
    new_size = sizes[x] + sizes[y]

    # Create new node
    new = node(name=f"{id1.name};{id2.name}", left=id1, right=id2, dist=b_len, terminal=False,
               size=new_size)
    id1.p_dist = b_len - id1.dist
    id2.p_dist = b_len - id2.dist

    # Update headers
    headers[x] = new
    headers.pop(y)

    # Update distance matrix (uses the pre-merge sizes) then update the size bookkeeping
    # to match, mirroring how `headers`/`matrix` are updated above.
    new_matrix = recalculate_dist(matrix, x, y, sizes)
    sizes[x] = new_size
    sizes.pop(y)

    return upgma(headers, new_matrix, sizes)        
    
def find_min(matrix):
    smallest = np.inf
    ind = None
    for i in range(len(matrix)):
        for j in range(i + 1, len(matrix)):
            value = matrix[i][j]
            if value < smallest:
                smallest = value
                ind = (i, j)
    return ind, smallest


def find_dist(curr, n1, n2):
    
    if curr.terminal: # this is the last node
        if curr.name in (n1, n2):
            return curr.p_dist, True
        
        return 0, False
    
    # recursively traverse the tree
    l1, f1 = find_dist(curr.left, n1, n2)
    l2, f2 = find_dist(curr.right, n1, n2)

    # both terminal nodes are found, don't add distance upwards now
    if f1 and f2:
        return l1 + l2, True
    
    # if found only one, don't add otherside
    if f1:
        return l1 + curr.p_dist, True
    
    # other case
    if f2:
        return l2 + curr.p_dist, True

    # if this node contains no children/itself isn't the node we care about
    return 0, False

    

def all_items_equal(x):
    """
    Check if all items in a list are identical
    :param x: the list
    :return: True if all the items are identical, false otherwise
    """
    return x.count(x[0]) == len(x)


def identify_recombinant(trp, aln_pos):
    """
    Find the most likely recombinant sequence using the PhPr method described in the RDP5 documentation
    and Weiler GF (1998) Phylogenetic profiles: A graphical method for detecting genetic recombinations
    in homologous sequences. Mol Biol Evol 15: 326-335
    
    :param trp:  object of class Triplet
    :param aln_pos:  tuple, 
    :return: name of the recombinant sequence and the names of the parental sequences
    """
    upstream_dists = []
    downstream_dists = []

    # Get possible breakpoint locations
    for i in range(len(trp.names)):
        upstream_dists.append([])
        downstream_dists.append([])
        for j in range(len(trp.names)):
            if i != j:
                # Calculate pairwise Jukes-Cantor distances for regions upstream and downstream of breakpoint
                upstream_dists[i].append(jc_distance(trp.sequences[i][0: aln_pos[0]],
                                                     trp.sequences[j][0: aln_pos[0]]))
                downstream_dists[i].append(jc_distance(trp.sequences[i][aln_pos[1]: trp.sequences.shape[1]],
                                                       trp.sequences[j][aln_pos[1]: trp.sequences.shape[1]]))

    # Calculate Pearson's correlation coefficient for each candidate "recombinant" index
    # independently. The previous elif-chain only ever evaluated ONE index (whichever
    # first failed the all-equal check) and then skipped the `else` branch entirely,
    # leaving the other two indices at the literal default `0` instead of their own real
    # correlation -- silently discarding valid signal whenever more than one index was
    # degenerate, or even when only the first-checked index was.
    r_coeff = [float('nan'), float('nan'), float('nan')]
    for i in range(3):
        if all_items_equal(upstream_dists[i]) or all_items_equal(downstream_dists[i]):
            continue
        r_coeff[i], _ = pearsonr(upstream_dists[i], downstream_dists[i])

    # Most likely recombinant sequence is the sequence with the lowest coefficient.
    # np.argmin does not skip NaNs: once any NaN is present, ordinary "<" comparisons
    # against it are always False, so it "freezes" on the first NaN's index regardless of
    # whether a smaller real value appears later in the array. np.nanargmin ignores NaNs
    # and finds the true minimum among the real values; it raises ValueError only when
    # every index is NaN (all three correlations undefined), in which case there is no
    # statistically meaningful choice and we fall back to the first sequence.
    trp_names = copy.copy(trp.names)
    try:
        best_idx = np.nanargmin(r_coeff)
    except ValueError:
        best_idx = 0
    rec_name = trp_names.pop(best_idx)
    p_names = trp_names

    return rec_name, p_names


class TripletGenerator:
    def __init__(self, alignment, seq_names, ref_align=None, ref_names=None):
        """
        :param alignment:  numpy.array, a character array of 'n' sequences
        :param seq_names:  list, sequence labels / names
        :param ref_align:  numpy.array, a character array of 'n' sequences
        :param ref_names:  list, reference labels / names
        """
        self.alignment = alignment
        self.seq_names = seq_names
        self.ref_align = ref_align
        self.ref_names = ref_names

        if isinstance(self.ref_align, np.ndarray):
            self.combinations = product(
                list(combinations(range(self.alignment.shape[0]), 1)),
                list(combinations(range(self.ref_align.shape[0]), 2))
            )  # Example: ((1,), (1, 2))
        else:
            self.combinations = combinations(
                range(self.alignment.shape[0]),  # number of "rows" (sequences)
            3)  # all combinations of three elements

    def __iter__(self):
        return self

    def __next__(self):
        return self.next()

    def skip(self):
        """
        Advance past one combination without building the (relatively
        expensive, since it computes site indices via `backend.triplet_site_indices`
        and two more site-classification passes -- see `Triplet.__init__`)
        `Triplet` object. Used by the MPI code path in `Scanner.run_scans` so that
        ranks don't redundantly pay the full per-triplet construction cost for
        triplets owned by OTHER ranks (`Triplet` construction was previously
        unconditional in the shared `for trp_count, triplet in enumerate(triplets):`
        loop, so every rank built every triplet even though `trp_count % nprocs ==
        my_rank` then discarded all but its own 1/nprocs share of them).
        """
        next(self.combinations)

    def next(self):
        idxs = next(self.combinations)

        if isinstance(self.ref_align, np.ndarray):
            query_idx = idxs[0]
            ref_idxs = idxs[1]
            seqs = np.take(self.alignment, query_idx, axis=0) # one row of query sequences
            refs = np.take(self.ref_align, ref_idxs, axis=0) # two rows of ref sequences
            seqs = np.concatenate((seqs, refs))
            names = [self.seq_names[i] for i in query_idx] + [self.ref_names[i] for i in ref_idxs]
        else:
            seqs = np.take(self.alignment, idxs, axis=0)
            names = [self.seq_names[i] for i in idxs]
            
        return Triplet(seqs, names, idxs)


class Triplet:
    def __init__(self, seqs, names, idxs=None):
        """
        :param seqs:  numpy.array
        """
        self.sequences = seqs
        self.names = names
        self.idxs = idxs
        self._site_indices = backend.triplet_site_indices(seqs)
        self.poly_sites_align, self.poly_sites = self.remove_monomorphic_sites()
        self.info_sites_align, self.info_sites, self.uninfo_sites = self.remove_uninformative_sites()

    def get_sequence_name(self, trp_idx):
        return self.names[trp_idx]

    def get_seq_from_name(self, trp_name):
        for i, name in enumerate(self.names):
            if trp_name == name:
                return self.sequences[i]

    def get_triplets(self):
        return self.sequences

    def get_trp_names(self):
        return self.names

    def remove_uninformative_sites(self):
        """
        Remove sites that are all the same or all different, leaving 
        phylogenetically-informative sites.
        :return:  numpy.Array, alignment containing only informative sites
                  list, integer indices of informative sites in original alignment
                  list, integer indices of non-informative sites in original alignment
        """
        if self._site_indices is not None:
            _, infor_sites, uninfor_sites = self._site_indices
            return self.sequences[:, infor_sites], infor_sites, uninfor_sites

        infor_sites = []
        uninfor_sites = []
        for i in range(self.sequences.shape[1]):
            col = self.sequences[:, i]
            if np.unique(col).shape[0] == 2:
                infor_sites.append(i)  # store index
            else:
                uninfor_sites.append(i)

        # Build "new alignment"
        new_aln = self.sequences[:, infor_sites]
        return new_aln, infor_sites, uninfor_sites

    def remove_monomorphic_sites(self):
        """
        Remove monomorphic sites
        :return: a tuple containing the polymorphic sites and the positions of polymorphic sites
        """
        if self._site_indices is not None:
            poly_sites, _, _ = self._site_indices
            return self.sequences[:, poly_sites], poly_sites

        poly_sites = []
        # Find positions of polymorphic sites
        for i in range(self.sequences.shape[1]):
            col = self.sequences[:, i]
            if not np.all(col == col[0]):
                # Record polymorphic sites because it seems shorter than
                poly_sites.append(i)

        # Build "new alignment"
        new_align = self.sequences[:, poly_sites]

        return new_align, poly_sites

    def get_win_size(self, offset, win_size, fixed_win_size, num_var_sites, frac_var_sites):
        """
        Sets the size (can be fixed or variable) of the sliding window
        :param offset: the step size

        Note: Chimaera/MaxChi's own `execute()` no longer call this method -- each computes
        its own local, offset-free variable window size instead (see `get_window_size` in
        chimaera.py/maxchi.py). It is kept, and its crash risks fixed, for its existing
        public-API test coverage: the `frac_var_sites` branch divided by each polymorphic
        site's own column index without guarding a leading site at column 0 (raising
        ZeroDivisionError), and could loop forever when there are no polymorphic sites at
        all (or only a column-0 site) since nothing would ever advance `frac`. Both are
        now guarded without changing the output for any previously-computable input.
        """
        # Fixed window length
        if fixed_win_size:
            return win_size

        # User specified number of variable sites
        else:
            if len(self.poly_sites) > 1.5 * win_size:
                return round(0.75 * len(self.poly_sites))

            elif num_var_sites:
                if not self.poly_sites:
                    return offset
                curr = min(num_var_sites - 1, len(self.poly_sites) - 1)
                return self.poly_sites[curr] + offset

            # User specified proportion of variable sites
            else:
                num_var_sites = 1
                frac = 0
                while frac < frac_var_sites:
                    progressed = False
                    for var_site in self.poly_sites:
                        if var_site == 0:
                            continue
                        frac = num_var_sites / var_site
                        num_var_sites += 1
                        progressed = True
                    if not progressed:
                        # No polymorphic site (list empty, or every site is at column 0)
                        # can ever advance `frac`; stop instead of looping forever.
                        break
                return round(frac * num_var_sites)
