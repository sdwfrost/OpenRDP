import importlib
import sys

import numpy as np

try:
    _rust = importlib.import_module("openrdp._rust")
except ImportError:  # pragma: no cover - exercised when extension is not built
    _rust = None


HAS_RUST = _rust is not None


def _as_bytes(seq):
    if isinstance(seq, (bytes, bytearray)):
        return bytes(seq)
    if isinstance(seq, np.ndarray):
        if seq.dtype.kind == "U" and seq.dtype.itemsize == 4 and seq.flags["C_CONTIGUOUS"]:
            # Fast path: numpy always stores '<U1'/'>U1' scalars as fixed
            # 4-byte UTF-32 code units, so a single native decode+encode
            # replaces a Python-level tolist()+join() loop. This dominates
            # for long alignments, where per-triplet _as_bytes conversion is
            # otherwise a large share of every backend call's wall time.
            little = (
                seq.dtype.byteorder == "<"
                or (seq.dtype.byteorder == "=" and sys.byteorder == "little")
            )
            codec = "utf-32-le" if little else "utf-32-be"
            return seq.tobytes().decode(codec).encode("ascii")
        if seq.dtype.kind in ("S", "U", "O"):
            return "".join(seq.astype(str).tolist()).encode("ascii")
        return bytes(seq.tolist())
    if isinstance(seq, str):
        return seq.encode("ascii")
    if isinstance(seq, (list, tuple)) and all(isinstance(item, (int, np.integer)) for item in seq):
        return bytes(int(item) for item in seq)
    return "".join(map(str, seq)).encode("ascii")


def percent_diff(seq1, seq2):
    if HAS_RUST:
        return _rust.percent_diff_bytes(_as_bytes(seq1), _as_bytes(seq2))
    s1 = np.asarray(seq1)
    s2 = np.asarray(seq2)
    s1_valid = (s1 == 'A') | (s1 == 'T') | (s1 == 'G') | (s1 == 'C')
    s2_valid = (s2 == 'A') | (s2 == 'T') | (s2 == 'G') | (s2 == 'C')
    valid = s1_valid & s2_valid
    diffs = np.sum(s1[valid] != s2[valid])
    num_valid = valid.sum()
    return diffs.sum() / num_valid if num_valid else 0


def jc_distance(seq1, seq2):
    if HAS_RUST:
        return _rust.jc_distance_bytes(_as_bytes(seq1), _as_bytes(seq2))
    p_dist = percent_diff(seq1, seq2)
    if p_dist >= 0.75:
        return 1
    return -0.75 * np.log(1 - (p_dist * 4 / 3)) if p_dist else 0


def maxchi_table(reg1_right, reg2_right, reg1_left, reg2_left):
    if HAS_RUST:
        return np.array(_rust.maxchi_table(
            _as_bytes(reg1_right), _as_bytes(reg2_right),
            _as_bytes(reg1_left), _as_bytes(reg2_left),
        ))
    reg1_left = np.asarray(list(reg1_left))
    reg2_left = np.asarray(list(reg2_left))
    reg1_right = np.asarray(list(reg1_right))
    reg2_right = np.asarray(list(reg2_right))
    left_matches = np.sum(reg1_left == reg2_left)
    left_mismatches = len(reg1_left) - left_matches
    right_matches = np.sum(reg1_right == reg2_right)
    right_mismatches = len(reg1_right) - right_matches
    return np.array([
        [left_matches, left_mismatches, left_matches + left_mismatches],
        [right_matches, right_mismatches, right_matches + right_mismatches],
        [left_matches + right_matches, left_mismatches + right_mismatches,
         left_matches + right_matches + left_mismatches + right_mismatches]
    ])


def chimaera_table(reg_left, reg_right, half_win_size):
    if HAS_RUST:
        return _rust.chimaera_table(_as_bytes(reg_left), _as_bytes(reg_right), int(half_win_size))
    c_table = [[0, 0, 0],
               [0, 0, 0],
               [0, 0, 0]]
    count_r_ones = np.count_nonzero(reg_right)
    c_table[0][0] = count_r_ones
    c_table[0][1] = abs(half_win_size - count_r_ones)
    count_l_ones = np.count_nonzero(reg_left)
    c_table[1][0] = count_l_ones
    c_table[1][1] = abs(half_win_size - count_l_ones)
    c_table[0][2] = c_table[0][0] + c_table[0][1]
    c_table[1][2] = c_table[1][0] + c_table[1][1]
    c_table[2][0] = c_table[0][0] + c_table[1][0]
    c_table[2][1] = c_table[0][1] + c_table[1][1]
    c_table[2][2] = c_table[0][2] + c_table[1][2]
    return c_table


def pairwise_identity(reg_ab, reg_bc, reg_ac):
    if HAS_RUST:
        ab, bc, ac = _rust.pairwise_identity_bytes(
            _as_bytes(reg_ab[0]), _as_bytes(reg_ab[1]),
            _as_bytes(reg_bc[0]), _as_bytes(reg_bc[1]),
            _as_bytes(reg_ac[0]), _as_bytes(reg_ac[1]),
        )
        return list(map(int, ab)), list(map(int, bc)), list(map(int, ac))
    a_b = [int(reg_ab[0, i] == reg_ab[1, i]) for i in range(reg_ab.shape[1])]
    b_c = [int(reg_bc[0, i] == reg_bc[1, i]) for i in range(reg_bc.shape[1])]
    a_c = [int(reg_ac[0, i] == reg_ac[1, i]) for i in range(reg_ac.shape[1])]
    return a_b, b_c, a_c


def upgma_hamming_matrix(sequences):
    """
    Bulk all-pairs Hamming-distance matrix for `common.setup_upgma`.
    `sequences` is the full n x L alignment (any row-iterable of
    per-character rows, e.g. a 2D numpy char array). Returns a flat list
    of n*n floats (row-major, symmetric, zero diagonal) matching
    `sum(seq != seq2)` for every pair, or None if the Rust extension
    isn't built (callers fall back to the pure-Python nested loop).
    """
    if HAS_RUST:
        return _rust.upgma_hamming_matrix([_as_bytes(seq) for seq in sequences])
    return None


def siscan_count_patterns(seq_array):
    if HAS_RUST:
        return _rust.siscan_count_patterns(*[_as_bytes(seq) for seq in seq_array])
    a, b, c, d = seq_array
    pat_counts = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    ab = a == b
    bc = b == c
    ac = a == c
    ad = a == d
    cd = c == d
    bd = b == d
    pat_counts[0] = np.sum(np.logical_not(ab) & np.logical_not(ac) & np.logical_not(ad) & np.logical_not(bc) & np.logical_not(bd) & np.logical_not(cd))
    pat_counts[1] = np.sum(ab & np.logical_not(ac) & np.logical_not(ad) & np.logical_not(cd))
    pat_counts[2] = np.sum(ac & np.logical_not(ab) & np.logical_not(ad) & np.logical_not(bd))
    pat_counts[3] = np.sum(ad & np.logical_not(ab) & np.logical_not(ac) & np.logical_not(bc))
    pat_counts[4] = np.sum(bc & np.logical_not(ab) & np.logical_not(bd) & np.logical_not(ad))
    pat_counts[5] = np.sum(bd & np.logical_not(ab) & np.logical_not(bc) & np.logical_not(ac))
    pat_counts[6] = np.sum(cd & np.logical_not(bc) & np.logical_not(ac) & np.logical_not(ab))
    pat_counts[7] = np.sum(ab & cd & np.logical_not(bc))
    pat_counts[8] = np.sum(ac & bd & np.logical_not(bc))
    pat_counts[9] = np.sum(ad & bc & np.logical_not(ab))
    pat_counts[10] = np.sum(ab & bc & np.logical_not(ad))
    pat_counts[11] = np.sum(ab & bd & np.logical_not(ac))
    pat_counts[12] = np.sum(ac & cd & np.logical_not(ab))
    pat_counts[13] = np.sum(bc & cd & np.logical_not(ab))
    pat_counts[14] = np.sum(ab & bc & ad)
    return pat_counts


def rdp_execute(triplet, win_size, min_id, max_id, total_triplets):
    if not HAS_RUST:
        return None
    raw_results = _rust.rdp_execute(
        _as_bytes(triplet.sequences[0]),
        _as_bytes(triplet.sequences[1]),
        _as_bytes(triplet.sequences[2]),
        list(map(int, triplet.info_sites)),
        int(win_size),
        float(min_id),
        float(max_id),
        int(total_triplets),
    )
    results = []
    names = triplet.names
    for rec_idx, parent_idxs, start, end, pvalue in raw_results:
        results.append((
            names[rec_idx],
            [names[parent_idx] for parent_idx in parent_idxs],
            start,
            end,
            pvalue,
        ))
    return results


def triplet_site_indices(sequences):
    if not HAS_RUST:
        return None
    return _rust.triplet_site_indices(
        _as_bytes(sequences[0]),
        _as_bytes(sequences[1]),
        _as_bytes(sequences[2]),
    )


def maxchi_execute(triplet, win_size, fail, max_pvalue=0.05, strip_gaps=False):
    if not HAS_RUST:
        return None
    raw_results = _rust.maxchi_execute(
        _as_bytes(triplet.sequences[0]),
        _as_bytes(triplet.sequences[1]),
        _as_bytes(triplet.sequences[2]),
        list(map(int, triplet.poly_sites)),
        int(win_size),
        int(fail),
        float(max_pvalue),
        bool(strip_gaps),
    )
    names = triplet.names
    return [
        (
            names[rec_idx],
            [names[parent_idx] for parent_idx in parent_idxs],
            start,
            end,
            pvalue,
        )
        for rec_idx, parent_idxs, start, end, pvalue in raw_results
    ]


def chimaera_execute(triplet, win_size, max_pvalue, strip_gaps, fail):
    if not HAS_RUST:
        return None
    raw_results = _rust.chimaera_execute(
        _as_bytes(triplet.sequences[0]),
        _as_bytes(triplet.sequences[1]),
        _as_bytes(triplet.sequences[2]),
        list(map(int, triplet.info_sites)),
        int(win_size),
        float(max_pvalue),
        bool(strip_gaps),
        int(fail),
    )
    names = triplet.names
    return [
        (
            names[rec_idx],
            [names[parent_idx] for parent_idx in parent_idxs],
            start,
            end,
            pvalue,
        )
        for rec_idx, parent_idxs, start, end, pvalue in raw_results
    ]


def siscan_shuffle_zscore(parent1, parent2, recombinant, out, ps_ind, permutations, seed):
    if not HAS_RUST:
        return None
    return _rust.siscan_shuffle_zscore(
        _as_bytes(parent1),
        _as_bytes(parent2),
        _as_bytes(recombinant),
        _as_bytes(out),
        bool(ps_ind[0]),
        int(ps_ind[1]),
        int(permutations),
        int(seed),
    )


def siscan_window_scan_dense(sequences, out, align_len, win_size, step_size, permutations, seed):
    if not HAS_RUST:
        return None
    align_len = int(align_len)
    pattern_flat, sum_flat, bounds_flat, num_windows = _rust.siscan_window_zscores(
        _as_bytes(sequences[0]),
        _as_bytes(sequences[1]),
        _as_bytes(sequences[2]),
        _as_bytes(out),
        align_len,
        int(win_size),
        int(step_size),
        int(permutations),
        int(seed),
    )
    pattern_values = np.asarray(pattern_flat, dtype=float).reshape(num_windows, 15)
    sum_values = np.asarray(sum_flat, dtype=float).reshape(num_windows, 9)
    window_bounds = np.asarray(bounds_flat, dtype=int).reshape(num_windows, 2)
    return pattern_values, sum_values, window_bounds


def siscan_window_zscores(sequences, out, align_len, win_size, step_size, permutations, seed):
    dense_scores = siscan_window_scan_dense(
        sequences, out, align_len, win_size, step_size, permutations, seed
    )
    if dense_scores is None:
        return None
    align_len = int(align_len)
    if align_len == 0:
        return np.empty((0, 15)), np.empty((0, 9))
    dense_pattern_values, dense_sum_values, window_bounds = dense_scores
    pattern_values = np.zeros((align_len, 15), dtype=float)
    sum_values = np.zeros((align_len, 9), dtype=float)
    for window_index, (start, _end) in enumerate(window_bounds):
        center = (int(start) + int(start) + int(win_size)) // 2
        if center >= align_len:
            continue
        pattern_values[center] = dense_pattern_values[window_index]
        sum_values[center] = dense_sum_values[window_index]
    return pattern_values, sum_values


def siscan_scan_all(names, sequences, align_len, tree_dist, outgroup_seq_idx, outgroup_perm,
                     win_size, step_size, z_cut_find_signal, z_cut_find_interval, final_threshold):
    """
    Bulk, all-triplets Siscan scan (see `siscan_scan_all`'s doc comment in
    src/siscan.rs for the full rationale/derivation): takes the WHOLE
    alignment and internally generates every `C(n, 3)` triplet
    combination, parallelized with Rayon across all of them in one call,
    instead of `Siscan.execute` being called once per triplet from a
    Python loop (which multiplies its remaining per-triplet Python
    overhead by O(n^3) triplet growth).

    Returns `None` if the Rust extension isn't available (no Python
    fallback is implemented for this bulk path -- callers should fall
    back to the existing per-triplet `Siscan.execute` loop in that case).
    """
    if not HAS_RUST:
        return None
    return _rust.siscan_scan_all(
        list(names),
        [_as_bytes(seq) for seq in sequences],
        int(align_len),
        [float(v) for v in tree_dist],
        int(outgroup_seq_idx),
        [int(v) for v in outgroup_perm],
        int(win_size),
        int(step_size),
        float(z_cut_find_signal),
        float(z_cut_find_interval),
        float(final_threshold),
    )


def rdp_execute_all(names, sequences, win_size, min_id, max_id, max_pvalues):
    """
    Bulk, all-triplets RDP scan (see `rdp_execute_all`'s doc comment in
    src/rdp.rs for the full rationale/derivation): takes the WHOLE
    alignment and internally generates every `C(n, 3)` triplet
    combination, parallelized with Rayon across all of them in one call,
    instead of `RdpMethod.execute` being called once per triplet from a
    Python loop.

    Returns `None` if the Rust extension isn't available (no Python
    fallback is implemented for this bulk path -- callers should fall
    back to the existing per-triplet `RdpMethod.execute` loop instead).
    """
    if not HAS_RUST:
        return None
    return _rust.rdp_execute_all(
        list(names),
        [_as_bytes(seq) for seq in sequences],
        int(win_size),
        float(min_id),
        float(max_id),
        float(max_pvalues),
    )


def maxchi_execute_all(names, sequences, win_size, fail, max_pvalue, strip_gaps):
    """
    Bulk, all-triplets MaxChi scan; see `rdp_execute_all` above and
    `maxchi_execute_all`'s doc comment in src/maxchi.rs. Only implements
    the fixed-window-size variant, matching `MaxChi.execute`'s own
    `fixed_win_size`-gated Rust fast path.
    """
    if not HAS_RUST:
        return None
    return _rust.maxchi_execute_all(
        list(names),
        [_as_bytes(seq) for seq in sequences],
        int(win_size),
        int(fail),
        float(max_pvalue),
        bool(strip_gaps),
    )


def chimaera_execute_all(names, sequences, win_size, max_pvalue, strip_gaps, fail):
    """
    Bulk, all-triplets Chimaera scan; see `rdp_execute_all` above and
    `chimaera_execute_all`'s doc comment in src/chimaera.rs. Only
    implements the fixed-window-size variant, matching `Chimaera.execute`'s
    own `fixed_win_size`-gated Rust fast path.
    """
    if not HAS_RUST:
        return None
    return _rust.chimaera_execute_all(
        list(names),
        [_as_bytes(seq) for seq in sequences],
        int(win_size),
        float(max_pvalue),
        bool(strip_gaps),
        int(fail),
    )


def bootscan_distances(query_window, ref_window, rand_indices):
    if not HAS_RUST:
        return None
    query_rows = [_as_bytes(row) for row in query_window]
    ref_rows = [] if ref_window is None else [_as_bytes(row) for row in ref_window]
    return _rust.bootscan_distances(query_rows, ref_rows, list(map(int, rand_indices)))


def bootscan_distance_replicates(query_window, ref_window, rand_index_sets):
    if not HAS_RUST:
        return None
    query_rows = [_as_bytes(row) for row in query_window]
    ref_rows = [] if ref_window is None else [_as_bytes(row) for row in ref_window]
    index_sets = [list(map(int, indices)) for indices in rand_index_sets]
    flat_values, num_replicates, num_pairs = _rust.bootscan_distance_replicates(
        query_rows, ref_rows, index_sets
    )
    return np.asarray(flat_values, dtype=float).reshape(num_replicates, num_pairs)


def bootscan_execute_all(names, sequences, dists_by_window, num_replicates, win_size, step_size, cutoff):
    """
    Bulk, all-triplets Bootscan scan; see `bootscan_execute_all`'s doc
    comment in src/bootscan.rs for the full rationale/derivation. Only
    implements the plain (non-reference-alignment) triplet structure,
    matching every other bulk path's `not ref_file` gating.

    `dists_by_window` must be the list of per-window bootstrap distance
    arrays `Bootscan.scan_in_memory` produces (one call per window,
    unchanged); each is converted to `float32` here before being passed
    across the FFI boundary as raw bytes -- an exact, lossless upcast from
    the `float16` values `Bootscan._compute_dists` actually stores, and far
    cheaper to marshal than a nested Python list of floats.
    """
    if not HAS_RUST:
        return None
    seqs_bytes = [_as_bytes(seq) for seq in sequences]
    window_bytes = [np.asarray(d, dtype=np.float32).tobytes() for d in dists_by_window]
    return _rust.bootscan_execute_all(
        list(names),
        seqs_bytes,
        window_bytes,
        int(num_replicates),
        int(win_size),
        int(step_size),
        float(cutoff),
    )


def geneconv_scan(names, seqs, gscale, ignore_indels, min_length, min_poly, min_score,
                   max_overlap, permutations, seed, find_outer_sequence=True, find_outer_pair=False,
                   max_pvalue=1.0):
    if not HAS_RUST:
        return None
    raw_results = _rust.geneconv_scan(
        list(names),
        [_as_bytes(seq) for seq in seqs],
        float(gscale),
        bool(ignore_indels),
        int(min_length),
        int(min_poly),
        float(min_score),
        int(max_overlap),
        int(permutations),
        int(seed),
        bool(find_outer_sequence),
        bool(find_outer_pair),
        float(max_pvalue),
    )
    return [
        (rec, parents, (start, end), pvalue)
        for rec, parents, start, end, pvalue in raw_results
    ]


def threeseq_scan(names, seqs):
    if not HAS_RUST:
        return None
    return _rust.threeseq_scan(list(names), [_as_bytes(seq) for seq in seqs])


def merge_breakpoints(raw_results):
    if not HAS_RUST:
        return None
    try:
        numeric_results = [
            (rec, list(parents), int(start), int(end), float(pvalue))
            for rec, parents, start, end, pvalue in raw_results
        ]
    except (TypeError, ValueError):
        return None
    return [
        (rec, tuple(parents), start, end, pvalue)
        for rec, parents, start, end, pvalue in _rust.merge_breakpoints_numeric(numeric_results)
    ]
