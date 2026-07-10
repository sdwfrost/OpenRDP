import math
import os
import random
from itertools import combinations

from openrdp.common import read_fasta
from openrdp import backend

EULER_GAMMA = 0.5772156649015329


def _solve_lambda(p_match, penalty):
    """
    The unique positive root of `p*e^lambda + (1-p)*e^(-lambda*penalty) = 1`,
    found by bisection -- the exact Karlin-Altschul/Cramer-Lundberg rate
    parameter for a two-valued (+1 / -penalty) i.i.d. random walk with match
    probability `p`. Mirrors `solve_lambda` in `src/geneconv.rs`; see that
    module's docstring for the statistical background and references.
    Returns None when no positive root exists or inputs are degenerate.

    `p_match` must be strictly between 0 and 1: at p_match == 0 (a pair that
    differs at every site) the +1 term vanishes and f(lambda) < 0 for every
    lambda > 0, so there is no positive root to bracket (the only root is
    the trivial lambda == 0); the bracket-expansion loop below would
    otherwise double `hi` without ever finding a sign change.
    """
    if not (0.0 < p_match < 1.0) or penalty <= 0 or not math.isfinite(penalty):
        return None
    p_mismatch = 1.0 - p_match
    drift = p_match - p_mismatch * penalty
    if drift >= 0.0:
        return None

    def f(lam):
        # p_match * e^lam grows without bound as lam increases (that's the
        # whole point -- we're bracketing the root from below), but for
        # large lam this can overflow float64 well before the root is
        # found. Treat an overflow as "f is very positive" rather than
        # letting `math.exp` raise, since we only ever need the SIGN of f
        # during bisection.
        try:
            return p_match * math.exp(lam) + p_mismatch * math.exp(-lam * penalty) - 1.0
        except OverflowError:
            return math.inf

    lo, hi = 1e-9, 1.0
    expand_iters = 0
    while f(hi) < 0.0:
        hi *= 2.0
        expand_iters += 1
        if expand_iters > 200 or not math.isfinite(hi):
            return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    lam = 0.5 * (lo + hi)
    return lam if math.isfinite(lam) and lam > 0.0 else None


def _gumbel_survival(t):
    """Standard Gumbel(0, 1) survival function `1 - exp(-exp(-t))`."""
    y = math.exp(-t)
    return -math.expm1(-y)


class GeneConv:
    def __init__(self, gscale=1, ignore_indels=False, min_length=1, min_poly=2, min_score=2,
                 max_overlap=1, max_pvalue=0.05, find_outer_sequence=True, find_outer_pair=False,
                 find_outer_group=False, groups=None, circular=False, settings=None, verbose=False):
        """
        Constructs a GeneConv object
        :param gscale: mismatch penalty
        :param ignore_indels: Ignore indels or treat indels as one polymorphism (default = False)
        :param min_length: Minimum length of the fragments
        :param min_poly: Minimum number of polymorphic sites
        :param min_score: Minimum pairwise score
        :param max_overlap: Maximum number of overlapping pairs
        :param max_pvalue: Only report fragments with a p-value at or below this threshold,
                            matching GENECONV's own documented default of 0.05
                            (https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html:
                            "By default, fragments are included in global or pairwise lists
                            if the P-value is 0.05 or smaller").
        :param find_outer_sequence: Also search for "outer sequence" fragments (maximal runs
                            where a single sequence has a unique base at every polymorphic
                            site, suggestive of gene conversion from outside the alignment),
                            matching GENECONV's own documented default ("By default, GENECONV
                            looks for significant inner and outer sequence fragments").
                            Reported using the same `parents=['-', '-']` sentinel already used
                            elsewhere in this module (see `parse_output`) for "not a real pair".
        :param find_outer_pair: Also search for "outer pair" fragments (maximal runs where a
                            PAIR of sequences DIFFER at every polymorphic site -- the mirror
                            image of an inner fragment, suggestive of a gene conversion event
                            from a third, possibly-unsampled sequence). Matches GENECONV's own
                            documented default of *off*: "To have GENECONV look for significant
                            outer pair or outer group fragments, enter -Outerpair or
                            -Outergroup" (i.e. unlike outer-sequence fragments, these are not
                            searched for unless explicitly requested). Reported with
                            `parents=[name, name]` (the second sequence's name duplicated in
                            both parent slots) to distinguish it from an inner fragment's
                            `[name, '-']` and an outer-sequence fragment's `['-', '-']`, since
                            an outer-pair fragment is about an unordered pair rather than a
                            child/parent relationship.
        :param find_outer_group: Also search for "outer group" fragments (maximal runs where a
                            whole GROUP of sequences is polymorphic at every site, suggestive of
                            gene conversion into that group from outside it). Per GENECONV's
                            docs, these "are defined only if an alignment has a group
                            structure" and are off by default like outer-pair fragments; also
                            requires `groups` to be set (a no-op otherwise, matching that same
                            documented constraint). Reported with `rec` set to the group's
                            label and `parents=['GROUP', 'GROUP']` (a fixed sentinel, distinct
                            from the inner/outer-sequence/outer-pair conventions, since an
                            outer-group fragment describes a group of arbitrary size rather
                            than a single sequence or an ordered pair).
        :param groups: Group structure for outer-group fragments (and, in principle, future
                            within-group-only scans): either a dict `{label: [seq_name, ...]}`
                            for explicitly named groups, or a plain list of lists of sequence
                            names (auto-labeled "Group0", "Group1", ...), matching GENECONV's
                            own `-Group` (named) or `-Blocsize` (auto-partitioned, not
                            implemented here -- construct the equivalent `groups` list
                            manually) options. `None` (the default) means no group structure,
                            so outer-group fragments are never searched for regardless of
                            `find_outer_group`.
        :param circular: Also search for fragments that wrap around the alignment boundary
                            (all fragment types: inner, outer-sequence, outer-pair, and
                            outer-group), matching GENECONV's `-Circular` option for circular
                            genomes (e.g. viral or bacterial chromosomes physically sequenced
                            as complete circles, where a real gene-conversion event could span
                            the arbitrary linearization point chosen for the alignment). Off by
                            default, matching GENECONV's own default. A wrapped fragment is
                            reported with `start > end` (both are still real 1-based alignment
                            positions): `start` is late in the alignment, `end` is early,
                            having wrapped around -- this is the only case where `start > end`
                            is possible in this module's output.
        """
        if settings is not None:
            self.set_options_from_config(settings)
            self.validate_options()

        else: # pragma: no cover
            self.gscale = gscale
            self.ignore_indels = ignore_indels
            self.min_length = min_length
            self.min_poly = min_poly
            self.min_score = min_score
            self.max_overlap = max_overlap
            self.max_pvalue = max_pvalue
            self.find_outer_sequence = find_outer_sequence
            self.find_outer_pair = find_outer_pair
            self.find_outer_group = find_outer_group
            self.circular = circular

        # `groups` has no natural single-line INI representation, so unlike
        # the other options it is always taken directly from the
        # constructor argument, independent of whether `settings` was used
        # for the rest of the configuration.
        if groups is None:
            self.groups = None
        elif isinstance(groups, dict):
            self.groups = dict(groups)
        else:
            self.groups = {f"Group{i}": list(group) for i, group in enumerate(groups)}

        self.raw_results = []
        self.results = []
        self.name = 'geneconv'

    def set_options_from_config(self, settings):
        """
        Set the parameters of GENECONV from the config file
        :param settings: a dictionary of settings
        """
        self.gscale = int(settings['mismatch_penalty'])

        if settings['indels_as_polymorphisms'] == 'True':
            self.ignore_indels = False
        elif settings['indels_as_polymorphisms'] == 'False':
            self.ignore_indels = True
        else:
            self.ignore_indels = None

        self.min_length = int(settings['min_len'])
        self.min_poly = int(settings['min_poly'])
        self.min_score = int(settings['min_score'])
        self.max_overlap = int(settings['max_num'])
        self.max_pvalue = abs(float(settings.get('max_pvalue', 0.05)))
        self.find_outer_sequence = settings.get('find_outer_sequence', 'True') != 'False'
        self.find_outer_pair = settings.get('find_outer_pair', 'False') == 'True'
        self.find_outer_group = settings.get('find_outer_group', 'False') == 'True'
        self.circular = settings.get('circular', 'False') == 'True'

    def validate_options(self):
        """
        Check if the options from the config file are valid
        If the options are invalid, the default value will be used instead
        """
        if not isinstance(self.ignore_indels, bool):
            print("Invalid option for 'indels_as_polymorphisms'.\nUsing default value (False) instead.\n")
            self.ignore_indels = False

        if self.min_length <= 0:
            print("Invalid option for 'min_len'.\nUsing default value (1) instead.")
            self.min_length = 1

        if self.min_poly < 1:
            print("Invalid option for 'min_score'.\nUsing default value (2) instead.")
            self.min_poly = 2

        if self.max_overlap < 0:
            print("Invalid option for 'max_num'.\nUsing default value (1) instead.")
            self.max_overlap = 1

        if self.max_pvalue <= 0 or self.max_pvalue > 1:
            print("Invalid option for 'max_pvalue'.\nUsing default value (0.05) instead.")
            self.max_pvalue = 0.05

    def execute(self, in_path):
        """
        Execute a clean-room GENECONV-style inner-fragment scan.

        Monomorphic sites are excluded; each pair of sequences is scanned for
        high-scoring aligned fragments with matches scored +1 and discordant
        polymorphic sites penalized by a pair-specific mismatch penalty.
        Significance is estimated by deterministic whole-column permutations of
        polymorphic sites.
        :param in_path: Path to the input alignment file
        :return: A list of results
        """
        with open(in_path) as handle:
            names, seqs = read_fasta(handle)
        self.raw_results = self.scan_alignment(names, seqs)
        return self.raw_results

    def _polymorphic_sites(self, seqs):
        sites = []
        for pos, col in enumerate(zip(*seqs)):
            if self.ignore_indels and '-' in col:
                continue
            if len(set(col)) > 1:
                sites.append(pos)
        return sites

    def _pair_diff_stats(self, seq_a, seq_b, sites):
        diffs = sum(seq_a[pos] != seq_b[pos] for pos in sites)
        return len(sites), diffs

    def _pair_penalty(self, num_sites, diffs):
        """
        A pair-specific mismatch penalty, rounded *up* to the nearest
        integer. Mirrors `mismatch_penalty` in `src/geneconv.rs`; see that
        function's docstring for the black-box verification against the
        real `geneconv.macOS` binary that established this ceiling (not
        GENECONV's source, which was not read).
        """
        return math.ceil(self.gscale * (num_sites / diffs)) if diffs else num_sites + 1

    def _running_score_fragments(self, names, rec_name, matches, sites, penalty, identity, parents,
                                  total_length=None):
        """
        Shared maximal high-scoring-segment (Kadane-style running score)
        loop used to find inner, outer-sequence, outer-pair, and
        outer-group fragments: a fragment is a maximal run of polymorphic
        sites where `matches[idx]` (a match, e.g. two sequences agreeing
        for inner fragments, or a sequence having a unique base for
        outer-sequence fragments) scores +1 and a non-match scores
        -`penalty`, with the running score reset whenever it would go
        non-positive (so a fragment never starts with a losing run).

        `identity` is an opaque key used later for per-identity overlap
        pruning and permutation-null bookkeeping (a pair index for inner
        fragments, or a sequence index offset into a disjoint range for
        outer-sequence fragments -- see `scan_alignment`).

        If `self.circular` is set, also finds fragments that wrap around
        the alignment boundary (matching GENECONV's `-Circular` "round-
        the-corner" fragments, for circular genomes such as viral or
        bacterial chromosomes), via the standard "double the array" trick
        for circular maximal-subarray problems: the match pattern is
        conceptually repeated twice back-to-back, and the same reset-based
        scan is run once over the doubled sequence, keeping only fragments
        of length <= the original number of sites (so no site is used
        twice). A wrapped fragment is reported with `start > end` (both
        real 1-based alignment positions): `start` is late in the
        alignment, `end` is early, having wrapped around. `total_length`
        (the full alignment length in bp, not just the polymorphic-site
        count) is required to correctly evaluate `min_length` for wrapped
        fragments, since `end - start + 1` is meaningless once `start` and
        `end` are reversed; if omitted, wrapped fragments skip the
        `min_length` check entirely.
        """
        if not sites:
            return []
        n = len(sites)
        circular = getattr(self, 'circular', False)
        ext_matches = matches + matches if circular else matches
        total = len(ext_matches)
        best_score = 0.0
        start_idx = 0
        fragments = []
        for idx in range(total):
            score = 1.0 if ext_matches[idx] else -penalty
            if best_score <= 0:
                best_score = score
                start_idx = idx
            else:
                best_score += score
            if start_idx >= n:
                # This reset point lies entirely within the duplicated
                # second half; any fragment recorded from here on would
                # just be a shifted repeat of one already found starting
                # in the first half (the doubled sequence is periodic with
                # period n), so skip to avoid duplicate output.
                continue
            frag_len = idx - start_idx + 1
            if frag_len > n:
                # Would need to reuse an original site twice; not valid.
                continue
            if best_score >= self.min_score:
                wrapped = idx >= n
                start = sites[start_idx] + 1
                end = sites[idx % n] + 1
                if wrapped:
                    length_ok = total_length is None or (total_length - start + end + 1) >= self.min_length
                else:
                    length_ok = (end - start + 1) >= self.min_length
                if frag_len >= self.min_poly and length_ok:
                    fragments.append({
                        "score": best_score,
                        "rec": rec_name,
                        "parents": parents,
                        "start": start,
                        "end": end,
                        "identity": identity,
                    })
        fragments.sort(key=lambda frag: (-frag["score"], frag["start"], frag["end"]))
        return fragments

    def _pair_fragments(self, names, seq_a, seq_b, sites, pair_index, penalty, total_length=None):
        matches = [seq_a[pos] == seq_b[pos] for pos in sites]
        return self._running_score_fragments(
            names, names[pair_index[0]], matches, sites, penalty,
            identity=("pair", pair_index), parents=[names[pair_index[1]], '-'],
            total_length=total_length,
        )

    def _pair_best_score(self, seq_a, seq_b, sites, penalty, total_length=None):
        pair_frags = self._pair_fragments(
            [str(k) for k in range(2)], seq_a, seq_b, sites, (0, 1), penalty,
            total_length=total_length,
        )
        return pair_frags[0]["score"] if pair_frags else 0.0

    def _seq_uniqueness(self, seqs, sites, seq_idx):
        """
        For sequence `seq_idx`, returns a per-site boolean list marking
        whether that sequence has a base UNIQUE among all sequences at
        that polymorphic site (True), or shares its base with at least one
        other sequence (False) -- the "match"/"mismatch" criterion for
        outer-sequence fragments per GENECONV's public documentation
        (https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html,
        "OUTER SEQUENCE FRAGMENTS": "a maximal segment in which a single
        sequence has a unique base at all polymorphic sites... 'Mismatches'
        are polymorphic sites at which the sequence agrees with at least
        one other sequence in the alignment.").
        """
        unique = []
        for pos in sites:
            base = seqs[seq_idx][pos]
            count = sum(1 for k, seq in enumerate(seqs) if k != seq_idx and seq[pos] == base)
            unique.append(count == 0)
        return unique

    def _outer_seq_fragments(self, names, seqs, sites, seq_idx, penalty, num_pairs, total_length=None):
        """
        Outer-sequence fragments for a single sequence: maximal runs of
        polymorphic sites at which that sequence's base is unique in the
        alignment (see `_seq_uniqueness`). Represented with the existing
        `parents=['-', '-']` sentinel already used elsewhere in this module
        for "not a real pair" (see `parse_output`, which already expects
        this convention when reading real GENECONV output for outer
        fragments). `identity` is offset into a range disjoint from pair
        indices (`num_pairs + seq_idx`) so overlap-pruning treats each
        sequence's outer fragments as their own group, never merged with
        pairwise (inner) fragment groups.
        """
        matches = self._seq_uniqueness(seqs, sites, seq_idx)
        fragments = self._running_score_fragments(
            names, names[seq_idx], matches, sites, penalty,
            identity=("outer_seq", seq_idx), parents=['-', '-'],
            total_length=total_length,
        )
        for frag in fragments:
            frag["pair_idx"] = num_pairs + seq_idx
        return fragments

    def _outer_pair_fragments(self, names, seq_a, seq_b, sites, pair_index, penalty, identity_offset,
                              total_length=None):
        """
        Outer-pair fragments for a pair of sequences: maximal runs of
        polymorphic sites at which the two sequences DIFFER (the mirror
        image of an inner fragment, where matches are sites the pair
        AGREES on). Per GENECONV's public docs
        (https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html,
        "OUTER PAIR FRAGMENTS"): "matches" (score=+1) are sites at which
        the sequences differ, and "mismatches" are sites at which they
        agree. Represented with `parents=[name_b, name_b]` (the second
        sequence's name duplicated in both slots) to distinguish this from
        an inner fragment's `[name_b, '-']` and an outer-sequence
        fragment's `['-', '-']`. `identity` is offset by `identity_offset`
        (disjoint from both pair and outer-sequence identity ranges) so
        overlap-pruning treats outer-pair fragments as their own group.
        """
        matches = [seq_a[pos] != seq_b[pos] for pos in sites]
        fragments = self._running_score_fragments(
            names, names[pair_index[0]], matches, sites, penalty,
            identity=("outer_pair", pair_index), parents=[names[pair_index[1]], names[pair_index[1]]],
            total_length=total_length,
        )
        for frag in fragments:
            frag["pair_idx"] = identity_offset
        return fragments

    def _group_polymorphism(self, seqs, sites, group_indices):
        """
        For a group (subset of sequence indices), returns a per-site
        boolean marking whether that group is POLYMORPHIC at that
        polymorphic site (true, i.e. not all sequences in the group share
        the same base there) or monomorphic within the group (false, all
        group members agree, even though the site is polymorphic
        alignment-wide since it's in `sites`). This is the "match"/
        "mismatch" criterion for outer-group fragments per GENECONV's
        public documentation
        (https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html,
        "OUTER GROUP FRAGMENTS": "a maximal segment in which a particular
        group is polymorphic at all polymorphic sites in the alignment").
        """
        polymorphic = []
        for pos in sites:
            bases = {seqs[k][pos] for k in group_indices}
            polymorphic.append(len(bases) > 1)
        return polymorphic

    def _outer_group_fragments(self, seqs, sites, group_label, group_indices, penalty, identity_offset,
                               total_length=None):
        """
        Outer-group fragments for a group of sequences: maximal runs of
        polymorphic sites at which the group is polymorphic (see
        `_group_polymorphism`). Represented with `rec` set to the group's
        label and `parents=['GROUP', 'GROUP']`, a sentinel distinct from
        the inner (`[name, '-']`), outer-sequence (`['-', '-']`), and
        outer-pair (`[name, name]`) conventions, since an outer-group
        fragment describes a group of arbitrary size rather than a single
        sequence or an ordered pair of sequences. `identity` is offset by
        `identity_offset` (disjoint from all other identity ranges) so
        overlap-pruning treats each group's outer fragments as their own
        group.
        """
        matches = self._group_polymorphism(seqs, sites, group_indices)
        fragments = self._running_score_fragments(
            [], group_label, matches, sites, penalty,
            identity=("outer_group", group_label), parents=['GROUP', 'GROUP'],
            total_length=total_length,
        )
        for frag in fragments:
            frag["pair_idx"] = identity_offset
        return fragments

    def _compute_pair_stats(self, seqs, sites):
        """
        Per-pair (penalty, lambda) statistics computed once from the
        observed alignment. Both are invariant under whole-column
        permutation, since a permutation only reassigns which site
        position holds a given column, not which sequences agree within
        that column (so each pair's total match/mismatch counts, and
        hence its Karlin-Altschul rate, is unchanged by permutation).
        """
        stats = {}
        for i, j in combinations(range(len(seqs)), 2):
            num_sites, diffs = self._pair_diff_stats(seqs[i], seqs[j], sites)
            penalty = self._pair_penalty(num_sites, diffs)
            p_match = (num_sites - diffs) / num_sites if num_sites else 0.0
            stats[(i, j)] = (penalty, _solve_lambda(p_match, penalty))
        return stats

    def _compute_outer_pair_stats(self, seqs, sites):
        """
        Per-pair (penalty, lambda) statistics for outer-pair fragments,
        analogous to `_compute_pair_stats` but with "Ndiff" defined (per
        GENECONV's public docs) as the number of polymorphic sites at
        which the pair AGREES (mismatches, in outer-pair terms), rather
        than the number of sites at which they differ.
        """
        stats = {}
        for i, j in combinations(range(len(seqs)), 2):
            num_sites, diffs = self._pair_diff_stats(seqs[i], seqs[j], sites)
            agrees = num_sites - diffs
            penalty = self._pair_penalty(num_sites, agrees)
            p_match = agrees / num_sites if num_sites else 0.0
            stats[(i, j)] = (penalty, _solve_lambda(p_match, penalty))
        return stats

    def _compute_outer_group_stats(self, seqs, sites, group_labels_and_indices):
        """
        Per-group (penalty, lambda) statistics for outer-group fragments,
        analogous to `_compute_outer_seq_stats` but with "Ndiff" defined as
        the number of polymorphic sites at which the group is monomorphic
        (i.e. NOT polymorphic within the group), per GENECONV's public
        docs ("Fragment scores, mismatch penalties, and KA P-values are
        defined analogously as before").
        """
        stats = {}
        num_sites = len(sites)
        for label, indices in group_labels_and_indices:
            polymorphic = self._group_polymorphism(seqs, sites, indices)
            diffs = sum(1 for is_poly in polymorphic if not is_poly)
            penalty = self._pair_penalty(num_sites, diffs)
            p_match = (num_sites - diffs) / num_sites if num_sites else 0.0
            stats[label] = (penalty, _solve_lambda(p_match, penalty))
        return stats

    def _compute_outer_seq_stats(self, seqs, sites):
        """
        Per-sequence (penalty, lambda) statistics for outer-sequence
        fragments, analogous to `_compute_pair_stats` but with "Ndiff"
        defined (per GENECONV's public docs) as the number of polymorphic
        sites at which the sequence agrees with at least one other
        sequence (i.e. is NOT unique), rather than the number of sites at
        which a specific pair of sequences differ. Like the pairwise
        statistics, this is invariant under whole-column permutation: a
        permutation only reassigns which site position holds a given
        column, not which sequences share a base within that column.
        """
        stats = {}
        num_sites = len(sites)
        for k in range(len(seqs)):
            unique = self._seq_uniqueness(seqs, sites, k)
            diffs = sum(1 for is_unique in unique if not is_unique)
            penalty = self._pair_penalty(num_sites, diffs)
            p_match = (num_sites - diffs) / num_sites if num_sites else 0.0
            stats[k] = (penalty, _solve_lambda(p_match, penalty))
        return stats

    def _per_pair_best_scores(self, seqs, sites, pair_stats, pair_order):
        """
        Returns a list of raw best-fragment scores, one per pair, in
        `pair_order`.
        """
        scores = []
        for i, j in pair_order:
            penalty, _lam = pair_stats[(i, j)]
            scores.append(self._pair_best_score(seqs[i], seqs[j], sites, penalty))
        return scores

    def _per_seq_best_outer_scores(self, seqs, sites, outer_stats):
        """
        Returns a list of raw best outer-sequence-fragment scores, one per
        sequence, in sequence-index order.
        """
        scores = []
        for k in range(len(seqs)):
            penalty, _lam = outer_stats[k]
            unique = self._seq_uniqueness(seqs, sites, k)
            frags = self._running_score_fragments(
                [str(i) for i in range(len(seqs))], str(k), unique, sites, penalty,
                identity=("outer_seq", k), parents=['-', '-'],
            )
            scores.append(frags[0]["score"] if frags else 0.0)
        return scores

    def _per_pair_best_outer_pair_scores(self, seqs, sites, outer_pair_stats, pair_order):
        """
        Returns a list of raw best outer-pair-fragment scores, one per
        pair, in `pair_order`.
        """
        scores = []
        for i, j in pair_order:
            penalty, _lam = outer_pair_stats[(i, j)]
            matches = [seqs[i][pos] != seqs[j][pos] for pos in sites]
            frags = self._running_score_fragments(
                [str(k) for k in range(len(seqs))], str(i), matches, sites, penalty,
                identity=("outer_pair", (i, j)), parents=[str(j), str(j)],
            )
            scores.append(frags[0]["score"] if frags else 0.0)
        return scores

    def _per_group_best_outer_group_scores(self, seqs, sites, outer_group_stats, group_labels_and_indices):
        """
        Returns a list of raw best outer-group-fragment scores, one per
        group, in `group_labels_and_indices` order.
        """
        scores = []
        for label, indices in group_labels_and_indices:
            penalty, _lam = outer_group_stats[label]
            polymorphic = self._group_polymorphism(seqs, sites, indices)
            frags = self._running_score_fragments(
                [], label, polymorphic, sites, penalty,
                identity=("outer_group", label), parents=['GROUP', 'GROUP'],
            )
            scores.append(frags[0]["score"] if frags else 0.0)
        return scores

    def _permutation_pvalues(self, seqs, sites, fragments, pair_stats, pair_order,
                              outer_stats=None, outer_pair_stats=None, outer_group_stats=None,
                              group_labels_and_indices=None, permutations=199, seed=1):
        if not fragments:
            return []
        num_pairs = len(pair_order)
        num_seqs = len(seqs)
        num_groups = len(group_labels_and_indices) if group_labels_and_indices else 0
        rng = random.Random(seed)
        # raw_maxima_by_pair[p] collects that pair's own best-fragment-score
        # null sample across all permutations. Each pair's Gumbel fit (below)
        # is based only on its own scores: two pairs with different lambda
        # (e.g. different divergence) don't share a single common location
        # parameter just because they share a lambda rescaling, so a fit
        # must be done separately per pair, not pooled across pairs.
        raw_maxima_by_pair = [[] for _ in pair_order]
        # raw_maxima_by_seq[k] is the analogous null sample for sequence k's
        # outer-sequence fragments, from the SAME permutations (GENECONV's
        # own docs: "GENECONV uses the same set of permutations for inner
        # and outer fragments").
        raw_maxima_by_seq = [[] for _ in range(num_seqs)] if outer_stats is not None else None
        # raw_maxima_by_outer_pair[p] is the analogous null sample for outer-
        # pair fragments, again from the SAME permutations.
        raw_maxima_by_outer_pair = [[] for _ in pair_order] if outer_pair_stats is not None else None
        # raw_maxima_by_group[g] is the analogous null sample for outer-
        # group fragments, again from the SAME permutations.
        raw_maxima_by_group = [[] for _ in range(num_groups)] if outer_group_stats is not None else None
        cols = [[seq[pos] for seq in seqs] for pos in sites]
        seq_lists = [list(seq) for seq in seqs]
        for _ in range(permutations):
            permuted_cols = cols[:]
            rng.shuffle(permuted_cols)
            for col_idx, pos in enumerate(sites):
                for row_idx, base in enumerate(permuted_cols[col_idx]):
                    seq_lists[row_idx][pos] = base
            permuted_seqs = ["".join(row) for row in seq_lists]
            scores = self._per_pair_best_scores(permuted_seqs, sites, pair_stats, pair_order)
            for pair_idx, score in enumerate(scores):
                raw_maxima_by_pair[pair_idx].append(score)
            if outer_stats is not None:
                outer_scores = self._per_seq_best_outer_scores(permuted_seqs, sites, outer_stats)
                for seq_idx, score in enumerate(outer_scores):
                    raw_maxima_by_seq[seq_idx].append(score)
            if outer_pair_stats is not None:
                outer_pair_scores = self._per_pair_best_outer_pair_scores(
                    permuted_seqs, sites, outer_pair_stats, pair_order,
                )
                for pair_idx, score in enumerate(outer_pair_scores):
                    raw_maxima_by_outer_pair[pair_idx].append(score)
            if outer_group_stats is not None:
                outer_group_scores = self._per_group_best_outer_group_scores(
                    permuted_seqs, sites, outer_group_stats, group_labels_and_indices,
                )
                for group_idx, score in enumerate(outer_group_scores):
                    raw_maxima_by_group[group_idx].append(score)

        pair_location = []
        for pair_idx, (i, j) in enumerate(pair_order):
            _penalty, lam = pair_stats[(i, j)]
            raw_scores = raw_maxima_by_pair[pair_idx]
            if lam is not None and len(raw_scores) >= 2:
                mean = sum(lam * s for s in raw_scores) / len(raw_scores)
                pair_location.append(mean - EULER_GAMMA)
            else:
                pair_location.append(None)

        seq_location = []
        if outer_stats is not None:
            for k in range(num_seqs):
                _penalty, lam = outer_stats[k]
                raw_scores = raw_maxima_by_seq[k]
                if lam is not None and len(raw_scores) >= 2:
                    mean = sum(lam * s for s in raw_scores) / len(raw_scores)
                    seq_location.append(mean - EULER_GAMMA)
                else:
                    seq_location.append(None)

        outer_pair_location = []
        if outer_pair_stats is not None:
            for pair_idx, (i, j) in enumerate(pair_order):
                _penalty, lam = outer_pair_stats[(i, j)]
                raw_scores = raw_maxima_by_outer_pair[pair_idx]
                if lam is not None and len(raw_scores) >= 2:
                    mean = sum(lam * s for s in raw_scores) / len(raw_scores)
                    outer_pair_location.append(mean - EULER_GAMMA)
                else:
                    outer_pair_location.append(None)

        group_location = {}
        if outer_group_stats is not None:
            for group_idx, (label, _indices) in enumerate(group_labels_and_indices):
                _penalty, lam = outer_group_stats[label]
                raw_scores = raw_maxima_by_group[group_idx]
                if lam is not None and len(raw_scores) >= 2:
                    mean = sum(lam * s for s in raw_scores) / len(raw_scores)
                    group_location[label] = mean - EULER_GAMMA
                else:
                    group_location[label] = None

        group_index_by_label = {}
        if group_labels_and_indices:
            group_index_by_label = {label: idx for idx, (label, _indices) in enumerate(group_labels_and_indices)}

        num_identities = (
            num_pairs
            + (num_seqs if outer_stats is not None else 0)
            + (num_pairs if outer_pair_stats is not None else 0)
            + (num_groups if outer_group_stats is not None else 0)
        )
        pvalues = []
        for frag in fragments:
            kind, key = frag["identity"]
            if kind == "pair":
                pair_idx = pair_order.index(key)
                _penalty, lam = pair_stats[key]
                location = pair_location[pair_idx]
                raw_scores = raw_maxima_by_pair[pair_idx]
            elif kind == "outer_seq":
                seq_idx = key
                _penalty, lam = outer_stats[seq_idx]
                location = seq_location[seq_idx]
                raw_scores = raw_maxima_by_seq[seq_idx]
            elif kind == "outer_pair":
                pair_idx = pair_order.index(key)
                _penalty, lam = outer_pair_stats[key]
                location = outer_pair_location[pair_idx]
                raw_scores = raw_maxima_by_outer_pair[pair_idx]
            else:
                group_idx = group_index_by_label[key]
                _penalty, lam = outer_group_stats[key]
                location = group_location[key]
                raw_scores = raw_maxima_by_group[group_idx]
            if lam is not None and location is not None:
                normalized_score = lam * frag["score"]
                pairwise_ka = _gumbel_survival(normalized_score - location)
                pvalues.append(min(1.0, pairwise_ka * max(1, num_identities)))
            else:
                count = sum(score >= frag["score"] for score in raw_scores)
                pvalues.append((count + 1) / (permutations + 1))
        return pvalues

    def scan_alignment(self, names, seqs, permutations=199, seed=1):
        # Outer-group fragments require an arbitrary group structure, and
        # circular fragments require wraparound handling, that the Rust
        # fast path does not (yet) accept/implement; skip it when either is
        # actually in play (outer-group scanning requires find_outer_group
        # AND a group structure -- matching GENECONV's own documented
        # constraint that outer-group fragments "are defined only if an
        # alignment has a group structure" -- circular scanning requires
        # only `self.circular`), falling back to the pure-Python
        # implementation below. All other cases still use the Rust fast
        # path.
        use_outer_group = bool(self.find_outer_group and self.groups)
        use_circular = bool(getattr(self, 'circular', False))
        if not use_outer_group and not use_circular:
            rust_results = backend.geneconv_scan(
                names, seqs, self.gscale, self.ignore_indels, self.min_length,
                self.min_poly, self.min_score, self.max_overlap, permutations, seed,
                find_outer_sequence=self.find_outer_sequence,
                find_outer_pair=self.find_outer_pair,
                max_pvalue=self.max_pvalue,
            )
            if rust_results is not None:
                return [r for r in rust_results if float(r[3]) <= self.max_pvalue]

        sites = self._polymorphic_sites(seqs)
        total_length = len(seqs[0]) if seqs else 0
        pair_stats = self._compute_pair_stats(seqs, sites)
        pair_order = list(combinations(range(len(seqs)), 2))
        fragments = []
        for pair_idx, (i, j) in enumerate(pair_order):
            penalty, _lam = pair_stats[(i, j)]
            for frag in self._pair_fragments(names, seqs[i], seqs[j], sites, (i, j), penalty,
                                             total_length=total_length):
                frag["pair_idx"] = pair_idx
                fragments.append(frag)

        # Outer-sequence fragments are searched for by default, matching
        # GENECONV's own documented default behavior ("By default, GENECONV
        # looks for significant inner and outer sequence fragments").
        outer_stats = None
        if self.find_outer_sequence:
            outer_stats = self._compute_outer_seq_stats(seqs, sites)
            for k in range(len(seqs)):
                penalty, _lam = outer_stats[k]
                for frag in self._outer_seq_fragments(names, seqs, sites, k, penalty, len(pair_order),
                                                       total_length=total_length):
                    fragments.append(frag)

        # Outer-pair fragments are NOT searched for by default, matching
        # GENECONV's own documented default ("To have GENECONV look for
        # significant outer pair or outer group fragments, enter -Outerpair
        # or -Outergroup").
        outer_pair_stats = None
        num_seqs = len(seqs)
        outer_seq_span = num_seqs if self.find_outer_sequence else 0
        if self.find_outer_pair:
            outer_pair_stats = self._compute_outer_pair_stats(seqs, sites)
            for pair_idx, (i, j) in enumerate(pair_order):
                penalty, _lam = outer_pair_stats[(i, j)]
                identity_offset = len(pair_order) + outer_seq_span + pair_idx
                for frag in self._outer_pair_fragments(
                        names, seqs[i], seqs[j], sites, (i, j), penalty, identity_offset,
                        total_length=total_length):
                    fragments.append(frag)

        # Outer-group fragments are only searched for if BOTH explicitly
        # requested (find_outer_group=True, off by default like outer-pair)
        # AND a group structure is set, matching GENECONV's own documented
        # constraint ("These are defined only if an alignment has a group
        # structure").
        outer_group_stats = None
        group_labels_and_indices = None
        if self.find_outer_group and self.groups:
            name_to_index = {name: idx for idx, name in enumerate(names)}
            group_labels_and_indices = [
                (label, [name_to_index[member] for member in members if member in name_to_index])
                for label, members in self.groups.items()
            ]
            group_labels_and_indices = [(label, idxs) for label, idxs in group_labels_and_indices if idxs]
            outer_group_stats = self._compute_outer_group_stats(seqs, sites, group_labels_and_indices)
            outer_pair_span = len(pair_order) if self.find_outer_pair else 0
            for group_idx, (label, indices) in enumerate(group_labels_and_indices):
                penalty, _lam = outer_group_stats[label]
                identity_offset = len(pair_order) + outer_seq_span + outer_pair_span + group_idx
                for frag in self._outer_group_fragments(seqs, sites, label, indices, penalty, identity_offset,
                                                         total_length=total_length):
                    fragments.append(frag)

        fragments.sort(key=lambda frag: (-frag["score"], frag["start"], frag["end"], frag["rec"]))
        fragments = self._select_non_overlapping(fragments, total_length=total_length)
        pvalues = self._permutation_pvalues(
            seqs, sites, fragments, pair_stats, pair_order,
            outer_stats=outer_stats, outer_pair_stats=outer_pair_stats,
            outer_group_stats=outer_group_stats, group_labels_and_indices=group_labels_and_indices,
            permutations=permutations, seed=seed,
        )
        return [
            (frag["rec"], frag["parents"], (frag["start"], frag["end"]), f"{pvalue:.5f}")
            for frag, pvalue in zip(fragments, pvalues) if pvalue <= self.max_pvalue
        ]

    def _select_non_overlapping(self, fragments, total_length=None):
        """
        Greedily keeps fragments (assumed already sorted by descending
        significance) for output, matching GENECONV's documented overlap
        limit: "given a high-scoring fragment, there are at most
        `max_overlap`-1 further maximal fragments that overlap that
        fragment. The default is `max_overlap`=1, which means that
        fragments that are listed in the output do not overlap"
        (https://www.math.wustl.edu/~sawyer/geneconv/gconvdoc.html). Mirrors
        `select_non_overlapping` in `src/geneconv.rs`; see that function's
        docstring for the black-box verification that established this was
        needed (a flat "keep the top N by score" truncation kept several
        overlapping near-duplicate windows of the same region instead of
        several distinct regions).

        A wrapped (circular) fragment has `start > end`; such a fragment's
        true span is two linear ranges, `[start, total_length]` and
        `[1, end]`, rather than one. `_frag_ranges` normalizes any fragment
        (wrapped or not) to a list of one or two linear ranges so overlap
        can still be tested with simple pairwise range comparisons.
        """
        def frag_ranges(frag):
            if frag["start"] <= frag["end"]:
                return [(frag["start"], frag["end"])]
            # Wrapped fragment: spans from `start` to the end of the
            # alignment, then from its beginning to `end`.
            hi = total_length if total_length is not None else frag["start"]
            return [(frag["start"], hi), (1, frag["end"])]

        def ranges_overlap(ranges_a, ranges_b):
            return any(a_lo <= b_hi and b_lo <= a_hi for a_lo, a_hi in ranges_a for b_lo, b_hi in ranges_b)

        kept = []
        kept_ranges_by_identity = {}
        for frag in fragments:
            frag_rs = frag_ranges(frag)
            identity_ranges = kept_ranges_by_identity.setdefault(frag["pair_idx"], [])
            overlap_count = sum(
                1 for kept_rs in identity_ranges if ranges_overlap(kept_rs, frag_rs)
            )
            if overlap_count < max(1, self.max_overlap):
                kept.append(frag)
                identity_ranges.append(frag_rs)
        return kept

    def parse_output(self, out_path):
        """
        Parse the output of the GENECONV analysis
        :param out_path: Path to the output file
        :return: List of results
        """
        self.raw_results = []

        # Check that the out file exists
        try:
            with open(out_path) as out_handle:
                for line in out_handle:
                    if not line.startswith('#'):
                        line = line.strip()
                        line = line.split()
                        line[2:] = [item for item in line[2:] if all(char.isalnum() or char == '.' for char in item)]
                        seqs = line[1].split(';')  # Sequences, potential recombinant is first
                        rec_name = seqs[0]
                        if len(seqs) == 2:
                            parents = [seqs[1], '-']
                        else:
                            parents = ['-', '-']
                        corr_p_value = line[3]  # Bonferroni Corrected - Karlin-Altschul
                        locations = (int(line[4]), int(line[5]))  # Locations in alignment
                        self.raw_results.append((rec_name, parents, locations, corr_p_value))

        except FileNotFoundError as e:
            print(e)

        return self.raw_results
