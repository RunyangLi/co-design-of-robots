"""Conservative, exact-predicate index for official geom-orientation deduplication.

The index only excludes mathematically impossible matches. Every duplicate
witness is verified by the UNCHANGED upstream is_same_morphology predicate.
It never substitutes XML hashes, rounded orientations, clustering, or topology.

Semantics are greedy pairwise distinct retained bodies in candidate order. This
is intentionally different from the upstream all-candidate connected-component
selection and duplicate padding, as required by the incremental request.
"""
from __future__ import annotations

import hashlib
import inspect
import time
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

INDEX_VERSION = "official-orientation-sorted-coordinate-l2-lsm-v1"
OFFICIAL_EPS = 0.2
FLOAT_GUARD = 1e-8
MAX_PROVEN_ROWS = 64
MAX_PROVEN_ABS = 2.0


def official_predicate():
    """Resolve the exact upstream function; its MuJoCo imports need normal env."""
    from derl.utils.similarity import is_same_morphology
    return is_same_morphology


def orientation_matrix(value):
    """Preserve every original float and row order for the official comparison."""
    matrix = np.array(value, dtype=np.float64, order="C", copy=True)
    if matrix.ndim != 2 or matrix.shape[1] != 9 or matrix.shape[0] == 0:
        raise ValueError("Expected a nonempty [num_limb_geoms,9] orientation matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite orientation entries must be handled as invalid input")
    matrix.setflags(write=False)
    return matrix


def descriptor(matrix):
    """Sort each coordinate independently, not the orientation rows as units.

    For any row permutation pi, one-dimensional optimal squared matching gives
      ||sort_coord(A)-sort_coord(B)||_F^2
        <= sum_i ||A_i-B_pi(i)||_2^2
        <= (sum_i ||A_i-B_pi(i)||_2)^2.
    A true official match has a particular computed assignment costing <0.2,
    so the descriptor distance is <0.2 in exact arithmetic. A positive float64
    guard expands, rather than contracts, the queried set.
    """
    return np.sort(matrix, axis=0).reshape(-1)


def _bounded(matrix):
    return len(matrix) <= MAX_PROVEN_ROWS and float(np.abs(matrix).max()) <= MAX_PROVEN_ABS


class _Block:
    __slots__ = ("indices", "features", "tree")

    def __init__(self, indices, features):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.features = np.ascontiguousarray(features, dtype=np.float64)
        self.tree = cKDTree(self.features, leafsize=16, compact_nodes=True,
                            balanced_tree=True, copy_data=False)


class _Group:
    __slots__ = ("width", "tail_capacity", "tail_features", "tail_indices", "tail_count", "levels", "fallback")

    def __init__(self, width, tail_capacity):
        self.width = width
        self.tail_capacity = tail_capacity
        self.tail_features = np.empty((tail_capacity, width), dtype=np.float64)
        self.tail_indices = np.empty(tail_capacity, dtype=np.int64)
        self.tail_count = 0
        self.levels = []
        # Out-of-bounds finite data use full comparisons, never unsafe pruning.
        self.fallback = []


class ExactOrientationIndex:
    """Deterministic streaming index; immutable power-of-two blocks plus tail.

    Public interface: find_duplicate(body_id, orientations) -> prior_id|None;
    add(body_id, orientations); duplicates_or_accept(body_id, orientations).
    `add` assumes the caller already applied find_duplicate, allowing replay of
    an accepted SQLite journal without repeated scientific decisions. The
    combined method does that admission check itself. No random state is used.
    """
    def __init__(self, predicate=None, block_size=512, eps=OFFICIAL_EPS,
                 float_guard=FLOAT_GUARD):
        if float(eps) != OFFICIAL_EPS:
            raise ValueError("Official orientation threshold is fixed at 0.2")
        if not np.isfinite(float(float_guard)) or float(float_guard) < FLOAT_GUARD:
            raise ValueError("Float guard cannot be smaller than validated 1e-8")
        if int(block_size) < 1:
            raise ValueError("block_size must be positive")
        self.predicate = predicate if predicate is not None else official_predicate()
        self.block_size = int(block_size)
        self.eps = float(eps)
        self.float_guard = float(float_guard)
        self.radius = float(np.nextafter(self.eps + self.float_guard, np.inf))
        self.ids = []
        self.metrics = []
        self.id_set = set()
        self.groups = {}
        self._stats = Counter()

    def __len__(self):
        return len(self.ids)

    @property
    def stats(self):
        values = dict(self._stats)
        values.update(accepted=len(self.ids), version=INDEX_VERSION,
                      block_size=self.block_size, threshold=self.eps,
                      float_guard=self.float_guard, query_radius=self.radius,
                      groups={str(k): {"trees": sum(b is not None for b in g.levels),
                                       "tree_rows": sum(len(b.indices) for b in g.levels if b is not None),
                                       "tail": g.tail_count, "fallback": len(g.fallback)}
                              for k,g in self.groups.items()})
        return values

    def _candidate_indices(self, matrix):
        group = self.groups.get(len(matrix))
        if group is None:
            return []
        if not _bounded(matrix):
            # Same-count equality remains a necessary condition even here.
            candidates = []
            for block in group.levels:
                if block is not None: candidates.extend(block.indices.tolist())
            candidates.extend(group.tail_indices[:group.tail_count].tolist())
            candidates.extend(group.fallback)
            self._stats["unbounded_full_scans"] += 1
            return sorted(candidates)
        feature = descriptor(matrix)
        candidates = list(group.fallback)
        for block in group.levels:
            if block is None: continue
            local = block.tree.query_ball_point(feature, self.radius, p=2, eps=0)
            candidates.extend(block.indices[local].tolist())
        if group.tail_count:
            difference = group.tail_features[:group.tail_count] - feature
            squared = np.einsum("ij,ij->i", difference, difference, optimize=False)
            local = np.flatnonzero(squared <= self.radius * self.radius)
            candidates.extend(group.tail_indices[local].tolist())
        # Every accepted body occupies exactly one disjoint block/tail/fallback.
        return sorted(candidates)

    def find_duplicate(self, body_id, orientations=None):
        """Return the earliest accepted witness under the exact official rule.

        For convenience, find_duplicate(orientations) also works when no ID is
        needed. Existing IDs are not excluded from the matching search.
        """
        if orientations is None:
            orientations = body_id
        matrix = orientation_matrix(orientations)
        self._stats["queries"] += 1
        candidates = self._candidate_indices(matrix)
        self._stats["candidate_pairs"] += len(candidates)
        self._stats["max_candidates_per_query"] = max(self._stats["max_candidates_per_query"], len(candidates))
        for previous in candidates:
            self._stats["official_comparisons"] += 1
            # This order matches original candidate-order pair enumeration.
            if bool(self.predicate(self.metrics[previous], matrix)):
                self._stats["duplicates"] += 1
                return self.ids[previous]
        return None

    def add(self, body_id, orientations):
        identity = str(body_id)
        if identity in self.id_set:
            raise ValueError("A retained body ID cannot be inserted twice: " + identity)
        matrix = orientation_matrix(orientations)
        idx = len(self.ids)
        self.ids.append(identity)
        self.metrics.append(matrix)
        self.id_set.add(identity)
        group = self.groups.get(len(matrix))
        if group is None:
            group = self.groups[len(matrix)] = _Group(matrix.size, self.block_size)
        if not _bounded(matrix):
            group.fallback.append(idx)
            self._stats["fallback_rows"] += 1
            return idx
        group.tail_features[group.tail_count] = descriptor(matrix)
        group.tail_indices[group.tail_count] = idx
        group.tail_count += 1
        if group.tail_count == group.tail_capacity:
            indices = group.tail_indices.copy()
            features = group.tail_features.copy()
            group.tail_count = 0
            level = 0
            while level < len(group.levels) and group.levels[level] is not None:
                previous = group.levels[level]
                # Blocks contain successive accepted insertions within this n.
                indices = np.concatenate((previous.indices, indices))
                features = np.vstack((previous.features, features))
                group.levels[level] = None
                level += 1
            block = _Block(indices, features)
            self._stats["tree_builds"] += 1
            self._stats["tree_rows_built"] += len(indices)
            if level == len(group.levels): group.levels.append(block)
            else: group.levels[level] = block
        return idx

    def duplicates_or_accept(self, body_id, orientations):
        duplicate = self.find_duplicate(body_id, orientations)
        if duplicate is None:
            self.add(body_id, orientations)
        return duplicate

    def certify(self, progress=None, stop_after_first_duplicate=True):
        """Independently rebuild static indexes and test all possible witnesses.

        This recomputes descriptors from retained original matrices, queries
        every retained row, and verifies all earlier/later candidate pairs using
        the unchanged official predicate. It does not reuse mutable LSM trees.
        Excluded+exact_checked equals all same-count unordered pairs when scan
        completes. Out-of-bound values receive full same-count comparisons.
        """
        started = time.monotonic()
        digest = hashlib.sha256()
        grouped = {}
        for i,(identity,matrix) in enumerate(zip(self.ids,self.metrics)):
            digest.update(identity.encode("utf-8") + b"\0")
            digest.update(np.asarray(matrix.shape,dtype="<i8").tobytes())
            digest.update(matrix.astype("<f8",copy=False).tobytes())
            grouped.setdefault(len(matrix),[]).append(i)
        total_pairs = sum(len(v)*(len(v)-1)//2 for v in grouped.values())
        checked = 0; queried = 0; duplicates = []; complete=True
        input_coverage = len(self.ids) == len(self.metrics) == len(set(self.ids)) and sum(len(v) for v in grouped.values()) == len(self.ids)
        input_shapes_valid = all(m.ndim == 2 and m.shape[1] == 9 and len(m) > 0 and np.isfinite(m).all() for m in self.metrics)
        bounded_count = sum(_bounded(m) for m in self.metrics)
        last_report_queried = 0
        last_report_checked = 0
        last_report_time = started
        def report_progress(force=False):
            nonlocal last_report_queried,last_report_checked,last_report_time
            if progress is None: return
            now = time.monotonic()
            if force or queried-last_report_queried >= 128 or checked-last_report_checked >= 4096 or now-last_report_time >= 2.0:
                progress({"bodies_queried":queried,"exact_pairs_checked":checked,"duplicates":len(duplicates),"wall_seconds":now-started})
                last_report_queried = queried
                last_report_checked = checked
                last_report_time = now
        report_progress(force=True)
        for n, indices in sorted(grouped.items()):
            bounded = [i for i in indices if _bounded(self.metrics[i])]
            unbounded = [i for i in indices if not _bounded(self.metrics[i])]
            static = _Block(bounded, np.stack([descriptor(self.metrics[i]) for i in bounded])) if bounded else None
            for i in indices:
                if _bounded(self.metrics[i]):
                    local = static.tree.query_ball_point(descriptor(self.metrics[i]),self.radius,p=2,eps=0)
                    partners = static.indices[local].tolist() + unbounded
                else:
                    partners = indices
                report_progress()
                for j in sorted(p for p in partners if p > i):
                    checked += 1
                    matches = bool(self.predicate(self.metrics[i], self.metrics[j]))
                    report_progress()
                    if matches:
                        duplicates.append({"earlier_id":self.ids[i],"later_id":self.ids[j]})
                        if stop_after_first_duplicate:
                            complete=False
                            break
                queried += 1
                report_progress()
                if not complete: break
            if not complete: break
        report_progress(force=True)
        try:
            source_path = inspect.getsourcefile(self.predicate)
            source_sha = hashlib.sha256(open(source_path,"rb").read()).hexdigest() if source_path else None
        except (OSError,TypeError): source_path=None; source_sha=None
        import scipy
        return {"passed": complete and not duplicates and input_coverage and input_shapes_valid and queried == len(self.ids) and 0 <= checked <= total_pairs, "complete": complete,
                "retained_bodies":len(self.ids),"total_same_limbcount_pairs":total_pairs,
                "exact_pairs_checked":checked,
                "lower_bound_excluded_pairs":total_pairs-checked if complete else None,
                "partition_check": bool(input_coverage and input_shapes_valid and queried == len(self.ids) and 0 <= checked <= total_pairs and (total_pairs-checked)+checked==total_pairs) if complete else False,
                "identity_and_row_coverage":input_coverage, "input_shapes_finite":input_shapes_valid,
                "bounded_bodies":bounded_count,"unbounded_fallback_bodies":len(self.ids)-bounded_count,
                "bodies_queried":queried,"duplicates":duplicates,
                "retained_identity_and_original_orientation_sha256":digest.hexdigest(),
                "index_version":INDEX_VERSION,"query_radius":self.radius,
                "float_guard":self.float_guard,"official_threshold":self.eps,
                "predicate_source":source_path,"predicate_source_sha256":source_sha,
                "numpy":np.__version__,"scipy":scipy.__version__,
                "wall_seconds":time.monotonic()-started,
                "semantics":"pairwise-distinct greedy accepted representatives; no connected-component merging or padding"}


# A concise alias for callers that already name the metric in their module.
OrientationIndex = ExactOrientationIndex


def validate_fixture(ordered_records, predicate=None, block_size=8):
    """Exhaustive small-fixture verification of pruning and greedy decisions.

    `ordered_records` are (body_id, original_orientation_matrix) pairs from the
    official XML reader. This is a deliberately quadratic VALIDATION only,
    bounded to 2048 records; production uses ExactOrientationIndex instead.
    """
    records = [(str(identity), orientation_matrix(matrix)) for identity,matrix in ordered_records]
    if len(records) > 2048:
        raise ValueError("Exhaustive verification is limited to 2048 fixture records")
    pred = predicate if predicate is not None else official_predicate()
    started = time.monotonic()
    truth = np.zeros((len(records),len(records)),dtype=np.bool_)
    edges = 0; total_pairs = 0
    for j,(_,new) in enumerate(records):
        for i,(_,old) in enumerate(records[:j]):
            total_pairs += 1
            truth[i,j] = bool(pred(old,new))
            edges += int(truth[i,j])
    all_prior = ExactOrientationIndex(pred,block_size=block_size)
    missed=[]; candidate_pairs=0
    for j,(identity,matrix) in enumerate(records):
        candidates = set(all_prior._candidate_indices(matrix))
        candidate_pairs += len(candidates)
        missed.extend((records[i][0],identity) for i in range(j) if truth[i,j] and i not in candidates)
        all_prior.add(identity,matrix)
    expected=[]; accepted_positions=[]
    for j,(_,_) in enumerate(records):
        witness=next((i for i in accepted_positions if truth[i,j]),None)
        expected.append(records[witness][0] if witness is not None else None)
        if witness is None: accepted_positions.append(j)
    greedy=ExactOrientationIndex(pred,block_size=block_size)
    actual=[greedy.duplicates_or_accept(identity,matrix) for identity,matrix in records]
    certificate=greedy.certify()
    raw_digest=hashlib.sha256()
    for identity,matrix in records:
        raw_digest.update(identity.encode()+b"\0"+matrix.astype("<f8",copy=False).tobytes())
    return {"passed": not missed and actual==expected and certificate["passed"],
            "records":len(records),"exhaustive_all_unordered_pairs":total_pairs,
            "original_predicate_true_edges":edges,"index_candidate_pairs":candidate_pairs,
            "missed_true_edges":missed,"greedy_decisions_and_earliest_witnesses_equal":actual==expected,
            "accepted_ids_equal":greedy.ids==[records[i][0] for i in accepted_positions],
            "accepted_count":len(greedy),"fixture_identity_and_orientation_sha256":raw_digest.hexdigest(),
            "index_stats":greedy.stats,"independent_accepted_certificate":certificate,
            "wall_seconds":time.monotonic()-started}
