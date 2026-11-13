"""Exact official morphology connected components without explicit all-pairs.

All vertices, including already matched nonrepresentatives, remain available as
bridge witnesses. Only identical shape+ordered float64 bytes share storage.
Selection reproduces evolution.create_init_unimals for a supplied RNG state;
it does not perform greedy rejection and it retains official duplicate padding.
"""
from __future__ import annotations

import hashlib
import random
import time
from collections import Counter

import numpy as np

from audit_incremental.dedup import (
    ExactOrientationIndex, FLOAT_GUARD, OFFICIAL_EPS,
    official_predicate, orientation_matrix,
)

ENGINE_VERSION = 'official-exact-cc-all-vertices-ordered-bytes-lsm-v1'


def representative_key(identity):
    """Literal upstream string key, deliberately not a numeric index sort."""
    return '-'.join(str(identity).split('-')[:2])


class OfficialCCEngine:
    """Streaming exact CC engine over the complete ordered candidate sequence.

    The caller owns feature extraction/cache/source hashes. Input order must
    match the official all_pairs sequence. Callbacks may raise to interrupt;
    discard/rebuild the in-memory engine after an interrupted add. Replaying the
    immutable feature cache deterministically restores CCs without MuJoCo work.
    """
    def __init__(self, predicate=None, block_size=512, progress=None,
                 negative_cache_max_pairs=1000000):
        self.predicate = predicate if predicate is not None else official_predicate()
        self.index = ExactOrientationIndex(self.predicate, block_size=block_size)
        self.progress = progress
        self.negative_cache_max_pairs = int(negative_cache_max_pairs)
        if self.negative_cache_max_pairs < 0:
            raise ValueError('negative_cache_max_pairs must be nonnegative')
        self.ids = []
        self._id_set = set()
        self._body_group = []
        self._exact_groups = {}
        self._parent = []
        self._rank = []
        self._minimum = []
        self._last_query_unique_count = []
        self._negative_directions = set()
        self._stats = Counter()
        self._started = time.monotonic()
        self._last_progress = self._started
        self._last_progress_bodies = 0
        self._last_progress_comparisons = 0
        self._failed = False
        self._components_cache = None
        self._notify(force=True)

    def _find(self, group):
        root = group
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[group] != group:
            previous = self._parent[group]
            self._parent[group] = root
            group = previous
        return root

    def _union(self, a, b):
        a, b = self._find(a), self._find(b)
        if a == b: return False
        if self._rank[a] < self._rank[b]: a, b = b, a
        self._parent[b] = a
        if self._rank[a] == self._rank[b]: self._rank[a] += 1
        self._minimum[a] = min(self._minimum[a], self._minimum[b])
        self._stats['bridging_unions'] += 1
        return True

    @property
    def stats(self):
        values = dict(self._stats)
        values.update(
            engine_version=ENGINE_VERSION, bodies=len(self.ids),
            unique_ordered_orientation_groups=len(self.index),
            exact_byte_clone_bodies=len(self.ids)-len(self.index),
            connected_components=len(self.index)-self._stats['bridging_unions'] if len(self.ids)>1 else 0,
            false_direction_cache_size=len(self._negative_directions),
            false_direction_cache_limit=self.negative_cache_max_pairs,
            threshold=OFFICIAL_EPS, float_guard=FLOAT_GUARD,
            query_radius=self.index.radius,
            wall_seconds=time.monotonic()-self._started,
            state='interrupted_rebuild_required' if self._failed else 'valid',
        )
        return values

    def _notify(self, force=False):
        if self.progress is None: return
        now = time.monotonic()
        comparisons = self._stats['official_comparisons'] + self._stats['clone_comparisons']
        if force or len(self.ids)-self._last_progress_bodies >= 128 or comparisons-self._last_progress_comparisons >= 4096 or now-self._last_progress >= 2:
            self.progress(self.stats)
            self._last_progress = now
            self._last_progress_bodies = len(self.ids)
            self._last_progress_comparisons = comparisons

    def add(self, body_id, orientations):
        """Include every original candidate, returning its current component."""
        if self._failed:
            raise RuntimeError('Interrupted engine must be rebuilt from the immutable feature cache')
        try:
            return self._add(body_id, orientations)
        except BaseException:
            self._failed = True
            raise

    def _add(self, body_id, orientations):
        identity = str(body_id)
        if identity in self._id_set:
            raise ValueError('Repeated original body ID: '+identity)
        matrix = orientation_matrix(orientations)
        key = (len(matrix), matrix.tobytes(order='C'))
        group = self._exact_groups.get(key)
        clone = group is not None
        if clone:
            # Identical original argument arrays have identical cdist matrices
            # against all third parties; their mutual assignment costs zero.
            self._stats['clone_comparisons'] += 1
            if not bool(self.predicate(self.index.metrics[group], matrix)):
                raise ValueError('Predicate contradicts exact ordered-array equality')
        else:
            group = len(self.index)
            self._parent.append(group)
            self._rank.append(0)
            self._minimum.append(len(self.ids))
            self._last_query_unique_count.append(-1)
            self.index.add(identity, matrix)
            self._exact_groups[key] = group
        self.ids.append(identity)
        self._id_set.add(identity)
        self._body_group.append(group)
        self._components_cache = None
        unique_count = len(self.index)
        if self._last_query_unique_count[group] == unique_count:
            # No previously unseen orientation group can have appeared since
            # this argument direction was already checked; UF only merges.
            self._stats['clone_queries_skipped_no_new_vertices'] += 1
            self._notify()
            return self._minimum[self._find(group)]
        candidates = self.index._candidate_indices(matrix)
        self._stats['candidate_vertex_pairs'] += len(candidates)
        self._stats['max_candidate_vertices_per_query'] = max(
            self._stats['max_candidate_vertices_per_query'], len(candidates))
        for previous in candidates:
            if self._find(previous) == self._find(group):
                self._stats['already_connected_pairs_skipped'] += 1
                continue
            # Ordered pair encodes the actual earlier -> later argument order.
            # Repeated copies can expose both directions even if first copies
            # appeared in only one order; retain this microscopic distinction.
            direction = (previous, group)
            if direction in self._negative_directions:
                self._stats['cached_false_directions_skipped'] += 1
                continue
            self._stats['official_comparisons'] += 1
            if bool(self.predicate(self.index.metrics[previous], matrix)):
                self._union(previous, group)
            elif len(self._negative_directions) < self.negative_cache_max_pairs:
                self._negative_directions.add(direction)
            self._notify()
        self._last_query_unique_count[group] = unique_count
        self._notify()
        return self._minimum[self._find(group)]

    def component_labels(self):
        """Earliest original input index per body, in original input order.

        Upstream create_graph has no nodes for an empty/singleton all_pairs
        list. For that literal edge case labels are -1 and components is empty.
        The production N=1,000,000 case includes every original node.
        """
        if self._failed:
            raise RuntimeError('Interrupted engine has incomplete connectivity')
        if len(self.ids) <= 1:
            return np.full(len(self.ids), -1, dtype=np.int64)
        return np.fromiter((self._minimum[self._find(g)] for g in self._body_group),
                           dtype=np.int64, count=len(self.ids))

    def components(self):
        if self._failed:
            raise RuntimeError('Interrupted engine has incomplete connectivity')
        if len(self.ids) <= 1: return []
        if self._components_cache is None:
            groups = {}
            for identity, group in zip(self.ids, self._body_group):
                root = self._minimum[self._find(group)]
                groups.setdefault(root, []).append(identity)
            # Dict insertion order follows the original first node of each CC,
            # matching nx.connected_components on upstream's ordered graph.
            self._components_cache = list(groups.values())
        return [list(group) for group in self._components_cache]

    def select(self, target=500000, rng=None):
        """Literal official representatives/shuffle/padding for the same RNG.

        Returned selected_ids follow original candidate order; selected_order
        records the corresponding shuffled selection order. No input is deleted.
        If within-component first-two-segment string keys collide, the original
        set-iteration tie is not portable: fail rather than silently invent one.
        """
        target = int(target)
        if target < 0: raise ValueError('target must be nonnegative')
        rng = random if rng is None else rng
        if not hasattr(rng,'shuffle'): raise TypeError('rng must provide shuffle')
        state_before = rng.getstate() if hasattr(rng,'getstate') else None
        components = self.components()
        representatives = []
        to_remove = []
        for component in components:
            if len(component) == 1:
                representatives.extend(component)
                continue
            keys = [representative_key(identity) for identity in component]
            if len(keys) != len(set(keys)):
                raise ValueError('Official representative string-key tie requires a literal graph/set-order replay; refusing an invented tie-break')
            ordered = sorted(component,key=representative_key)
            representatives.append(ordered[0])
            to_remove.extend(ordered[1:])
        keep_worklist = list(representatives)
        padding_count = target-len(components)
        if padding_count > 0:
            rng.shuffle(to_remove)
            padding_ids = to_remove[:padding_count]
            selected_order = keep_worklist+padding_ids
            removed_ids = to_remove[padding_count:]
        else:
            rng.shuffle(keep_worklist)
            padding_ids = []
            selected_order = keep_worklist[:target]
            removed_ids = to_remove+keep_worklist[target:]
        removed = set(removed_ids)
        selected_ids = [identity for identity in self.ids if identity not in removed]
        state_after = rng.getstate() if hasattr(rng,'getstate') else None
        self._notify(force=True)
        return {
            'target':target,'input_bodies':len(self.ids),'component_count':len(components),
            'representatives':representatives,'padding_count':padding_count,
            'padding_ids':padding_ids,'selected_ids':selected_ids,
            'selected_order':selected_order,'removed_ids':removed_ids,
            'official_keep_worklist':keep_worklist,'selected_count':len(selected_ids),
            'target_achieved':len(selected_ids)==target,
            'padding_may_contain_same_component_bodies':padding_count>0,
            'rng_state_before_sha256':hashlib.sha256(repr(state_before).encode()).hexdigest(),
            'rng_state_after_sha256':hashlib.sha256(repr(state_after).encode()).hexdigest(),
            'engine_version':ENGINE_VERSION,'stats':self.stats,
        }


def build_components(ordered_records, predicate=None, progress=None, block_size=512,
                     negative_cache_max_pairs=1000000):
    engine = OfficialCCEngine(predicate=predicate, progress=progress,
                              block_size=block_size,
                              negative_cache_max_pairs=negative_cache_max_pairs)
    for identity, orientations in ordered_records:
        engine.add(identity, orientations)
    engine._notify(force=True)
    return engine
