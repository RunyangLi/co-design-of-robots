"""Preserved-input implementation of the official full-graph selection strategy.

The upstream geometry reader and pair predicate are imported unchanged. Every
candidate participates in the connected-component graph; no greedy admission
rule is used. Only the storage/search implementation and raw-file retention
differ from the upstream script.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import signal
import sqlite3
import threading
import time
import traceback

import numpy as np

from audit_incremental.collect import ROOT, atomic_json, sha

STOP = False
ORIENTATION_READER = None


def initialize_orientation_worker(raw_root):
    global ORIENTATION_READER
    from audit_incremental import generation
    generation.setup_worker(raw_root, population=500000, min_limbs=4,
                            max_limbs=10, rng_seed=3429)
    ORIENTATION_READER = generation.OFFICIAL_ORIENTATIONS


def orientation_worker(job):
    ordinal, identity, xml_path, expected_hash = job
    if sha(xml_path) != expected_hash:
        raise RuntimeError('Candidate XML changed: ' + xml_path)
    returned_id, orientations = ORIENTATION_READER(xml_path)
    assert returned_id == identity
    matrix = np.asarray(orientations, dtype=np.float64, order='C')
    assert matrix.ndim == 2 and matrix.shape[1] == 9 and len(matrix) > 0
    assert np.isfinite(matrix).all()
    return ordinal, identity, expected_hash, len(matrix), matrix.tobytes()


def candidate_key(row):
    # Upstream constructs unimal_ids in numeric idx order before starmap.
    pieces = row['body_id'].split('-')
    return int(pieces[0]), int(pieces[1])


def bounded_pool_shutdown(pool):
    # Signal only processes created by this pool, never another experiment.
    # Close first: killing live workers in a RUN pool would make its handler
    # replace them and could deadlock its queue finalizer during garbage collect.
    pool.close()
    waiter = threading.Thread(target=pool.join, daemon=True)
    waiter.start()
    waiter.join(timeout=10)
    if not waiter.is_alive():
        return
    # CLOSE can still maintain workers while pending results remain. Disable
    # every handler before terminating workers, including on an error/stop.
    from multiprocessing.pool import TERMINATE
    pool._state = TERMINATE
    for name in ('_worker_handler', '_task_handler', '_result_handler'):
        getattr(pool, name)._state = TERMINATE
    children = list(getattr(pool, '_pool', []))
    for process in children:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + 5
    for process in children:
        process.join(timeout=max(0, deadline-time.monotonic()))
    for process in children:
        if process.is_alive():
            process.kill()
    for process in children:
        process.join(timeout=2)
    # A stopped worker may hold a multiprocessing queue lock. Its finalizer
    # must not block the parent after all our workers have been reaped.
    pool._terminate.cancel()


class OfficialFilter:
    def __init__(self, args):
        self.args = args
        self.state = Path(args.state_root).resolve()
        self.state.mkdir(parents=True, exist_ok=True)
        self.lock = (self.state/'selection.lock').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.collection = Path(args.collection_state).resolve()
        self.complete = json.loads((self.collection/'collection_complete.json').read_text())
        assert self.complete['completed']
        assert self.complete['all_xml_pkl_pt_hashes_verified']
        assert self.complete['collected_candidates'] == args.expected_candidates
        assert self.complete['target_candidates'] == args.expected_candidates
        manifest = Path(self.complete['manifest'])
        assert sha(manifest) == self.complete['manifest_sha256']
        with manifest.open() as handle:
            self.entries = [json.loads(line) for line in handle]
        assert len(self.entries) == self.complete['collected_candidates']
        assert len(self.entries) >= args.target_selected > 0
        self.entries.sort(key=candidate_key)
        keys = [candidate_key(row) for row in self.entries]
        assert len(set(keys)) == len(keys), 'Ambiguous upstream ID sort keys'
        self.lookup = {row['body_id']: i for i, row in enumerate(self.entries)}
        assert len(self.lookup) == len(self.entries)
        source = ROOT/'derl/derl/utils/similarity.py'
        configuration = dict(manifest_sha256=self.complete['manifest_sha256'],
                             candidate_count=len(self.entries), target_selected=args.target_selected,
                             official_similarity_sha256=sha(source),
                             official_cc_sha256=sha(ROOT/'audit_incremental/official_cc.py'),
                             filter_implementation_sha256=sha(Path(__file__)),
                             support_sources={name:sha(ROOT/'audit_incremental'/name)
                                              for name in ('dedup.py','generation.py')},
                             candidate_order='numeric NODE_ID and generation index',
                             selection='official_orientation_connected_components_with_padding')
        config_path = self.state/'configuration.json'
        if config_path.exists():
            assert json.loads(config_path.read_text()) == configuration
        else:
            atomic_json(config_path, configuration)
        self.configuration = configuration
        self.db = sqlite3.connect(str(self.state/'orientations.sqlite3'), timeout=60)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('''CREATE TABLE IF NOT EXISTS features(
          ordinal INTEGER PRIMARY KEY, body_id TEXT UNIQUE NOT NULL,
          xml_sha256 TEXT NOT NULL, nlimbs INTEGER NOT NULL,
          orientations BLOB NOT NULL, source TEXT NOT NULL)''')
        self.db.commit()
        self.started = time.time()
        self.last_progress = 0

    def health(self):
        if STOP:
            raise InterruptedError('Selection interrupted; raw candidates and feature cache preserved')
        if shutil.disk_usage(self.state).free < self.args.min_free_gb*1024**3:
            raise InterruptedError('Disk reserve reached; all raw files preserved')

    def progress(self, phase, **extra):
        self.health()
        value = dict(status='filtering', phase=phase, candidate_count=len(self.entries),
                     target_selected=self.args.target_selected, policy=self.configuration['selection'],
                     updated_unix=time.time(), current_run_seconds=time.time()-self.started,
                     runtime_cap_hours=None, raw_files_preserved=True, **extra)
        atomic_json(self.state/'progress.json', value)
        if self.args.progress_path:
            atomic_json(self.args.progress_path, value)
        self.last_progress = time.time()
        print(json.dumps(value), flush=True)

    def legacy_cache(self):
        path = Path(self.args.legacy_ledger)
        if not path.is_file():
            return 0
        legacy = sqlite3.connect('file:'+str(path.resolve())+'?mode=ro', uri=True)
        reused = 0
        try:
            source_row = legacy.execute("SELECT value FROM meta WHERE key='configuration'").fetchone()
            if source_row is None:
                return 0
            prior_source = json.loads(source_row[0]).get('official_sources', {}).get('derl/derl/utils/similarity.py')
            if prior_source != self.configuration['official_similarity_sha256']:
                return 0
            for identity, xml_hash, nlimbs, blob in legacy.execute(
                    'SELECT body_id,xml_hash,nlimbs,orientations FROM candidates WHERE orientations IS NOT NULL'):
                ordinal = self.lookup.get(identity)
                if ordinal is None:
                    continue
                row = self.entries[ordinal]
                if row['xml_sha256'] != xml_hash:
                    continue
                self.health()
                assert sha(row['xml_path']) == xml_hash, 'Cached orientation source XML changed'
                matrix = np.frombuffer(blob, dtype=np.float64).reshape(int(nlimbs), 9)
                assert np.isfinite(matrix).all()
                changed = self.db.execute('''INSERT OR IGNORE INTO features
                  VALUES(?,?,?,?,?,?)''', (ordinal, identity, xml_hash, nlimbs, blob,
                                          'historical_official_reader_same_XML_hash')).rowcount
                reused += changed
            self.db.commit()
        finally:
            legacy.close()
        return reused

    def extract(self):
        reused = self.legacy_cache()
        known = set()
        for ordinal, identity, xml_hash in self.db.execute('SELECT ordinal,body_id,xml_sha256 FROM features'):
            row = self.entries[ordinal]
            assert row['body_id'] == identity and row['xml_sha256'] == xml_hash
            known.add(ordinal)
        completed = len(known)
        self.progress('extracting_official_orientations', features_completed=completed,
                      historical_features_reused=reused)
        if completed == len(self.entries):
            return
        def jobs():
            for ordinal, row in enumerate(self.entries):
                if ordinal not in known:
                    yield ordinal, row['body_id'], row['xml_path'], row['xml_sha256']
        source = iter(jobs())
        raw_root = Path(self.entries[0]['xml_path']).parent.parent
        pool = mp.get_context('spawn').Pool(self.args.workers,
                    initializer=initialize_orientation_worker, initargs=(str(raw_root),))
        pending = []
        exhausted = False
        try:
            while pending or not exhausted:
                self.health()
                while not exhausted and len(pending) < self.args.workers*2:
                    try:
                        job = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    pending.append(pool.apply_async(orientation_worker, (job,)))
                ready = [future for future in pending if future.ready()]
                if not ready:
                    time.sleep(.1)
                for future in ready:
                    ordinal, identity, xml_hash, nlimbs, blob = future.get()
                    pending.remove(future)
                    self.db.execute('INSERT INTO features VALUES(?,?,?,?,?,?)',
                         (ordinal, identity, xml_hash, nlimbs, blob, 'official_geom_orientations_from_xml'))
                    completed += 1
                if completed % 1000 < len(ready) or time.time()-self.last_progress > 10:
                    self.db.commit()
                    self.progress('extracting_official_orientations', features_completed=completed)
            self.db.commit()
        finally:
            self.db.commit()
            bounded_pool_shutdown(pool)
        assert self.db.execute('SELECT COUNT(*) FROM features').fetchone()[0] == len(self.entries)

    def select(self):
        from audit_incremental.generation import _load_official
        _load_official()
        from derl.utils.similarity import is_same_morphology
        from audit_incremental.official_cc import OfficialCCEngine
        def report(value):
            self.health()
            if time.time()-self.last_progress > 10:
                self.progress('building_exact_connected_components', engine=value)
        engine = OfficialCCEngine(predicate=is_same_morphology, progress=report)
        self.progress('building_exact_connected_components', processed_candidates=0)
        for ordinal, identity, nlimbs, blob in self.db.execute(
                'SELECT ordinal,body_id,nlimbs,orientations FROM features ORDER BY ordinal'):
            self.health()
            assert self.entries[ordinal]['body_id'] == identity
            engine.add(identity, np.frombuffer(blob, dtype=np.float64).reshape(nlimbs, 9))
        assert len(engine.ids) == len(self.entries)
        # Match the upstream unseeded parent random.shuffle semantics, while
        # recording its exact state so this selection can be replayed.
        state_path = self.state/'selection_rng_state_before.json'
        def tuples(value):
            return tuple(tuples(v) for v in value) if isinstance(value, list) else value
        if state_path.exists():
            random.setstate(tuples(json.loads(state_path.read_text())))
        else:
            atomic_json(state_path, random.getstate())
        result = engine.select(target=self.args.target_selected, rng=random)
        atomic_json(self.state/'selection_rng_state_after.json', random.getstate())
        selected = result['selected_ids']
        assert len(selected) == self.args.target_selected and len(set(selected)) == len(selected)
        labels = engine.component_labels()
        membership = self.state/'component_membership.jsonl'
        with membership.open('w') as handle:
            for i, row in enumerate(self.entries):
                handle.write(json.dumps(dict(body_id=row['body_id'], component_root_id=engine.ids[int(labels[i])]))+'\n')
        manifest = self.state/'selected_manifest.jsonl'
        temporary = manifest.with_suffix('.jsonl.tmp')
        digest = hashlib.sha256()
        with temporary.open('w') as handle:
            for identity in selected:
                self.health()
                row = self.entries[self.lookup[identity]]
                for key, hkey in [('xml_path','xml_sha256'),('pkl_path','pkl_sha256'),('vector_path','vector_sha256')]:
                    assert sha(row[key]) == row[hkey], 'Selection source changed: '+row[key]
                line = json.dumps(row, sort_keys=True)+'\n'
                handle.write(line)
                digest.update(line.encode())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(manifest))
        summary = {key:value for key,value in result.items()
                   if key not in ('selected_ids','removed_ids','representatives',
                                  'padding_ids','selected_order','official_keep_worklist')}
        atomic_json(self.state/'selection_summary.json', summary)
        complete = dict(completed=True, screening_status='official_cc_completed',
                        dataset_kind='official_orientation_cc_with_padding',
                        source_candidate_count=len(self.entries), selected_count=len(selected),
                        component_count=len(result['representatives']),
                        padding_count=result['padding_count'], manifest=str(manifest),
                        padding_added=max(0,result['padding_count']),
                        manifest_sha256=digest.hexdigest(),
                        source_manifest_sha256=self.complete['manifest_sha256'],
                        selection_summary=str(self.state/'selection_summary.json'),
                        all_selected_xml_pkl_pt_hashes_verified=True,
                        official_similarity_sha256=self.configuration['official_similarity_sha256'],
                        official_cc_sha256=self.configuration['official_cc_sha256'],
                        filter_implementation_sha256=self.configuration['filter_implementation_sha256'],
                        support_sources=self.configuration['support_sources'],
                        raw_files_preserved=True, completed_unix=time.time(),
                        note='Official graph components plus padding; not pairwise-distinct or behavior-certified')
        atomic_json(self.state/'selection_complete.json', complete)
        self.progress('selection_completed', selected_count=len(selected),
                      component_count=complete['component_count'], padding_count=complete['padding_count'])

    def run(self):
        try:
            marker = self.state/'selection_complete.json'
            if marker.exists():
                complete = json.loads(marker.read_text())
                assert complete['source_manifest_sha256'] == self.complete['manifest_sha256']
                assert complete['selected_count'] == self.args.target_selected
                assert sha(complete['manifest']) == complete['manifest_sha256']
                print(json.dumps(complete), flush=True)
                return
            self.extract()
            self.select()
        except BaseException as error:
            # This record must also be writable after a stop/disk condition.
            atomic_json(self.state/'stopped.json', dict(error=str(error),
                        traceback=traceback.format_exc(), unix=time.time(), raw_files_preserved=True))
            raise
        finally:
            self.db.commit()
            self.db.close()


def main():
    global STOP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection-state', default=str(ROOT/'audit_incremental/collection_state_1m'))
    parser.add_argument('--state-root', default=str(ROOT/'audit_incremental/official_1m_state'))
    parser.add_argument('--target-selected', type=int, default=500000)
    parser.add_argument('--expected-candidates', type=int, default=1000000)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--min-free-gb', type=float, default=20)
    parser.add_argument('--legacy-ledger', default=str(ROOT/'audit_incremental/state/ledger.sqlite3'))
    parser.add_argument('--progress-path', default=str(ROOT/'run_logs/official_filter_progress.json'))
    args = parser.parse_args()
    def stop(signum, frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    OfficialFilter(args).run()


if __name__ == '__main__':
    main()
