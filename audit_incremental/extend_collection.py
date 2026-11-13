"""Extend an immutable completed collection into a new independent ledger.

Only SQLite state is copied; the existing XML/PKL/PT are referenced unchanged.
No source ledger, completed manifest, completion marker or archive is replaced.
This module never screens or packs data.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time
from audit_incremental.collect import ROOT,POLICY,atomic_json,sha


def readonly(path):
    connection=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True,timeout=60)
    connection.execute('PRAGMA query_only=ON')
    return connection


def value(connection,key):
    row=connection.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone()
    return json.loads(row[0]) if row else None


def put(connection,key,obj):
    connection.execute('INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)',(key,json.dumps(obj)))


def prepare_extension(source_state,target_state,target_candidates,min_free_gb=20):
    source_state=Path(source_state).resolve();target_state=Path(target_state).resolve()
    if source_state==target_state or source_state in target_state.parents:
        raise ValueError('Extension requires a separate state directory outside the original state')
    source_db=source_state/'collection.sqlite3'
    source_marker=source_state/'collection_complete.json'
    if not source_db.is_file() or not source_marker.is_file():
        raise ValueError('Source must be a completed collection with its original ledger and marker')
    marker=json.loads(source_marker.read_text())
    if not marker.get('completed') or marker.get('policy')!=POLICY:
        raise ValueError('Source completion policy differs from an unscreened compatible-body collection')
    source_count=int(marker['collected_candidates'])
    if target_candidates<=source_count:
        raise ValueError('New target must be larger than the completed source count')
    # Shared lock prevents seeding from a concurrently running source collector.
    # Opening the existing file read-only does not change the original state.
    source_lock=(source_state/'collection.lock').open('rb')
    fcntl.flock(source_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
    target_state.mkdir(parents=True,exist_ok=True)
    with (target_state/'collection.lock').open('a') as target_lock:
        fcntl.flock(target_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        target_db=target_state/'collection.sqlite3'
        seed_path=target_state/'extension_seed.json'
        marker_hash=sha(source_marker)
        if target_db.exists():
            # Resume a prior extension; never overwrite its growing ledger.
            with readonly(target_db) as destination:
                seed=value(destination,'extension_seed')
                count=destination.execute("SELECT COUNT(*) FROM bodies WHERE status='collected'").fetchone()[0]
                current_target=value(destination,'target_candidates')
            if not seed or seed.get('source_state')!=str(source_state) or seed.get('source_completion_sha256')!=marker_hash:
                raise RuntimeError('Existing destination is not the requested extension; refusing replacement')
            if int(current_target)!=target_candidates or not source_count<=count<=target_candidates:
                raise RuntimeError('Destination target or collected count is inconsistent')
            if seed_path.exists() and json.loads(seed_path.read_text())!=seed:
                raise RuntimeError('Destination extension provenance differs from ledger metadata')
            if not seed_path.exists():atomic_json(seed_path,seed)
            source_lock.close()
            return seed
        if seed_path.exists():
            raise RuntimeError('Destination has provenance but no ledger; inspect it rather than reseeding silently')
        if shutil.disk_usage(target_state).free<source_db.stat().st_size+min_free_gb*1024**3:
            raise RuntimeError('Insufficient disk reserve to copy the ledger safely')
        manifest=Path(marker['manifest']).resolve()
        if not manifest.is_file() or sha(manifest)!=marker['manifest_sha256']:
            raise RuntimeError('Original source manifest is missing or changed')
        temporary=target_state/'collection.sqlite3.seed.tmp'
        if temporary.exists():
            raise RuntimeError('Prior interrupted backup exists; preserve it and choose another destination or inspect recovery')
        started=time.time()
        source=readonly(source_db)
        try:
            source.execute('BEGIN')
            actual=source.execute("SELECT COUNT(*) FROM bodies WHERE status='collected'").fetchone()[0]
            configuration=value(source,'configuration')
            if actual!=source_count or configuration.get('policy')!=POLICY:
                raise RuntimeError('Source ledger count/configuration differs from completion proof')
            seed=dict(version=1,source_state=str(source_state),source_database=str(source_db),
                      source_collected_candidates=source_count,target_candidates=target_candidates,
                      source_completion_sha256=marker_hash,source_manifest=str(manifest),
                      source_manifest_sha256=marker['manifest_sha256'],source_configuration=configuration,
                      source_started_unix=value(source,'started_unix'),created_unix=time.time(),
                      data_reuse='Existing raw XML/PKL/PT paths and hashes copied in SQLite; no bodies regenerated',
                      original_source_state_modified=False,screening_status='deferred',auto_pack=False)
            destination=sqlite3.connect(str(temporary),timeout=60)
            try:
                last=[0.0]
                def backup_progress(status,remaining,total):
                    if shutil.disk_usage(target_state).free<min_free_gb*1024**3:
                        raise RuntimeError('Disk reserve reached during ledger backup; partial copy preserved')
                    if time.time()-last[0]>1:
                        atomic_json(target_state/'preparation_progress.json',dict(status='copying_ledger',
                            copied_pages=total-remaining,total_pages=total,source_collected_candidates=source_count,
                            target_candidates=target_candidates,started_unix=started,updated_unix=time.time()))
                        last[0]=time.time()
                source.backup(destination,pages=4096,progress=backup_progress,sleep=.05)
                if destination.execute('PRAGMA quick_check').fetchall()!=[('ok',)]:
                    raise RuntimeError('Seeded ledger failed SQLite integrity check')
                copied=destination.execute("SELECT COUNT(*) FROM bodies WHERE status='collected'").fetchone()[0]
                if copied!=source_count:raise RuntimeError('Backup body count differs')
                destination.execute('PRAGMA journal_mode=DELETE')
                put(destination,'extension_seed',seed)
                put(destination,'target_candidates',target_candidates)
                put(destination,'started_unix',seed['created_unix'])
                destination.commit()
            finally:destination.close()
        finally:source.close();source_lock.close()
        with temporary.open('rb') as handle:os.fsync(handle.fileno())
        if target_db.exists():raise RuntimeError('Destination ledger appeared during preparation; refusing replacement')
        os.replace(str(temporary),str(target_db))
        atomic_json(seed_path,seed)
        atomic_json(target_state/'preparation_progress.json',dict(status='prepared',
                    source_collected_candidates=source_count,target_candidates=target_candidates,
                    preparation_seconds=time.time()-started,extension_seed=str(seed_path)))
        return seed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-state',default=str(ROOT/'audit_incremental/collection_state'))
    parser.add_argument('--state-root',default=str(ROOT/'audit_incremental/collection_state_1m'))
    parser.add_argument('--target-candidates',type=int,default=1000000)
    parser.add_argument('--progress-path',default=str(ROOT/'run_logs/collection_1m_progress.json'))
    parser.add_argument('--workers',type=int,default=32)
    parser.add_argument('--min-free-gb',type=float,default=20)
    parser.add_argument('--run',action='store_true',help='After safe preparation, exec the collection controller')
    parser.add_argument('--no-generation',action='store_true',help='Forward existing-only mode for isolated tests')
    args=parser.parse_args()
    seed=prepare_extension(args.source_state,args.state_root,args.target_candidates,args.min_free_gb)
    print(json.dumps(seed,ensure_ascii=False),flush=True)
    if args.run:
        cmd=[sys.executable,'-m','audit_incremental.collect','--raw-root',seed['source_configuration']['raw_root'],
             '--state-root',str(Path(args.state_root).resolve()),'--target-candidates',str(args.target_candidates),
             '--workers',str(args.workers),'--progress-path',str(Path(args.progress_path).resolve()),
             '--min-free-gb',str(args.min_free_gb),'--seed',str(seed['source_configuration']['seed'])]
        if args.no_generation:cmd.append('--no-generation')
        os.chdir(str(ROOT));os.execv(sys.executable,cmd)

if __name__=='__main__':main()
