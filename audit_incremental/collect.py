"""Collect all compatible official bodies; defer morphology screening.

Independent ledger. No orientation/hash deduplication, no archive, no edits to
upstream or the prior orientation ledger. Every original raw file is preserved.
"""
from __future__ import annotations
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import re
import shutil
import signal
import sqlite3
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
POLICY='all_input_compatible_candidates_screening_deferred'
STOP=False
CONVERTER=None
VALIDITY=None


def sha(path):
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as handle:
        json.dump(value,handle,ensure_ascii=False,indent=2)
        handle.flush();os.fsync(handle.fileno())
    os.replace(str(temporary),str(path))


def initialize_worker(raw_root,seed):
    global CONVERTER,VALIDITY
    from audit_incremental.generation import setup_worker
    setup_worker(raw_root,population=500000,min_limbs=4,max_limbs=10,rng_seed=seed)
    import torch
    torch.set_num_threads(1)
    from tools.pkl_2_vec_new import pkl_to_vec
    from tools.util import validity_check
    CONVERTER,VALIDITY=pkl_to_vec,validity_check


def collect_worker(job):
    """Create/reuse one official tensor without deleting or replacing raw data."""
    mode,index,identity,xml_name=job
    try:
        import torch
        from audit_incremental.generation import generate_one,inspect_existing
        result=generate_one(index,identity) if mode=='generate' else inspect_existing(xml_name)
        result.pop('orientations',None)  # Never used for selection or stored as a filter.
        if result.get('status')!='ok':
            result.update(mode=mode,index=index);return result
        xml,pkl=Path(result['xml']),Path(result['pkl'])
        state=pickle.loads(pkl.read_bytes())
        features,mask=CONVERTER(state)
        vector=torch.cat([features,mask],dim=1)
        assert tuple(features.shape)==(11,14) and tuple(mask.shape)==(11,14)
        assert tuple(vector.shape)==(11,28) and torch.isfinite(vector).all().item()
        assert torch.all((mask==0)|(mask==1)).item(),'mask is not binary'
        masked=features.masked_fill(mask==0,0)
        assert VALIDITY(masked,masked[:,-1:])>=4,'incompatible with official latent input'
        directory=xml.parent.parent/'unimal_init_vec';directory.mkdir(parents=True,exist_ok=True)
        destination=directory/(identity+'.pt')
        if destination.exists():
            stored=torch.load(str(destination),map_location='cpu',weights_only=True)
            if stored.dtype!=vector.dtype or not torch.equal(stored,vector):
                raise ValueError('Existing raw vector differs; preserved without overwrite')
        else:
            temporary=directory/(identity+'.pt.tmp.'+str(os.getpid()))
            torch.save(vector,str(temporary))
            with temporary.open('rb') as handle:os.fsync(handle.fileno())
            try:
                os.link(str(temporary),str(destination))
            except FileExistsError:
                stored=torch.load(str(destination),map_location='cpu',weights_only=True)
                if stored.dtype!=vector.dtype or not torch.equal(stored,vector):
                    raise ValueError('Concurrent vector conflict; both raw artifacts preserved')
            # Remove only this process's temporary hard link; bytes remain in .pt.
            temporary.unlink()
        if sha(xml)!=result['xml_sha256'] or sha(pkl)!=result['pkl_sha256']:
            raise ValueError('Raw pair changed during conversion; files preserved')
        result.update(status='collected',mode=mode,index=index,vector_path=str(destination),
                      vector_sha256=sha(destination),vector_shape=[11,28],vector_dtype=str(vector.dtype),
                      input_vector_byte_sha256=hashlib.sha256(vector.contiguous().numpy().tobytes()).hexdigest())
        return result
    except Exception as error:
        return dict(status='error',mode=mode,index=index,body_id=identity,xml=xml_name,
                    error_kind='collection_or_vector_error',error=str(error),traceback=traceback.format_exc())


class CompletedCollection(Exception):
    def __init__(self,record):
        self.record=record
        super().__init__('Collection already completed; immutable outputs retained')


class Collector:
    def __init__(self,args):
        self.args=args;self.raw=Path(args.raw_root).resolve();self.state=Path(args.state_root).resolve()
        self.progress_path=Path(args.progress_path).resolve()
        completed=self.state/'collection_complete.json'
        if completed.exists():
            record=json.loads(completed.read_text())
            if not record.get('completed'):
                raise RuntimeError('Invalid pre-existing completion marker; refusing to overwrite')
            previous_target=int(record.get('target_candidates',record['collected_candidates']))
            if previous_target!=args.target_candidates:
                raise RuntimeError('Completed collection is immutable; use audit_incremental.extend_collection with a NEW state directory')
            raise CompletedCollection(record)
        self.state.mkdir(parents=True,exist_ok=True)
        self.lock=(self.state/'collection.lock').open('a')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.raw.mkdir(parents=True,exist_ok=True)
        for folder in ['xml','unimal_init','unimal_init_vec']:(self.raw/folder).mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(str(self.state/'collection.sqlite3'),timeout=60)
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS bodies(body_id TEXT PRIMARY KEY,status TEXT NOT NULL,
            xml_path TEXT,pkl_path TEXT,vector_path TEXT,xml_sha256 TEXT,pkl_sha256 TEXT,
            vector_sha256 TEXT,input_vector_byte_sha256 TEXT,source TEXT,details TEXT,updated_unix REAL);
          CREATE INDEX IF NOT EXISTS bodies_status ON bodies(status);
          CREATE TABLE IF NOT EXISTS attempts(index_value INTEGER PRIMARY KEY,body_id TEXT UNIQUE,
            status TEXT NOT NULL,started_unix REAL,finished_unix REAL);
          CREATE TABLE IF NOT EXISTS errors(id INTEGER PRIMARY KEY AUTOINCREMENT,body_id TEXT,
            error_kind TEXT,details TEXT,unix REAL);
        ''')
        configuration=dict(raw_root=str(self.raw),policy=POLICY,seed=args.seed,limb_range=[4,10],
                           official_generator='tools.evolution.limb_count_pop_init',screening='deferred')
        previous=self.meta('configuration')
        if previous is not None and previous!=configuration:
            raise RuntimeError('Collection configuration differs from the existing ledger')
        previous_target=self.meta('target_candidates')
        if previous_target is not None and int(previous_target)!=args.target_candidates:
            raise RuntimeError('Target is fixed per collection state; use extend_collection with a NEW state directory')
        self.set_meta('configuration',configuration)
        if self.meta('started_unix') is None:self.set_meta('started_unix',time.time())
        self.set_meta('target_candidates',args.target_candidates);self.db.commit()
        self.known={row[0] for row in self.db.execute("SELECT body_id FROM bodies WHERE status='collected'")}
        self.count=len(self.known)
        if self.count>args.target_candidates:raise ValueError('Existing collection exceeds requested target; nothing will be deleted')
        self.run_started=time.time();self.last_progress=0;self.pool=None
        self.inventory_xml_count=0;self.inventory_pair_count=0
        self.run_source_counts=Counter();self.run_errors=0;self.forced_exit=False

    def meta(self,key):
        row=self.db.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_meta(self,key,value):
        self.db.execute('INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)',(key,json.dumps(value)))

    def health(self):
        if STOP:raise InterruptedError('SIGTERM/SIGINT requested; resume the same collection ledger')
        if shutil.disk_usage(self.raw).free<self.args.min_free_gb*1024**3:
            raise InterruptedError('Disk reserve reached; raw files and ledger preserved')

    def progress(self,status,**extra):
        error_counts=dict(self.db.execute('SELECT error_kind,COUNT(*) FROM errors GROUP BY error_kind'))
        record=dict(status=status,policy=POLICY,policy_all_candidates=True,
                    target_candidates=self.args.target_candidates,collected_candidates=self.count,
                    target_unique=None,orientation_filter_enabled=False,hash_deduplication_enabled=False,
                    screening_status='deferred',raw_root=str(self.raw),state_root=str(self.state),
                    ledger=str(self.state/'collection.sqlite3'),pid=os.getpid(),updated_unix=time.time(),
                    started_unix=self.meta('started_unix'),wall_span_seconds=time.time()-self.meta('started_unix'),
                    current_run_seconds=time.time()-self.run_started,workers=self.args.workers,
                    min_free_gb=self.args.min_free_gb,runtime_cap_hours=None,
                    raw_xml_count_at_start=self.inventory_xml_count,complete_pairs_at_start=self.inventory_pair_count,
                    current_run_sources=dict(self.run_source_counts),error_counts=error_counts,
                    raw_file_retention='all original XML/PKL/PT and incomplete/invalid files preserved',
                    previous_orientation_ledger_modified=False,auto_pack=False,
                    extension_source=self.meta('extension_seed'),
                    reused_seed_candidates=(self.meta('extension_seed') or {}).get('source_collected_candidates',0),**extra)
        atomic_json(self.progress_path,record);atomic_json(self.state/'progress.json',record)
        self.last_progress=time.time();print(json.dumps(record,ensure_ascii=False),flush=True)

    def record(self,result):
        identity=result['body_id'];status=result.get('status')
        if status=='collected':
            self.db.execute('''INSERT OR REPLACE INTO bodies(body_id,status,xml_path,pkl_path,vector_path,
              xml_sha256,pkl_sha256,vector_sha256,input_vector_byte_sha256,source,details,updated_unix)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?)''',(identity,status,result['xml'],result['pkl'],result['vector_path'],
                result['xml_sha256'],result['pkl_sha256'],result['vector_sha256'],result['input_vector_byte_sha256'],
                result['mode'],json.dumps(result,ensure_ascii=False),time.time()))
            if identity not in self.known:self.known.add(identity);self.count+=1
            self.run_source_counts[result['mode']]+=1
        else:
            self.run_errors+=1
            kind=result.get('error_kind','unknown')
            self.db.execute('INSERT INTO errors(body_id,error_kind,details,unix) VALUES(?,?,?,?)',
                            (identity,kind,json.dumps(result,ensure_ascii=False),time.time()))
            if identity not in self.known:
                self.db.execute('''INSERT OR REPLACE INTO bodies(body_id,status,xml_path,pkl_path,source,details,updated_unix)
                  VALUES(?,?,?,?,?,?,?)''',(identity,'error',result.get('xml'),result.get('pkl'),result.get('mode'),json.dumps(result,ensure_ascii=False),time.time()))
        if result.get('mode')=='generate':
            self.db.execute('UPDATE attempts SET status=?,finished_unix=? WHERE body_id=?',
                            (status,time.time(),identity))
        self.db.commit()
        if self.count%100==0 or time.time()-self.last_progress>10:self.progress('collecting')

    def inventory(self):
        paths=sorted((self.raw/'xml').glob('*.xml'),key=lambda path:path.name)
        self.inventory_xml_count=len(paths)
        maximum=int(self.meta('next_index') or 0)-1
        for directory in [self.raw/'xml',self.raw/'unimal_init',self.raw/'.incremental_claims']:
            if not directory.exists():continue
            for path in directory.iterdir():
                match=re.match(r'^0-(\d+)-',path.name)
                if match:maximum=max(maximum,int(match.group(1)))
        self.set_meta('next_index',maximum+1);self.db.commit()
        jobs=[]
        for xml in paths:
            self.health()
            identity=xml.stem;pkl=self.raw/'unimal_init'/(identity+'.pkl')
            if pkl.is_file() and xml.stat().st_size>0 and pkl.stat().st_size>0:
                self.inventory_pair_count+=1
                if identity not in self.known:jobs.append(('existing',-1,identity,str(xml)))
            elif identity not in self.known:
                self.record(dict(status='error',mode='existing',index=-1,body_id=identity,
                                 xml=str(xml),pkl=str(pkl),error_kind='incomplete_pair',
                                 error='Raw XML/PKL pair missing or empty; retained and not counted'))
        return iter(jobs)

    def new_job(self):
        index=int(self.meta('next_index') or 0)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')
        identity='0-{}-inc{}'.format(index,stamp)
        self.set_meta('next_index',index+1)
        self.db.execute('INSERT INTO attempts(index_value,body_id,status,started_unix) VALUES(?,?,?,?)',
                        (index,identity,'scheduled',time.time()))
        self.db.commit()
        return ('generate',index,identity,str(self.raw/'xml'/(identity+'.xml')))

    def complete(self):
        self.health()
        actual=self.db.execute("SELECT COUNT(*) FROM bodies WHERE status='collected'").fetchone()[0]
        assert actual==self.count==self.args.target_candidates
        self.progress('verifying_complete_collection')
        manifest=self.state/'collected_manifest.jsonl';temporary=manifest.with_suffix('.jsonl.tmp')
        digest=hashlib.sha256();checked=0
        fields=['body_id','xml_path','pkl_path','vector_path','xml_sha256','pkl_sha256','vector_sha256','input_vector_byte_sha256']
        with temporary.open('w') as out:
            for row in self.db.execute("SELECT body_id,xml_path,pkl_path,vector_path,xml_sha256,pkl_sha256,vector_sha256,input_vector_byte_sha256 FROM bodies WHERE status='collected' ORDER BY body_id"):
                self.health()
                for path,expected in zip(row[1:4],row[4:7]):
                    if not Path(path).is_file() or sha(path)!=expected:
                        raise RuntimeError('Collection completion hash check failed: '+str(path))
                line=json.dumps(dict(zip(fields,row)),sort_keys=True,ensure_ascii=False)+'\n'
                out.write(line);digest.update(line.encode());checked+=1
                if checked%10000==0:self.progress('verifying_complete_collection',verified_candidates=checked)
            out.flush();os.fsync(out.fileno())
        os.replace(str(temporary),str(manifest))
        assert checked==self.args.target_candidates
        marker=dict(completed=True,policy=POLICY,policy_all_candidates=True,
                    target_candidates=self.args.target_candidates,collected_candidates=checked,
                    orientation_filter_enabled=False,hash_deduplication_enabled=False,screening_status='deferred',
                    manifest=str(manifest),manifest_sha256=digest.hexdigest(),completed_unix=time.time(),
                    all_xml_pkl_pt_hashes_verified=True,vector_compatibility_verified_per_body=True,
                    raw_files_preserved=True,auto_pack=False,
                    note='This is collection completion, not original init_setup_done, distinctness certification, training, or behavior evaluation')
        atomic_json(self.state/'collection_complete.json',marker)
        self.progress('completed',completion_marker=str(self.state/'collection_complete.json'))

    def shutdown_pool(self,graceful=False):
        """Bound shutdown of only this controller's pool, never unrelated jobs."""
        if self.pool is None:return
        pool=self.pool
        if graceful:pool.close()
        operation=pool.join if graceful else pool.terminate
        thread=threading.Thread(target=operation,daemon=True)
        thread.start();thread.join(timeout=5)
        if thread.is_alive():
            # These Process objects come only from our own pool. Recheck the
            # current pool list in case a child was replaced before shutdown.
            children=list(getattr(pool,'_pool',[]))
            for process in children:
                if process.is_alive():process.terminate()
            deadline=time.monotonic()+2
            for process in children:process.join(timeout=max(0,deadline-time.monotonic()))
            for process in children:
                if process.is_alive():process.kill()
            deadline=time.monotonic()+2
            for process in children:process.join(timeout=max(0,deadline-time.monotonic()))
            thread.join(timeout=2)
            # Avoid interpreter finalizers blocking again after all owned
            # children are killed. The ledger/progress are committed first.
            self.forced_exit=thread.is_alive()
        self.pool=None

    def run(self):
        try:
            self.health();existing=self.inventory();self.progress('collecting')
            self.health()
            context=mp.get_context('spawn')
            self.pool=context.Pool(self.args.workers,initializer=initialize_worker,initargs=(str(self.raw),self.args.seed))
            pending=[];existing_exhausted=False
            while self.count<self.args.target_candidates:
                self.health()
                capacity=min(self.args.workers*2,self.args.target_candidates-self.count)
                while len(pending)<capacity:
                    self.health();job=None
                    if not existing_exhausted:
                        try:job=next(existing)
                        except StopIteration:existing_exhausted=True
                    if job is None:
                        if self.args.no_generation:break
                        job=self.new_job()
                    pending.append(self.pool.apply_async(collect_worker,(job,)))
                if not pending:break
                # Collection has no comparison/admission-order dependency.
                # Consume ready candidates so one long official mutation loop
                # cannot prevent other completed candidates being committed.
                ready=[future for future in pending if future.ready()]
                if not ready:
                    if time.time()-self.last_progress>10:self.progress('collecting',pending_candidates=len(pending))
                    time.sleep(.2);continue
                for future in ready:
                    self.health();pending.remove(future);self.record(future.get())
            if self.count==self.args.target_candidates:
                assert not pending
                self.shutdown_pool(graceful=True)
                self.complete()
            else:
                self.progress('incomplete',reason='Available existing candidates exhausted with --no-generation')
        except BaseException as error:
            self.db.commit()
            self.progress('stopped',reason=str(error),traceback=traceback.format_exc())
            raise
        finally:
            self.shutdown_pool()
            self.db.commit();self.db.close()


def main():
    global STOP
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-candidates',type=int,default=500000)
    parser.add_argument('--workers',type=int,default=32)
    parser.add_argument('--raw-root',default=str(ROOT/'derl/webdataset/ft'))
    parser.add_argument('--state-root',default=str(ROOT/'audit_incremental/collection_state'))
    parser.add_argument('--progress-path',default=str(ROOT/'run_logs/collection_progress.json'))
    parser.add_argument('--min-free-gb',type=float,default=20)
    parser.add_argument('--seed',type=int,default=3429)
    parser.add_argument('--no-generation',action='store_true',help='Collect only available existing pairs; useful for isolated tests')
    args=parser.parse_args()
    if args.target_candidates<1 or args.workers<1:parser.error('target/workers must be positive')
    def request_stop(signum,frame):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    try:collector=Collector(args)
    except CompletedCollection as completed:
        print(json.dumps(completed.record,ensure_ascii=False),flush=True)
        return
    try:collector.run()
    except InterruptedError:
        if collector.forced_exit:os._exit(2)
        raise SystemExit(2)
    except BaseException:
        if collector.forced_exit:os._exit(1)
        raise
    if collector.forced_exit:os._exit(0)

if __name__=='__main__':main()
