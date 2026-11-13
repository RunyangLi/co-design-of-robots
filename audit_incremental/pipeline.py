"""Durable incremental controller; official generation/comparison remain intact."""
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
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
for location in (ROOT,ROOT/'derl'):
    sys.path.insert(0,str(location))
from audit_incremental.generation import setup_worker,generate_one,inspect_existing
from audit_incremental.dedup import ExactOrientationIndex,INDEX_VERSION
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    with temporary.open('w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)

class SafeStop(RuntimeError):pass

def natural_id(identity):
    try:return (int(identity.split('-')[1]),identity)
    except (ValueError,IndexError):return (-1,identity)

class Pipeline:
    def __init__(self,args):
        self.args=args
        self.work=ROOT/args.state_dir
        self.work.mkdir(parents=True,exist_ok=True)
        self.raw=ROOT/args.raw_dir
        self.accepted=ROOT/args.accepted_dir
        for directory in ['xml','unimal_init','unimal_init_vec']:
            (self.accepted/directory).mkdir(parents=True,exist_ok=True)
        self.stop_requested=False
        self.last_progress=0
        self.started=time.time()
        self.stage='initializing'
        self.index=ExactOrientationIndex()
        self.db=sqlite3.connect(str(self.work/'ledger.sqlite3'))
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS candidates(
          sequence INTEGER PRIMARY KEY AUTOINCREMENT,body_id TEXT UNIQUE NOT NULL,
          status TEXT NOT NULL,duplicate_of TEXT,xml_path TEXT,pkl_path TEXT,
          xml_hash TEXT,pkl_hash TEXT,nlimbs INTEGER,orientations BLOB,vector_hash TEXT,
          source TEXT,details TEXT,created REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS status_index ON candidates(status);
        CREATE TABLE IF NOT EXISTS accepted(
          ordinal INTEGER PRIMARY KEY AUTOINCREMENT,body_id TEXT UNIQUE NOT NULL,
          nlimbs INTEGER NOT NULL,orientations BLOB NOT NULL,
          xml_hash TEXT NOT NULL,pkl_hash TEXT NOT NULL,vector_hash TEXT NOT NULL);
        CREATE UNIQUE INDEX IF NOT EXISTS accepted_xml_hash ON accepted(xml_hash);
        ''')
        self.db.commit()
        configuration={'target':args.target,'initial_checkpoint':args.initial_checkpoint,
          'raw':str(self.raw),'accepted':str(self.accepted),'official_threshold':0.2,
          'pack_name':args.pack_name,'archive':str(ROOT/args.archive),
          'index_version':INDEX_VERSION,'policy':'greedy pairwise-distinct; no duplicate padding',
          'official_sources':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'derl/tools/evolution.py',ROOT/'derl/derl/envs/morphology.py',ROOT/'derl/derl/utils/similarity.py',ROOT/'tools/pkl_2_vec_new.py']}}
        previous=self.get_meta('configuration')
        if previous is not None and previous!=configuration:
            raise RuntimeError('Incremental configuration or official source changed; refusing silent resume')
        self.set_meta('configuration',configuration)
        self.set_meta('resources',{'workers':args.workers,'time_limit':None,'min_free_gib':args.min_free_gib})
        write_json(self.work/'config.json',configuration)
        self.counts=Counter({k:v for k,v in self.db.execute('SELECT status,COUNT(*) FROM candidates GROUP BY status')})
        self.retained=int(self.db.execute('SELECT COUNT(*) FROM accepted').fetchone()[0])
        self.stage='restoring_duplicate_index'
        for identity,n,blob in self.db.execute('SELECT body_id,nlimbs,orientations FROM accepted ORDER BY ordinal'):
            self.index.add(identity,np.frombuffer(blob,dtype='<f8').reshape(n,9))
        for sig in [signal.SIGTERM,signal.SIGINT]:
            signal.signal(sig,self.request_stop)

    def get_meta(self,key):
        row=self.db.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_meta(self,key,value):
        self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(key,json.dumps(value,sort_keys=True)))
        self.db.commit()

    def request_stop(self,signum,frame):self.stop_requested=True

    def accepted_fingerprint(self):
        h=hashlib.sha256(json.dumps(self.get_meta('configuration'),sort_keys=True).encode())
        h.update(sha(ROOT/'audit_incremental/dedup.py').encode())
        for identity,n,blob,x,p,v in self.db.execute('SELECT body_id,nlimbs,orientations,xml_hash,pkl_hash,vector_hash FROM accepted ORDER BY ordinal'):
            h.update(json.dumps([identity,n,x,p,v],separators=(',',':')).encode());h.update(blob)
        return h.hexdigest()

    def health(self):
        if self.stop_requested or (ROOT/'STOP_INCREMENTAL').exists():
            raise SafeStop('Stop requested; all raw files and committed decisions retained')
        if shutil.disk_usage(ROOT).free<self.args.min_free_gib*1024**3:
            raise SafeStop('Free disk below safety floor; all data retained')

    def progress(self,force=False,**extra):
        if not force and time.time()-self.last_progress<5:return
        valid=self.counts['accepted']+self.counts['duplicate']
        d={'status':'running','stage':self.stage,'pid':os.getpid(),'updated_unix':time.time(),
          'target_unique':self.args.target,'first_check_candidates':self.args.initial_checkpoint,
          'valid_candidates_checked':valid,'unique_retained':self.retained,
          'duplicates':self.counts['duplicate'],'duplicate_fraction':self.counts['duplicate']/valid if valid else None,
          'invalid_or_incomplete':self.counts['error'],'raw_files_preserved':True,
          'index':self.index.stats,'runtime_limit':None,'raw_dir':str(self.raw),
          'accepted_dir':str(self.accepted),'ledger':str(self.work/'ledger.sqlite3')}
        d.update(extra)
        write_json(self.work/'progress.json',d)
        if self.args.target==500000 and self.work==ROOT/'audit_incremental/state':
            write_json(ROOT/'run_logs/incremental_progress.json',d)
        print(json.dumps(d,ensure_ascii=False),flush=True)
        self.last_progress=time.time()

    def remember_error(self,result,source):
        self.db.execute('INSERT OR IGNORE INTO candidates(body_id,status,xml_path,pkl_path,source,details,created) VALUES(?,?,?,?,?,?,?)',
          (result['body_id'],'error',result.get('xml'),result.get('pkl'),source,json.dumps(result),time.time()))
        self.db.commit();self.counts['error']+=1

    def materialize(self,result):
        import torch
        from tools.pkl_2_vec_new import pkl_to_vec
        identity=result['body_id']
        # Verify pairing again before copying. No raw candidate is moved/deleted.
        for kind in ['xml','pkl']:
            source=Path(result[kind]);destination=self.accepted/('xml' if kind=='xml' else 'unimal_init')/(identity+'.'+kind)
            assert sha(source)==result[kind+'_sha256'],'Input changed after inspection'
            if destination.exists():
                assert sha(destination)==result[kind+'_sha256'],'Conflicting retained file'
            else:
                try:os.link(source,destination)
                except OSError:shutil.copy2(source,destination)
        state=pickle.loads(Path(result['pkl']).read_bytes())
        features,mask=pkl_to_vec(state)
        combined=torch.cat([features,mask],dim=-1)
        assert tuple(combined.shape)==(11,28) and torch.isfinite(combined).all()
        path=self.accepted/'unimal_init_vec'/(identity+'.pt')
        if path.exists():
            assert torch.equal(torch.load(path,map_location='cpu'),combined),'Vector does not match its PKL'
        else:
            temporary=path.with_name(path.name+'.tmp')
            torch.save(combined,temporary);os.replace(temporary,path)
        return sha(path)

    def ingest(self,result,source):
        self.health()
        if self.db.execute('SELECT 1 FROM candidates WHERE body_id=?',(result['body_id'],)).fetchone():return
        if result['status']!='ok':
            self.remember_error(result,source);self.progress();return
        matrix=np.asarray(result['orientations'],dtype='<f8')
        duplicate=self.index.find_duplicate(result['body_id'],matrix)
        vector_hash=None
        if duplicate is None:
            try:vector_hash=self.materialize(result)
            except Exception as error:
                self.remember_error(dict(result,status='error',error=repr(error),error_kind='accepted_vector_or_copy_error'),source)
                self.progress();return
        status='duplicate' if duplicate else 'accepted'
        with self.db:
            self.db.execute('''INSERT INTO candidates(body_id,status,duplicate_of,xml_path,pkl_path,xml_hash,pkl_hash,nlimbs,orientations,vector_hash,source,details,created)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)''',(result['body_id'],status,duplicate,result['xml'],result['pkl'],result['xml_sha256'],result['pkl_sha256'],len(matrix),matrix.tobytes(),vector_hash,source,json.dumps({k:v for k,v in result.items() if k!='orientations'}),time.time()))
            if status=='accepted':
                self.db.execute('INSERT INTO accepted(body_id,nlimbs,orientations,xml_hash,pkl_hash,vector_hash) VALUES(?,?,?,?,?,?)',
                  (result['body_id'],len(matrix),matrix.tobytes(),result['xml_sha256'],result['pkl_sha256'],vector_hash))
        self.counts[status]+=1
        if status=='accepted':
            self.index.add(result['body_id'],matrix);self.retained+=1
        valid=self.counts['accepted']+self.counts['duplicate']
        marker=self.work/'first_500k_check.json'
        if valid>=self.args.initial_checkpoint and not marker.exists():
            write_json(marker,{'valid_candidates_checked':valid,'unique_retained':self.retained,
              'duplicates':self.counts['duplicate'],'invalid_or_incomplete':self.counts['error'],
              'duplicate_fraction':self.counts['duplicate']/valid,'created_unix':time.time(),
              'rule':'unchanged official geom_orientation Hungarian cost <0.2; retained representatives pairwise checked'})
        self.stage='supplementing_unique_bodies' if valid>=self.args.initial_checkpoint else 'initial_candidate_generation_and_check'
        self.progress()

    def results(self,pool,fn,items):
        pending=deque();source=iter(items);limit=self.args.workers*2
        for _ in range(limit):
            try:item=next(source)
            except StopIteration:break
            pending.append(pool.apply_async(fn,item))
        while pending:
            self.health();future=pending.popleft()
            while True:
                try:result=future.get(timeout=5);break
                except mp.TimeoutError:self.health();self.progress()
            yield result
            if self.retained>=self.args.target:return
            try:item=next(source)
            except StopIteration:continue
            pending.append(pool.apply_async(fn,item))

    def generate(self):
        self.stage='checking_existing_candidates';self.progress(force=True)
        processed={x[0] for x in self.db.execute('SELECT body_id FROM candidates')}
        identities={p.stem for folder,ext in [('xml','xml'),('unimal_init','pkl')]
                    for p in (self.raw/folder).glob('*.'+ext)}
        existing=[identity for identity in sorted(identities,key=natural_id) if identity not in processed]
        # Count cancelled prefetch attempts even when the worker was interrupted
        # before writing its first XML. Such claims never count as valid bodies.
        orphan_claims=0
        for claim in (self.raw/'.incremental_claims').glob('*.json'):
            if claim.stem not in identities and claim.stem not in processed:
                self.remember_error({'body_id':claim.stem,'status':'error','error_kind':'interrupted_before_raw_output','claim':str(claim)},'interrupted_incremental_claim')
                orphan_claims+=1
        write_json(self.work/'existing_import_inventory.json',{'raw_candidate_ids_found':len(identities),
            'previously_recorded':len(processed),'pending_import':len(existing),'orphan_prefetch_claims_recorded':orphan_claims,'updated_unix':time.time()})
        context=mp.get_context('spawn')
        pool=context.Pool(self.args.workers,initializer=setup_worker,initargs=(str(self.raw),self.args.target,4,10,3429))
        try:
            if self.retained<self.args.target:
                for row in self.results(pool,inspect_existing,((str(self.raw/'xml'/(identity+'.xml')),str(self.raw/'unimal_init'/(identity+'.pkl'))) for identity in existing)):
                    self.ingest(row,'preserved_existing')
                    if self.retained>=self.args.target:break
            max_seen=max((natural_id(identity)[0] for identity in identities),default=-1)
            next_index=max(max_seen+1,self.get_meta('next_index') or 0)
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
            def candidates():
                nonlocal next_index
                while True:
                    i=next_index;next_index+=1
                    self.set_meta('next_index',next_index)
                    yield (i,'0-{}-inc{}'.format(i,stamp))
            if self.retained<self.args.target:
                self.stage='initial_candidate_generation_and_check';self.progress(force=True)
                for row in self.results(pool,generate_one,candidates()):
                    self.ingest(row,'incremental_generated')
                    if self.retained>=self.args.target:break
        finally:
            # Only this controller's workers are terminated. Every raw output,
            # including uncommitted/prefetched bodies, is retained for resume.
            pool.terminate();pool.join();self.db.commit()
        assert self.retained==self.args.target
        self.stage='generation_target_reached';self.progress(force=True)

    def certify(self):
        marker=self.work/'uniqueness_certificate.json'
        fingerprint=self.accepted_fingerprint()
        if marker.exists():
            certificate=json.loads(marker.read_text())
            if certificate.get('passed') and certificate.get('retained_bodies')==self.args.target and certificate.get('accepted_fingerprint')==fingerprint:return
        self.stage='independently_reextracting_and_certifying';self.progress(force=True)
        index=ExactOrientationIndex()
        rows=list(self.db.execute('SELECT body_id,xml_hash,pkl_hash,vector_hash FROM accepted ORDER BY ordinal'))
        assert len(rows)==self.args.target
        context=mp.get_context('spawn')
        pool=context.Pool(self.args.workers,initializer=setup_worker,initargs=(str(self.raw),self.args.target,4,10,3429))
        total_pairs=0;group_counts=Counter()
        try:
            jobs=iter([(str(self.accepted),*row) for row in rows]);pending=deque()
            for _ in range(self.args.workers*2):
                try:pending.append(pool.apply_async(_verify_job,(next(jobs),)))
                except StopIteration:break
            number=0
            while pending:
                future=pending.popleft()
                while True:
                    try:result=future.get(timeout=5);break
                    except mp.TimeoutError:self.health();self.progress(certificate_bodies_checked=number)
                number+=1
                self.health()
                if result.get('status')!='ok':raise RuntimeError('Final body re-extraction failed: '+json.dumps(result))
                duplicate=index.find_duplicate(result['body_id'],result['orientations'])
                if duplicate is not None:raise RuntimeError('Final certificate found duplicate pair '+result['body_id']+' / '+duplicate)
                total_pairs+=group_counts[result['num_limbs']];group_counts[result['num_limbs']]+=1
                index.add(result['body_id'],result['orientations'])
                if number%128==0:self.progress(certificate_bodies_checked=number)
                try:pending.append(pool.apply_async(_verify_job,(next(jobs),)))
                except StopIteration:pass
        finally:pool.terminate();pool.join()
        # This second static rebuild never reuses the online forest.
        def certificate_progress(d):
            self.health();self.progress(certificate_static_scan=d)
        certificate=index.certify(progress=certificate_progress)
        assert certificate['passed'] and certificate['total_same_limbcount_pairs']==total_pairs
        certificate.update(independent_xml_reextraction=True,all_xml_pkl_vector_hashes_checked=True,
          target=self.args.target,created_unix=time.time(),candidate_status_counts=dict(self.counts),
          accepted_fingerprint=fingerprint,
          raw_files_preserved=True,no_duplicate_padding=True)
        write_json(marker,certificate)

    def pack(self):
        if (self.work/'complete.json').exists():
            completed=json.loads((self.work/'complete.json').read_text())
            old_archive=Path(completed['archive'])
            if completed.get('accepted_fingerprint')==self.accepted_fingerprint() and old_archive.is_file() and sha(old_archive)==completed.get('archive_sha256'):
                self.progress(force=True,status='completed',archive=str(old_archive));return
        self.stage='staging_official_packer';self.progress(force=True)
        stage=ROOT/'derl'/self.args.pack_name/'ft'
        for folder in ['xml','unimal_init','unimal_init_vec']:
            (stage/folder).mkdir(parents=True,exist_ok=True)
            ext={'xml':'xml','unimal_init':'pkl','unimal_init_vec':'pt'}[folder]
            for identity, in self.db.execute('SELECT body_id FROM accepted ORDER BY ordinal'):
                self.health()
                src=self.accepted/folder/(identity+'.'+ext);dst=stage/folder/src.name
                if not dst.exists():os.link(src,dst)
        self.stage='official_packing';self.progress(force=True)
        child=subprocess.Popen(['bash','scripts/data_2_wds.sh',self.args.pack_name],cwd=ROOT,start_new_session=True)
        try:
            while child.poll() is None:
                time.sleep(2);self.health();self.progress()
            if child.returncode:raise RuntimeError('Official packer returned a failure')
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            raise
        self.health()
        produced=ROOT/(self.args.pack_name+'.tar')
        requested=ROOT/self.args.archive
        requested.parent.mkdir(parents=True,exist_ok=True)
        assert produced.exists() and produced.stat().st_size>0
        if requested.exists():
            assert os.path.samefile(requested,produced),'Existing requested archive is different'
        else:os.link(produced,requested)
        sets={k:set() for k in ['xml','pkl','pt']}
        count=0
        proc=subprocess.Popen(['tar','-tf',str(requested)],stdout=subprocess.PIPE,text=True)
        for line in proc.stdout:
            item=Path(line.strip());ext=item.suffix.lstrip('.')
            assert ext in sets and item.stem not in sets[ext]
            sets[ext].add(item.stem);count+=1
        assert proc.wait()==0
        assert count==3*self.args.target and len(sets['xml'])==self.args.target and sets['xml']==sets['pkl']==sets['pt']
        # Verify each final renamed triple against its retained originals.
        pairs={row[0]:row[1:] for row in self.db.execute('SELECT xml_hash,body_id,pkl_hash,vector_hash FROM accepted')}
        mapped=set()
        archive_xml_hashes={}
        with (self.work/'archive_id_mapping.jsonl').open('w') as mapping:
            for identity in sorted(sets['xml'],key=int):
                self.health()
                packed=ROOT/self.args.pack_name/'ft'
                xml_hash=sha(packed/(identity+'.xml'))
                body_id,pkl_hash,vector_hash=pairs[xml_hash]
                assert body_id not in mapped and sha(packed/(identity+'.pkl'))==pkl_hash and sha(packed/(identity+'.pt'))==vector_hash
                mapped.add(body_id);mapping.write(json.dumps({'archive_id':identity,'original_body_id':body_id})+'\n')
                archive_xml_hashes[identity]=xml_hash
        # Check actual tar payloads, not only member names or loose output files.
        import tarfile
        self.stage='verifying_archive_payload';self.progress(force=True)
        payload_counts=Counter();payload_seen=set()
        with tarfile.open(str(requested),mode='r|') as archive:
            while True:
                member=archive.next()
                if member is None:break
                path=Path(member.name);ext=path.suffix.lstrip('.');identity=path.stem
                assert member.isfile() and ext in ['xml','pkl','pt'] and identity in archive_xml_hashes
                assert (identity,ext) not in payload_seen
                expected_xml=archive_xml_hashes[identity]
                _,expected_pkl,expected_vector=pairs[expected_xml]
                expected={'xml':expected_xml,'pkl':expected_pkl,'pt':expected_vector}[ext]
                h=hashlib.sha256()
                with archive.extractfile(member) as f:
                    for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
                assert h.hexdigest()==expected,'Archive payload does not match its retained body'
                payload_seen.add((identity,ext));payload_counts[ext]+=1
                archive.members.clear()
                if len(payload_seen)%512==0:self.health();self.progress(archive_members_verified=len(payload_seen))
        assert all(payload_counts[e]==self.args.target for e in ['xml','pkl','pt'])
        self.stage='completed'
        record={'completed':True,'unique_bodies':self.retained,'rule':'official geom_orientation predicate, pairwise distinct retained set',
          'archive':str(requested),'archive_bytes':requested.stat().st_size,'archive_sha256':sha(requested),
          'accepted_fingerprint':self.accepted_fingerprint(),
          'candidate_status_counts':dict(self.counts),'certificate':str(self.work/'uniqueness_certificate.json'),
          'archive_payload_hashes_verified':True,
          'mapping':str(self.work/'archive_id_mapping.jsonl'),'completed_unix':time.time()}
        write_json(self.work/'complete.json',record)
        if requested.resolve()==ROOT/'webdataset.tar' and self.args.target==500000:
            write_json(ROOT/'run_logs/archive_complete.json',record)
        self.progress(force=True,status='completed',archive=str(requested))

def _verify_job(job):
    accepted,identity,xml_hash,pkl_hash,vector_hash=job
    root=Path(accepted)
    result=inspect_existing(root/'xml'/(identity+'.xml'),root/'unimal_init'/(identity+'.pkl'))
    if result.get('status')=='ok':
        if result['xml_sha256']!=xml_hash or result['pkl_sha256']!=pkl_hash or sha(root/'unimal_init_vec'/(identity+'.pt'))!=vector_hash:
            return dict(status='error',body_id=identity,error='Retained body or vector changed')
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--target',type=int,default=500000)
    p.add_argument('--initial-checkpoint',type=int,default=500000)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--raw-dir',default='derl/webdataset/ft')
    p.add_argument('--accepted-dir',default='unique_dataset')
    p.add_argument('--state-dir',default='audit_incremental/state')
    p.add_argument('--min-free-gib',type=float,default=20)
    p.add_argument('--no-pack',action='store_true')
    p.add_argument('--pack-name',default='unique_webdataset')
    p.add_argument('--archive',default='webdataset.tar')
    a=p.parse_args()
    import re
    assert a.target>0 and a.initial_checkpoint>0 and a.workers>0
    assert re.fullmatch('[A-Za-z0-9_-]+',a.pack_name)
    assert ROOT in (ROOT/a.archive).resolve().parents
    (ROOT/a.state_dir).mkdir(parents=True,exist_ok=True)
    with (ROOT/a.state_dir/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        controller=Pipeline(a)
        try:
            controller.generate();controller.certify()
            if not a.no_pack:controller.pack()
        except BaseException as error:
            controller.db.commit()
            controller.progress(force=True,status='stopped' if isinstance(error,SafeStop) else 'error',error=repr(error))
            raise
        finally:controller.db.close()

if __name__=='__main__':main()
