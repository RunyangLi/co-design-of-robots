"""Archive the full unscreened collection with the original upstream packer."""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tarfile
import time
from audit_incremental.collect import atomic_json,sha,ROOT

STOP=False
def health(root,min_free):
    import shutil
    if STOP:raise InterruptedError('Packing stopped; raw collection preserved')
    if shutil.disk_usage(root).free<min_free*1024**3:raise InterruptedError('Disk safety reserve reached; raw collection preserved')

def main():
    global STOP
    p=argparse.ArgumentParser()
    p.add_argument('--state-root',default=str(ROOT/'audit_incremental/collection_state'))
    p.add_argument('--pack-name',default='all_candidates')
    p.add_argument('--archive',default='webdataset.tar')
    p.add_argument('--min-free-gb',type=float,default=20)
    p.add_argument('--official-selection',action='store_true',help='Package a verified official-CC selection manifest')
    p.add_argument('--wait-for-service',default='loki-collect-500k.service',help='Earlier upstream packer to wait for; empty only for an isolated repository fixture')
    a=p.parse_args();state=Path(a.state_root).resolve()
    assert re.fullmatch('[A-Za-z0-9_-]+',a.pack_name)
    if a.official_selection and a.pack_name=='all_candidates':
        raise ValueError('Official selection requires an independent --pack-name')
    # Protect staging, mapping, output names and publication as one operation.
    lock_root=ROOT/'audit_incremental/packing_locks';lock_root.mkdir(parents=True,exist_ok=True)
    name_lock=(lock_root/(a.pack_name+'.lock')).open('a')
    fcntl.flock(name_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_lock=(state/'packing.lock').open('a')
    fcntl.flock(state_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    archive=(ROOT/a.archive).resolve()
    assert ROOT in archive.parents or archive.parent==ROOT.parent
    def stop(sig,frame):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    complete=json.loads((state/('selection_complete.json' if a.official_selection else 'collection_complete.json')).read_text())
    screening_status='official_cc_completed' if a.official_selection else 'deferred'
    assert complete['completed'] and complete['screening_status']==screening_status
    if a.official_selection:assert complete['all_selected_xml_pkl_pt_hashes_verified']
    count=int(complete['selected_count'] if a.official_selection else complete['collected_candidates']);manifest=Path(complete['manifest'])
    assert sha(manifest)==complete['manifest_sha256']
    marker=state/'archive_complete.json'
    if marker.exists():
        previous=json.loads(marker.read_text())
        if archive.is_file() and previous['manifest_sha256']==complete['manifest_sha256'] and sha(archive)==previous['archive_sha256']:
            print(json.dumps(previous));return
    entries={}
    with manifest.open() as f:
        for line in f:
            row=json.loads(line);assert row['body_id'] not in entries
            entries[row['body_id']]=row
    assert len(entries)==count
    stage=ROOT/'derl'/a.pack_name/'ft'
    def progress(phase,**kw):
        d=dict(status='packing',stage=phase,candidate_count=count,screening_status=screening_status,orientation_filter_enabled=a.official_selection,archive=str(archive),updated_unix=time.time(),**kw)
        atomic_json(state/'packing_progress.json',d)
    progress('preparing_unscreened_archive')
    for folder,ext,key,hkey in [('xml','xml','xml_path','xml_sha256'),('unimal_init','pkl','pkl_path','pkl_sha256'),('unimal_init_vec','pt','vector_path','vector_sha256')]:
        dest=stage/folder;dest.mkdir(parents=True,exist_ok=True)
        for i,(identity,row) in enumerate(entries.items(),1):
            health(ROOT,a.min_free_gb)
            source=Path(row[key]);target=dest/(identity+'.'+ext)
            assert sha(source)==row[hkey], 'Collection file changed: '+str(source)
            if target.exists():assert sha(target)==row[hkey]
            else:os.link(source,target)
            if i%10000==0:progress('preparing_unscreened_archive',folder=folder,staged=i)
    # The official packer enumerates this frozen staging directory with
    # os.listdir. Save its correspondence, then verify all actual output bytes.
    order=os.listdir(stage/'xml')
    assert len(order)==count and {Path(x).stem for x in order}==set(entries)
    expected={}
    with (state/'archive_id_mapping.jsonl').open('w') as f:
        for i,name in enumerate(order):
            row=entries[Path(name).stem];key=str(i)
            expected[key]=(row['xml_sha256'],row['pkl_sha256'],row['vector_sha256'])
            f.write(json.dumps({'archive_id':key,'body_id':row['body_id']})+'\n')
    # Upstream uses a repository-global temporary file named tmpt. Serialize
    # its invocations even when independent staging/output names are used.
    # The earlier 500k packer predates this lock; let its service finish.
    if a.official_selection and a.wait_for_service:
        while True:
            legacy=subprocess.run(['systemctl','--user','is-active',a.wait_for_service],capture_output=True,text=True)
            if legacy.stdout.strip() not in ('active','activating','deactivating'):break
            progress('waiting_for_preserved_500k_archive')
            time.sleep(10);health(ROOT,a.min_free_gb)
    packing_lock=(ROOT/'audit_incremental/official_packer.lock').open('a')
    progress('waiting_for_official_packer_lock')
    while True:
        try:
            fcntl.flock(packing_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:
            time.sleep(2);health(ROOT,a.min_free_gb)
    progress('official_selected_packing' if a.official_selection else 'official_unscreened_packing')
    child=subprocess.Popen(['bash','scripts/data_2_wds.sh',a.pack_name],cwd=str(ROOT),start_new_session=True)
    try:
        while child.poll() is None:
            time.sleep(2);health(ROOT,a.min_free_gb)
        assert child.returncode==0
    except BaseException:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        raise
    produced=ROOT/(a.pack_name+'.tar');assert produced.is_file()
    fcntl.flock(packing_lock,fcntl.LOCK_UN);packing_lock.close()
    progress('verifying_unscreened_archive_payload')
    seen=set();totals=Counter();fields={'xml':0,'pkl':1,'pt':2}
    with tarfile.open(str(produced),mode='r|') as tf:
        while True:
            m=tf.next()
            if m is None:break
            path=Path(m.name);ext=path.suffix.lstrip('.');identity=path.stem
            assert m.isfile() and ext in fields and identity in expected
            assert (identity,ext) not in seen
            h=hashlib.sha256()
            with tf.extractfile(m) as f:
                for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
            assert h.hexdigest()==expected[identity][fields[ext]], 'Archive mismatch: '+m.name
            seen.add((identity,ext));totals[ext]+=1;tf.members.clear()
            if len(seen)%512==0:health(ROOT,a.min_free_gb)
    assert len(seen)==count*3 and all(totals[e]==count for e in fields)
    if archive.exists() and not os.path.samefile(archive,produced):
        backup=state/'prior_archives';backup.mkdir(exist_ok=True)
        archive.rename(backup/(archive.name+'.'+str(time.time_ns())))
    if not archive.exists():
        archive.parent.mkdir(parents=True,exist_ok=True);os.link(produced,archive)
    record=dict(completed=True,dataset_kind='official_orientation_cc_with_padding' if a.official_selection else 'all_input_compatible_candidates_unscreened',candidate_count=count,
      screening_status=screening_status,orientation_filter_enabled=a.official_selection,hash_deduplication_enabled=False,
      manifest_sha256=complete['manifest_sha256'],archive=str(archive),archive_bytes=archive.stat().st_size,
      archive_sha256=sha(archive),all_member_payload_hashes_verified=True,raw_files_preserved=True,
      completed_unix=time.time())
    if a.official_selection:
        record.update(source_candidate_count=complete['source_candidate_count'],
          component_count=complete['component_count'],padding_count=complete['padding_count'],
          source_manifest_sha256=complete['source_manifest_sha256'])
    atomic_json(marker,record)
    if archive==ROOT/'webdataset.tar':atomic_json(ROOT/'run_logs/archive_complete.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
