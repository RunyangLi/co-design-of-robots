"""Read-only frozen-ledger census of official VAE input compatibility (no bodies saved)."""
import argparse
from collections import Counter
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sqlite3
import sys
import time

REPO=Path(__file__).resolve().parents[1]
CONVERTER=None
VALIDITY=None


def initialize():
    global CONVERTER,VALIDITY
    for location in [REPO,REPO/'derl']:
        sys.path.insert(0,str(location))
    import torch
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()):
        from tools.pkl_2_vec_new import pkl_to_vec
        from tools.util import validity_check
    CONVERTER,VALIDITY=pkl_to_vec,validity_check


def check(job):
    sequence,identity,status,xml_name,pkl_name,expected_xml,expected_pkl=job
    result=dict(sequence=sequence,body_id=identity,status=status,paired_nonempty=False,
                ledger_hashes_match=False,vector_compatible=False,latent_input_valid=False)
    stage='file_pair'
    try:
        import torch
        xml,pkl=Path(xml_name),Path(pkl_name)
        assert xml.suffix=='.xml' and pkl.suffix=='.pkl'
        assert xml.stem==pkl.stem==identity,'stable ID mismatch'
        xml_bytes,pkl_bytes=xml.read_bytes(),pkl.read_bytes()
        assert xml_bytes and pkl_bytes,'empty file'
        result['paired_nonempty']=True
        stage='ledger_hash'
        xml_hash=hashlib.sha256(xml_bytes).hexdigest()
        pkl_hash=hashlib.sha256(pkl_bytes).hexdigest()
        assert xml_hash==expected_xml and pkl_hash==expected_pkl,'raw source hash differs from ledger'
        result['ledger_hashes_match']=True
        result['xml_hash']=xml_hash
        stage='pickle_decode'
        state=pickle.loads(pkl_bytes)
        stage='official_pkl_to_vec'
        x,mask=CONVERTER(state)
        stage='vector_shape_finiteness_and_mask'
        combined=torch.cat([x,mask],dim=1)
        assert tuple(x.shape)==(11,14) and tuple(mask.shape)==(11,14)
        assert tuple(combined.shape)==(11,28)
        assert torch.isfinite(combined).all().item(),'nonfinite value'
        assert torch.all((mask==0)|(mask==1)).item(),'mask is not binary'
        result['vector_compatible']=True
        result['vector_dtype']=str(combined.dtype)
        result['vector_hash']=hashlib.sha256(combined.contiguous().numpy().tobytes()).hexdigest()
        stage='official_latent_input_validity'
        masked=x.masked_fill(mask==0,0)
        seq_len=VALIDITY(masked,masked[:,-1:])
        assert seq_len>=4,'official latent_cluster filters sequences shorter than four'
        result['latent_input_valid']=True
        result['sequence_length']=int(seq_len)
    except Exception as exc:
        result['error_stage']=stage
        result['error']=type(exc).__name__+': '+str(exc)
        result['xml']=xml_name;result['pkl']=pkl_name
    return result


def atomic_write(path,value):
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    os.replace(str(temporary),str(path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    assert 1<=args.workers<=8
    started=time.time()
    database=REPO/'audit_incremental/state/ledger.sqlite3'
    connection=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)
    connection.execute('PRAGMA query_only=ON')
    connection.execute('BEGIN')
    cutoff=connection.execute('SELECT COALESCE(MAX(sequence),0) FROM candidates').fetchone()[0]
    statuses=dict(connection.execute('SELECT status,COUNT(*) FROM candidates WHERE sequence<=? GROUP BY status',(cutoff,)))
    rows=connection.execute("SELECT sequence,body_id,status,xml_path,pkl_path,xml_hash,pkl_hash FROM candidates WHERE sequence<=? AND status IN ('accepted','duplicate') ORDER BY sequence",(cutoff,)).fetchall()
    snapshot_unix=time.time()
    connection.close()
    counts={status:dict(snapshot_count=statuses.get(status,0),checked=0,paired_nonempty=0,
                        ledger_hashes_match=0,vector_compatible=0,latent_input_valid=0,error_count=0)
            for status in ['accepted','duplicate']}
    report=dict(status='running',started_unix=started,snapshot_unix=snapshot_unix,
                database=str(database),snapshot_max_sequence=cutoff,snapshot_status_counts=statuses,
                target_statuses=['accepted','duplicate'],snapshot_candidates=len(rows),checked=0,
                by_status=counts,errors=[],workers=args.workers,
                scope='Read-only official morphology-vector and latent-input compatibility; no locomotion quality evidence',
                duplicate_interpretation='Ledger duplicate means official orientation-similar, not an invalid body or identical VAE input',
                vector_hash_definition='SHA256 of exact original torch.cat([x,mask],dim=1) contiguous NumPy bytes; dtype counted separately; no rounding',
                original_converter_sha256=hashlib.sha256((REPO/'tools/pkl_2_vec_new.py').read_bytes()).hexdigest(),
                original_validity_sha256=hashlib.sha256((REPO/'tools/util.py').read_bytes()).hexdigest())
    output=REPO/'run_logs/usability_census.json'
    atomic_write(output,report)
    vectors={s:set() for s in counts};xmls={s:set() for s in counts}
    dtypes=Counter();lengths=Counter()
    context=mp.get_context('spawn')
    with context.Pool(args.workers,initializer=initialize) as pool:
        for result in pool.imap_unordered(check,rows,chunksize=64):
            status=result['status'];group=counts[status]
            group['checked']+=1;report['checked']+=1
            for flag in ['paired_nonempty','ledger_hashes_match','vector_compatible','latent_input_valid']:
                group[flag]+=int(result[flag])
            if result.get('xml_hash'):xmls[status].add(result['xml_hash'])
            if result.get('vector_hash'):vectors[status].add(result['vector_hash'])
            if result.get('vector_dtype'):dtypes[result['vector_dtype']]+=1
            if result.get('sequence_length') is not None:lengths[result['sequence_length']]+=1
            if result.get('error'):
                report['errors'].append(result);group['error_count']+=1
            if report['checked']%2048==0:
                report['wall_seconds']=time.time()-started
                atomic_write(output,report)
                print(json.dumps(dict(checked=report['checked'],target=len(rows),errors=len(report['errors']))),flush=True)
    for status in counts:
        counts[status]['distinct_exact_vector_hashes']=len(vectors[status])
        counts[status]['distinct_xml_byte_hashes']=len(xmls[status])
        counts[status]['exact_input_repeats']=counts[status]['vector_compatible']-len(vectors[status])
    report.update(status='completed',finished_unix=time.time(),wall_seconds=time.time()-started,
                  distinct_exact_vector_hashes=len(set.union(*vectors.values())),
                  distinct_xml_byte_hashes=len(set.union(*xmls.values())),
                  exact_vector_overlap_between_statuses=len(vectors['accepted']&vectors['duplicate']),
                  vector_dtype_counts=dict(dtypes),sequence_length_counts=dict(sorted(lengths.items())),
                  all_snapshot_candidates_checked=report['checked']==len(rows),
                  raw_body_files_modified_by_census=[],database_modified_by_census=False,
                  bodies_generated=0,bodies_saved_as_vectors=0,
                  conclusion_boundary='Input-compatible does not mean walking, upright, safe, trainable or behaviorally effective; exact vector distinctness is a byte-level statistic, not the paper uniqueness definition')
    atomic_write(output,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
