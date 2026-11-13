"""Lossless, ordered pre-batched VAE inputs from recorded epoch-one data.

The source tar/step records are never modified. Tar headers are indexed once by
seek (no extraction or decoding of unused tensors); validation tensors can come
from the already unpacked, officially selected directory. A real DataLoader is
retained so each train/validation iterator draws the same Torch base seed as the
original num_workers=0 loader. No model preprocessing is cached or substituted.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tarfile
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data._utils.collate import default_collate

FORMAT='loki_lossless_prebatched_inputs_v1'
FIELDS=('features','mask')


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _sync_dir(path):
    descriptor=os.open(str(path),os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def _publish(value,path,tensor=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    if tensor:
        with temporary.open('xb') as handle:
            torch.save(value,handle);handle.flush();os.fsync(handle.fileno())
    else:
        with temporary.open('x') as handle:
            json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False)
            handle.write('\n');handle.flush();os.fsync(handle.fileno())
    os.link(str(temporary),str(path))
    temporary.unlink();_sync_dir(path.parent)


def _keys_hash(keys):
    h=hashlib.sha256()
    for key in keys:h.update(str(key).encode()+b'\n')
    return h.hexdigest()


def _raw_digest(keys,features,mask):
    tensors={'features':features,'mask':mask}
    header={'format':FORMAT,'keys':[str(k) for k in keys],
            'tensors':{k:{'shape':list(t.shape),'dtype':str(t.dtype)} for k,t in tensors.items()}}
    h=hashlib.sha256(json.dumps(header,sort_keys=True,separators=(',',':')).encode())
    for name in FIELDS:
        value=tensors[name].detach().cpu().contiguous()
        data=value.reshape(-1).view(torch.uint8).numpy().tobytes()
        h.update(name.encode()+b'\0');h.update(len(data).to_bytes(8,'little'));h.update(data)
    return h.hexdigest(),header


def _check_raw(keys,features,mask):
    if not isinstance(features,torch.Tensor) or not isinstance(mask,torch.Tensor):
        raise TypeError('Cached raw inputs must be Torch tensors')
    if features.device.type!='cpu' or mask.device.type!='cpu':
        raise ValueError('Raw data cache must stay on CPU')
    if list(features.shape)!=[len(keys),11,14] or mask.shape!=features.shape:
        raise ValueError('Incorrect raw feature/mask shape')
    if not torch.isfinite(features).all() or not torch.isfinite(mask).all():
        raise ValueError('Nonfinite cache input')
    if not torch.all((mask==0)|(mask==1)):
        raise ValueError('Cache mask is not binary')


@contextmanager
def _preserve_rng():
    # Cache construction may iterate a temporary DataLoader; callers must not
    # lose its base-seed draw from a live training RNG sequence.
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])
    try:yield
    finally:
        random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
        if state[3]:torch.cuda.set_rng_state_all(state[3])


def _archive_order(archive,expected_samples):
    """Read uncompressed tar headers once, seeking over all payloads."""
    order=[];offsets={};current=None;extensions=set();count=0
    with tarfile.open(str(archive),mode='r:') as stream:
        while True:
            member=stream.next()
            if member is None:break
            if not member.isfile():continue
            name=Path(member.name)
            if name.name!=member.name or name.suffix not in ('.pt','.pkl','.xml'):
                raise ValueError('Unexpected source archive member: '+member.name)
            key=name.stem
            if not key.isdigit():raise ValueError('Original split requires numeric archive keys')
            if key!=current:
                if current is not None and extensions!={'.pt','.pkl','.xml'}:
                    raise ValueError('Incomplete or noncontiguous archive sample '+current)
                current=key;extensions=set()
            if name.suffix in extensions:raise ValueError('Duplicate source member '+member.name)
            extensions.add(name.suffix)
            if name.suffix=='.pt':
                if key in offsets:raise ValueError('Repeated archive key '+key)
                order.append(key);offsets[key]=(member.offset_data,member.size)
            count+=1
            # Avoid retaining 1.5 million TarInfo objects. .next() uses its byte
            # offset; no member lookup or stream-mode payload read is needed.
            stream.members.clear()
    if extensions!={'.pt','.pkl','.xml'}:raise ValueError('Final source sample is incomplete')
    if len(order)!=expected_samples or count!=3*expected_samples:
        raise ValueError('Archive sample/member count differs from expected dataset')
    return order,offsets


def _first_complete_epoch(index_path,expected_batches,batch_size,expected_train):
    rows=[];epoch=None
    with Path(index_path).open() as handle:
        for line in handle:
            if not line.endswith('\n'):break  # Live writer may own the final partial line.
            row=json.loads(line)
            iteration=int(row['iteration']);candidate_epoch=int(row['epoch'])
            if iteration==0:rows=[];epoch=candidate_epoch
            if epoch!=candidate_epoch or iteration!=len(rows):
                rows=[];epoch=None;continue
            rows.append(row)
            if len(rows)==expected_batches:
                sizes=[int(r['sample_count']) for r in rows]
                if sum(sizes)==expected_train and all(n==batch_size for n in sizes[:-1]):
                    return rows
                rows=[];epoch=None
    raise ValueError('No complete recorded training epoch with the requested batch boundaries')


def _payload_hashes(selected_manifest,archive_id_mapping,wanted):
    if bool(selected_manifest)!=bool(archive_id_mapping):
        raise ValueError('Provide selected_manifest and archive_id_mapping together')
    if not selected_manifest:return None,None
    needed={};wanted=set(wanted)
    with Path(archive_id_mapping).open() as handle:
        for line in handle:
            row=json.loads(line);key=str(row['archive_id'])
            if key in wanted:needed[str(row['body_id'])]=key
    if len(needed)!=len(wanted):raise ValueError('Archive ID mapping lacks validation samples')
    result={}
    with Path(selected_manifest).open() as handle:
        for line in handle:
            row=json.loads(line);key=needed.get(str(row['body_id']))
            if key is not None:result[key]=row['vector_sha256']
    if len(result)!=len(wanted):raise ValueError('Selected manifest lacks validation payload hashes')
    return result,{'selected_manifest':str(Path(selected_manifest).resolve()),
                   'selected_manifest_sha256':_sha(selected_manifest),
                   'archive_id_mapping':str(Path(archive_id_mapping).resolve()),
                   'archive_id_mapping_sha256':_sha(archive_id_mapping)}


def _save_batch(cache_root,split,number,keys,features,mask,source=None):
    keys=[str(k) for k in keys]
    features=features.detach().cpu().contiguous();mask=mask.detach().cpu().contiguous()
    _check_raw(keys,features,mask)
    digest,header=_raw_digest(keys,features,mask)
    relative=split+'/batch_'+format(number,'06d')+'.pt';path=Path(cache_root)/relative
    if path.exists():
        payload=torch.load(str(path),map_location='cpu',weights_only=True)
        existing,_=_raw_digest(payload['keys'],payload['features'],payload['mask'])
        if existing!=digest or payload.get('content_sha256')!=digest:
            raise ValueError('Existing cache batch differs; refusing overwrite '+str(path))
    else:
        _publish({'format':FORMAT,'keys':keys,'features':features,'mask':mask,
                  'content_sha256':digest},path,tensor=True)
    return {'batch':number,'file':relative,'file_sha256':_sha(path),'content_sha256':digest,
            'sample_count':len(keys),'keys':keys,'tensor_specs':header['tensors'],'source':source}


def build_cache(archive,step_record_dir,cache_root,batch_size=4096,expected_samples=500000,
                expected_archive_sha256=None,unpacked_dir=None,selected_manifest=None,archive_id_mapping=None):
    """Build exact train/validation batch files without modifying source assets.

    Training values are taken from the first complete recorded epoch, verified
    against recorder hashes and the source tar's complete ordered key sequence.
    Validation values are read from unpacked selected PTs, with their bytes
    checked against selection manifests or random-access tar offsets.
    """
    archive=Path(archive).resolve();step_record_dir=Path(step_record_dir).resolve()
    cache_root=Path(cache_root).resolve();cache_root.mkdir(parents=True,exist_ok=True)
    if batch_size<=0 or expected_samples<=0:raise ValueError('Invalid cache size')
    started=time.time()
    with (cache_root/'build.lock').open('a') as lock,_preserve_rng():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        archive_hash=_sha(archive)
        if expected_archive_sha256 and archive_hash!=expected_archive_sha256:
            raise ValueError('Source archive SHA256 mismatch')
        if (cache_root/'manifest.json').exists():
            manifest=json.loads((cache_root/'manifest.json').read_text())
            if manifest['source_archive']['sha256']!=archive_hash or manifest['batch_size']!=batch_size:
                raise ValueError('Existing cache belongs to different data/batch size')
            if manifest['source_archive']['sample_count']!=expected_samples:
                raise ValueError('Existing cache sample count differs')
            for split in ('train','validation'):
                CachedBatchDataset(cache_root,split,ram_cache=False,expected_archive_sha256=archive_hash,
                                   expected_batch_size=batch_size)
            return manifest
        order,offsets=_archive_order(archive,expected_samples)
        train_keys=[k for k in order if int(k)%10!=0]
        validation_keys=[k for k in order if int(k)%10==0]
        expected_batches=(len(train_keys)+batch_size-1)//batch_size
        recorded=_first_complete_epoch(step_record_dir/'index.jsonl',expected_batches,batch_size,len(train_keys))
        # The full epoch checkpoint binds the recorded run to the same input tar.
        epoch_checkpoint=step_record_dir.parent/'last_training_state.pt'
        checkpoint_proof=None
        if epoch_checkpoint.exists():
            checkpoint=torch.load(str(epoch_checkpoint),map_location='cpu',weights_only=False)
            identity=checkpoint.get('data_identity',{})
            if identity.get('sha256')!=archive_hash:
                raise ValueError('Recorded epoch checkpoint came from a different source archive')
            if int(checkpoint['args']['batch_size'])!=batch_size:
                raise ValueError('Recorded checkpoint batch size differs')
            if int(checkpoint['completed_epochs'])<int(recorded[0]['epoch'])-int(checkpoint.get('epoch_offset',0)):
                raise ValueError('Recorded epoch has not completed in the training checkpoint')
            checkpoint_proof={'path':str(epoch_checkpoint),'archive_sha256':identity['sha256'],
                              'completed_epochs':checkpoint['completed_epochs']}
            del checkpoint
        from vae.step_recording import _batch_digest,TENSOR_FIELDS
        splits={'train':[],'validation':[]};position=0
        for number,row in enumerate(recorded):
            path=Path(row.get('batch_cache_path',row['data_path']))
            if not path.is_file():path=Path(row['data_path'])
            if _sha(path)!=row['data_file_sha256']:raise ValueError('Recorded batch file SHA changed')
            payload=torch.load(str(path),map_location='cpu',weights_only=True)
            content,_=_batch_digest(payload['keys'],{k:payload[k].contiguous() for k in TENSOR_FIELDS})
            if content!=row['data_content_sha256'] or payload.get('content_sha256')!=content:
                raise ValueError('Recorded input content hash changed')
            keys=[str(k) for k in payload['keys']]
            if keys!=train_keys[position:position+len(keys)]:
                raise ValueError('Recorded training order differs from actual source tar headers')
            if len(keys)!=int(row['sample_count']):raise ValueError('Recorded batch size differs')
            splits['train'].append(_save_batch(cache_root,'train',number,keys,payload['features'],payload['mask'],
                source={'record_global_step':row['global_step'],'record_epoch':row['epoch'],
                        'record_iteration':row['iteration'],'record_data_file':str(path),
                        'record_file_sha256':row['data_file_sha256'],'record_content_sha256':content}))
            position+=len(keys)
        if position!=len(train_keys):raise ValueError('Incomplete training batch coverage')
        expected_payloads,selection_proof=_payload_hashes(selected_manifest,archive_id_mapping,validation_keys)
        unpacked=Path(unpacked_dir).resolve() if unpacked_dir else None
        # One file descriptor supports optional source-offset verification; no
        # tar parsing, source extraction, or unselected .pt decode occurs here.
        with archive.open('rb') as source_file:
            for number,start in enumerate(range(0,len(validation_keys),batch_size)):
                samples=[]
                for key in validation_keys[start:start+batch_size]:
                    offset,size=offsets[key]
                    if unpacked:
                        value=(unpacked/(key+'.pt')).read_bytes()
                        expected=(expected_payloads or {}).get(key)
                        if expected is None:
                            source_file.seek(offset);expected=hashlib.sha256(source_file.read(size)).hexdigest()
                        if len(value)!=size or hashlib.sha256(value).hexdigest()!=expected:
                            raise ValueError('Unpacked selected tensor differs from source '+key)
                    else:
                        source_file.seek(offset);value=source_file.read(size)
                    import io
                    tensor=torch.load(io.BytesIO(value),map_location='cpu',weights_only=True)
                    if not isinstance(tensor,torch.Tensor) or list(tensor.shape)!=[11,28]:
                        raise ValueError('Invalid source tensor shape '+key)
                    samples.append((key,tensor[:,:14],tensor[:,14:]))
                keys,features,mask=default_collate(samples)
                splits['validation'].append(_save_batch(cache_root,'validation',number,keys,features,mask,
                    source={'kind':'unpacked_selected' if unpacked else 'source_tar_offset',
                            'payload_hash_verification':'selected_manifest' if expected_payloads else 'source_tar_offset'}))
        manifest={'format':FORMAT,'created_unix':time.time(),'batch_size':batch_size,'split_modulus':10,
            'source_archive':{'path':str(archive),'bytes':archive.stat().st_size,'sha256':archive_hash,
                              'sample_count':len(order),'ordered_keys_sha256':_keys_hash(order),
                              'order_method':'seekable tar header sample order; no key sorting assumption'},
            'recorded_epoch':{'index_path':str(step_record_dir/'index.jsonl'),'epoch':recorded[0]['epoch'],
                              'first_global_step':recorded[0]['global_step'],'last_global_step':recorded[-1]['global_step'],
                              'checkpoint_proof':checkpoint_proof},
            'unpacked_dir':str(unpacked) if unpacked else None,'selection_proof':selection_proof,
            'train':{'sample_count':len(train_keys),'batch_count':len(splits['train']),
                     'ordered_keys_sha256':_keys_hash(train_keys),'batches':splits['train']},
            'validation':{'sample_count':len(validation_keys),'batch_count':len(splits['validation']),
                          'ordered_keys_sha256':_keys_hash(validation_keys),'batches':splits['validation']},
            'raw_dtype_policy':'Preserve exact recorded/source raw tensor dtype and bytes',
            'preprocessing_policy':'Original training still performs float/device/mask/one-hot steps',
            'loader_rng_policy':'DataLoader batch_size=None,num_workers=0,generator=None draws original base_seed each iteration',
            'source_files_modified':False,'build_seconds':time.time()-started}
        _publish(manifest,cache_root/'manifest.json')
        return manifest


class CachedBatchDataset(Dataset):
    """Immutable-by-contract raw batches; the original trainer never writes in place."""
    def __init__(self,cache_root,split,ram_cache=True,expected_archive_sha256=None,expected_batch_size=None):
        self.root=Path(cache_root).resolve()
        manifest=json.loads((self.root/'manifest.json').read_text())
        if manifest.get('format')!=FORMAT:raise ValueError('Unknown VAE batch cache format')
        if expected_archive_sha256 and manifest['source_archive']['sha256']!=expected_archive_sha256:
            raise ValueError('Cache belongs to a different source archive')
        if expected_batch_size is not None and manifest['batch_size']!=expected_batch_size:
            raise ValueError('Cache batch boundaries differ from requested training batch size')
        if split not in ('train','validation'):raise ValueError('Unknown split '+str(split))
        self.manifest=manifest;self.split=split;self.entries=manifest[split]['batches'];self.cached=[] if ram_cache else None
        keys=[]
        for number,entry in enumerate(self.entries):
            if entry['batch']!=number:raise ValueError('Cache batch order is inconsistent')
            batch=self._load(entry)
            keys.extend(batch[0])
            if ram_cache:self.cached.append(batch)
        expected=manifest[split]
        if len(keys)!=expected['sample_count'] or len(set(keys))!=len(keys) or _keys_hash(keys)!=expected['ordered_keys_sha256']:
            raise ValueError('Cache sample keys/count/order differ from split proof')
        if len(self.entries)!=expected['batch_count']:raise ValueError('Cache batch count differs')

    def _load(self,entry):
        path=(self.root/entry['file']).resolve()
        if self.root not in path.parents:raise ValueError('Unsafe cache path')
        if _sha(path)!=entry['file_sha256']:raise ValueError('Cache file SHA changed '+str(path))
        payload=torch.load(str(path),map_location='cpu',weights_only=True)
        keys=[str(k) for k in payload['keys']];features=payload['features'];mask=payload['mask']
        _check_raw(keys,features,mask)
        digest,_=_raw_digest(keys,features,mask)
        if keys!=entry['keys'] or digest!=entry['content_sha256'] or payload.get('content_sha256')!=digest:
            raise ValueError('Cache ordered tensor content changed')
        if len(keys)!=entry['sample_count']:raise ValueError('Cache batch length changed')
        return [tuple(keys),features,mask]

    def __len__(self):return len(self.entries)

    def __getitem__(self,index):
        return self.cached[index] if self.cached is not None else self._load(self.entries[index])


def _identity(value):return value


def make_cached_loader(cache_root,split,ram_cache=True,expected_archive_sha256=None,expected_batch_size=None):
    dataset=CachedBatchDataset(cache_root,split,ram_cache=ram_cache,
        expected_archive_sha256=expected_archive_sha256,expected_batch_size=expected_batch_size)
    # A real DataLoader, rather than a Python list, preserves the original one
    # global Torch base-seed draw per iterator. SequentialSampler draws no RNG.
    return DataLoader(dataset,batch_size=None,num_workers=0,collate_fn=_identity)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    build=sub.add_parser('build')
    build.add_argument('--archive',required=True)
    build.add_argument('--step-record-dir',required=True)
    build.add_argument('--cache-root',required=True)
    build.add_argument('--batch-size',type=int,default=4096)
    build.add_argument('--expected-samples',type=int,default=500000)
    build.add_argument('--archive-sha256')
    build.add_argument('--unpacked-dir')
    build.add_argument('--selected-manifest')
    build.add_argument('--archive-id-mapping')
    verify=sub.add_parser('verify')
    verify.add_argument('--cache-root',required=True)
    verify.add_argument('--archive-sha256')
    verify.add_argument('--batch-size',type=int)
    args=parser.parse_args()
    if args.command=='build':
        manifest=build_cache(args.archive,args.step_record_dir,args.cache_root,args.batch_size,
            args.expected_samples,args.archive_sha256,args.unpacked_dir,args.selected_manifest,args.archive_id_mapping)
        print(json.dumps({'completed':True,'cache_root':str(Path(args.cache_root).resolve()),
            'archive_sha256':manifest['source_archive']['sha256'],'build_seconds':manifest['build_seconds'],
            'train_samples':manifest['train']['sample_count'],'train_batches':manifest['train']['batch_count'],
            'validation_samples':manifest['validation']['sample_count'],'validation_batches':manifest['validation']['batch_count']}))
    else:
        result={}
        for split in ('train','validation'):
            dataset=CachedBatchDataset(args.cache_root,split,ram_cache=False,
                expected_archive_sha256=args.archive_sha256,expected_batch_size=args.batch_size)
            result[split]={'batches':len(dataset),'samples':dataset.manifest[split]['sample_count']}
        print(json.dumps({'verified':True,'splits':result}))

if __name__=='__main__':main()
