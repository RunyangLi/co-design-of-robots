"""Lossless after-update VAE step checkpoints and shared real-batch records.

No training, initialization, sampling, clipping, device changes, or RNG draws
occur here. Every step has its own loadable checkpoint and loadable batch path.
Identical keys/tensor bytes share a batch-cache inode through hard links.
This records full state; it does not promise arbitrary-step DataLoader replay.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time

import numpy as np
import torch

FORMAT_VERSION = 1
TENSOR_FIELDS = ('features', 'mask', 'input_num', 'input_depth')
STEP_PATTERN = re.compile(r'^step_(\d+)\.pt$')


class StepRecordingSpaceError(RuntimeError):
    pass


def _json_value(value):
    if isinstance(value, torch.Tensor):
        detached = value.detach().cpu()
        return _json_value(detached.item() if detached.numel() == 1 else detached.tolist())
    if isinstance(value, np.ndarray): return _json_value(value.tolist())
    if isinstance(value, np.generic): return _json_value(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, dict): return {str(k): _json_value(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return 'NaN' if math.isnan(value) else ('Infinity' if value > 0 else '-Infinity')
    if value is None or isinstance(value, (str,int,float,bool)): return value
    raise TypeError('Unsupported metadata type: '+type(value).__name__)


def _cpu_state(value):
    if isinstance(value, torch.Tensor): return value.detach().to('cpu').clone()
    if isinstance(value, OrderedDict):
        result = OrderedDict((k,_cpu_state(v)) for k,v in value.items())
        if hasattr(value,'_metadata'): result._metadata = copy.deepcopy(value._metadata)
        return result
    if isinstance(value, dict): return {k:_cpu_state(v) for k,v in value.items()}
    if isinstance(value, list): return [_cpu_state(v) for v in value]
    if isinstance(value, tuple): return tuple(_cpu_state(v) for v in value)
    if isinstance(value, np.ndarray): return value.copy()
    return copy.deepcopy(value)


def capture_rng_state():
    """Read all active RNGs without initializing CUDA or drawing random values."""
    numpy_state = np.random.get_state()
    cuda_initialized = torch.cuda.is_initialized()
    return {
        'python': random.getstate(),
        'numpy': {'algorithm':numpy_state[0], 'keys':numpy_state[1].tolist(),
                  'position':int(numpy_state[2]), 'has_gauss':int(numpy_state[3]),
                  'cached_gaussian':float(numpy_state[4])},
        'torch_cpu':torch.get_rng_state().clone(),
        'torch_cuda': [s.clone() for s in torch.cuda.get_rng_state_all()] if cuda_initialized else [],
        'cuda_initialized':cuda_initialized,
    }


def restore_rng_state(state):
    """Explicit helper for callers; recording never invokes this function."""
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n['algorithm'],np.asarray(n['keys'],dtype=np.uint32),
                         n['position'],n['has_gauss'],n['cached_gaussian']))
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda']:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def _sha_file(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024), b''): result.update(block)
    return result.hexdigest()


def _tensor_bytes(tensor):
    # uint8 view also supports bfloat16 without NumPy dtype conversion.
    return tensor.reshape(-1).view(torch.uint8).numpy().tobytes(order='C')


def _batch_digest(keys, tensors):
    header = {'format_version':FORMAT_VERSION, 'keys':keys,
              'tensors':{k:{'shape':list(tensors[k].shape),'dtype':str(tensors[k].dtype)}
                         for k in TENSOR_FIELDS}}
    result = hashlib.sha256(json.dumps(header,sort_keys=True,separators=(',',':')).encode())
    for name in TENSOR_FIELDS:
        payload = _tensor_bytes(tensors[name])
        result.update(name.encode()+b'\0')
        result.update(len(payload).to_bytes(8,'little'))
        result.update(payload)
    return result.hexdigest(),header


def _sync_directory(path):
    descriptor = os.open(str(path),os.O_RDONLY | getattr(os,'O_DIRECTORY',0))
    try: os.fsync(descriptor)
    finally: os.close(descriptor)


def _publish_torch_no_replace(value, path):
    """Publish a complete file atomically, refusing to overwrite prior data."""
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp.'+str(os.getpid())+'.'+str(time.time_ns()))
    with temporary.open('xb') as handle:
        torch.save(value,handle)
        handle.flush();os.fsync(handle.fileno())
    os.link(str(temporary),str(path))  # Atomic create; never overwrites old bytes.
    temporary.unlink()              # Only our temporary link; final bytes persist.
    _sync_directory(path.parent)


def _publish_json_no_replace(value,path):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp.'+str(os.getpid())+'.'+str(time.time_ns()))
    with temporary.open('x') as handle:
        json.dump(_json_value(value),handle,ensure_ascii=False,indent=2,allow_nan=False)
        handle.write('\n');handle.flush();os.fsync(handle.fileno())
    os.link(str(temporary),str(path));temporary.unlink();_sync_directory(path.parent)


class StepRecorder:
    def __init__(self, output_dir, min_free_gb=20):
        self.output_dir = Path(output_dir).resolve()
        if not math.isfinite(float(min_free_gb)) or float(min_free_gb) < 0:
            raise ValueError('min_free_gb must be finite and nonnegative')
        self.min_free_bytes = int(float(min_free_gb)*1024**3)
        self.output_dir.mkdir(parents=True,exist_ok=True)
        self._lock = (self.output_dir/'recorder.lock').open('a')
        try:fcntl.flock(self._lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close();raise RuntimeError('Another StepRecorder owns '+str(self.output_dir))
        self.checkpoint_dir = self.output_dir/'checkpoints'
        self.data_dir = self.output_dir/'data'
        self.cache_dir = self.output_dir/'batch_cache'
        for directory in (self.checkpoint_dir,self.data_dir,self.cache_dir):directory.mkdir(exist_ok=True)
        self.index_path = self.output_dir/'index.jsonl'
        self._cache = {}
        self._control = {}
        self._closed = False
        self._final_result = None
        self._records_this_process = 0
        self._record_count = 0
        self._last_global_step = 0
        self._samples_recorded = 0
        self._last_row = None
        self._started = time.time()
        if self.index_path.exists():
            with self.index_path.open() as handle:
                for line_no,line in enumerate(handle,1):
                    try:row=json.loads(line)
                    except json.JSONDecodeError as error:
                        raise RuntimeError('Index has an incomplete/corrupt line; prior bytes preserved: line '+str(line_no)) from error
                    step=int(row['global_step'])
                    if step <= self._last_global_step:raise RuntimeError('Step index is not strictly increasing')
                    self._last_global_step=step;self._record_count+=1
                    self._samples_recorded+=int(row.get('sample_count',0));self._last_row=row
        maximum=self._last_global_step
        for directory in (self.checkpoint_dir,self.data_dir):
            for path in directory.glob('step_*.pt'):
                match=STEP_PATTERN.match(path.name)
                if match:maximum=max(maximum,int(match.group(1)))
        # Orphan files left by a crash consume their number; never overwrite them.
        self._next_step=maximum+1
        metadata=self.output_dir/'format.json'
        if not metadata.exists():
            _publish_json_no_replace({
                'format_version':FORMAT_VERSION,'checkpoint_timing':'after optimizer update',
                'epoch_convention':'caller supplied; current trainer uses human epoch1..500',
                'iteration_convention':'caller supplied; current trainer uses zero-based batch index',
                'global_step_convention':'monotonic record identifier; preserved branches can create gaps or repeat epoch/iteration after epoch-level recovery',
                'batch_storage':'Lossless exact content cache plus one hard-linked directly loadable data file per step',
                'batch_fields':list(TENSOR_FIELDS),'numeric_nonfinite_json_encoding':'NaN/Infinity/-Infinity strings',
                'batch_identity':'exact ordered sample keys + all four tensor dtypes, shapes and original bytes; no rounding or lossy compression',
                'per_step_data_direct_load':'torch.load(data_path, map_location=cpu, weights_only=True)',
                'arbitrary_step_dataloader_resume_guaranteed':False,
                'never_overwrite_prior_checkpoints_or_data':True,
                'implementation_sha256':_sha_file(Path(__file__)),
            },metadata)
        else:
            if json.loads(metadata.read_text())['format_version'] != FORMAT_VERSION:
                raise RuntimeError('Existing recorder format is incompatible')
        readme=self.output_dir/'README_ZH.md'
        if not readme.exists():
            text=('每个optimizer更新后保存checkpoints/step_*.pt：完整模型、Adam、scheduler、RNG和控制状态。\n'
                  '每步data/step_*.pt都是可直接torch.load(...,weights_only=True)读取的真实训练batch。\n'
                  'batch_cache仅对相同有序样本keys、tensor dtype/shape及原始字节完全相同的数据复用；\n'
                  '每步数据文件通过硬链接共享缓存inode，无损且每步都有独立路径，不删旧记录。\n'
                  'features/mask保留原WDS dtype和值；input_num/input_depth是实际forward输入。\n'
                  'index.jsonl逐步保存loss、LR、beta、路径和SHA256；progress.json只指向最新记录。\n'
                  'global_step是记录编号；epoch边界回退后旧branch保留，epoch/iteration可能重复。\n'
                  '这不是任意step的DataLoader无缝恢复保证；epoch级恢复由训练器管理。\n')
            temporary=readme.with_name(readme.name+'.tmp.'+str(os.getpid())+'.'+str(time.time_ns()))
            with temporary.open('x') as handle:
                handle.write(text);handle.flush();os.fsync(handle.fileno())
            os.link(str(temporary),str(readme));temporary.unlink();_sync_directory(readme.parent)

    @property
    def last_global_step(self):return self._last_global_step

    @property
    def next_global_step(self):return self._next_step

    def ensure_next_step_at_least(self, completed_optimizer_steps):
        """Advance numbering after epoch-level recovery; never reuse old files."""
        self._next_step=max(self._next_step,int(completed_optimizer_steps)+1)
        return self._next_step

    def update_control_state(self, **kwargs):
        # Preserve real float inf inside trusted torch checkpoints; JSON views
        # separately encode nonfinite scalars as explicit strings.
        self._control.update(_cpu_state(kwargs))

    def check_space(self, extra_bytes=0):
        available=shutil.disk_usage(self.output_dir).free
        if available < self.min_free_bytes+int(extra_bytes):
            raise StepRecordingSpaceError('Step recording stopped: free bytes '+str(available)+
                ' below '+str(self.min_free_bytes)+' byte reserve plus pending write '+str(extra_bytes))
        return available

    def _batch(self, keys, features, mask, input_num, input_depth):
        keys=[str(key) for key in keys]
        tensors={}
        for name,value in zip(TENSOR_FIELDS,(features,mask,input_num,input_depth)):
            if not isinstance(value,torch.Tensor) or value.layout != torch.strided:
                raise TypeError(name+' must be a dense torch Tensor')
            tensors[name]=value.detach().to('cpu').contiguous()
            if tensors[name].ndim == 0 or tensors[name].shape[0] != len(keys):
                raise ValueError(name+' batch size does not match sample keys')
        content_hash,header=_batch_digest(keys,tensors)
        cached=self._cache.get(content_hash)
        if cached is not None:
            state=cached['path'].stat()
            if state.st_size != cached['size'] or state.st_mtime_ns != cached['mtime_ns']:
                raise RuntimeError('Previously recorded cache file changed: '+str(cached['path']))
            return content_hash,cached,header
        path=self.cache_dir/(content_hash+'.pt')
        if path.exists():
            loaded=torch.load(str(path),map_location='cpu',weights_only=True)
            restored={name:loaded[name].contiguous() for name in TENSOR_FIELDS}
            actual,_=_batch_digest(loaded['keys'],restored)
            if actual != content_hash or loaded.get('content_sha256') != content_hash:
                raise RuntimeError('Existing batch-cache content/hash mismatch: '+str(path))
        else:
            size=sum(t.numel()*t.element_size() for t in tensors.values())
            self.check_space(size+1024*1024)
            _publish_torch_no_replace({'format_version':FORMAT_VERSION,'keys':keys,
               'content_sha256':content_hash,'tensor_specs':header['tensors'],**tensors},path)
        state=path.stat()
        cached={'path':path,'sha256':_sha_file(path),'size':state.st_size,'mtime_ns':state.st_mtime_ns}
        self._cache[content_hash]=cached
        return content_hash,cached,header

    def record(self, model, optimizer, scheduler, epoch, iteration, keys,
               features, mask, input_num, input_depth, losses, beta):
        if self._closed:raise RuntimeError('Cannot record after finalize')
        self.check_space()
        step=self._next_step
        data_path=self.data_dir/('step_'+format(step,'09d')+'.pt')
        checkpoint_path=self.checkpoint_dir/('step_'+format(step,'09d')+'.pt')
        if data_path.exists() or checkpoint_path.exists():
            raise RuntimeError('Refusing to overwrite a previous step: '+str(step))
        content_hash,cached,header=self._batch(keys,features,mask,input_num,input_depth)
        # Full state is captured after the caller's optimizer.step. CPU transfer,
        # tensor hashing and serialization never draw training RNG values.
        rng=capture_rng_state()
        model_state=_cpu_state(model.state_dict())
        optimizer_state=_cpu_state(optimizer.state_dict())
        scheduler_state=_cpu_state(scheduler.state_dict()) if scheduler is not None else None
        lr=[float(group['lr']) for group in optimizer.param_groups]
        loss_values=_json_value(losses)
        control=_cpu_state(self._control)
        control.update(beta=float(beta),learning_rates=lr)
        update_steps=sorted({int(state['step'].item() if isinstance(state['step'],torch.Tensor) else state['step'])
                      for state in optimizer_state.get('state',{}).values() if 'step' in state})
        tensor_size=sum(t.numel()*t.element_size() for t in model_state.values() if isinstance(t,torch.Tensor))
        tensor_size+=sum(v.numel()*v.element_size() for s in optimizer_state.get('state',{}).values() for v in s.values() if isinstance(v,torch.Tensor))
        self.check_space(tensor_size+1024*1024)
        os.link(str(cached['path']),str(data_path))
        _sync_directory(self.data_dir)
        payload={
            'format_version':FORMAT_VERSION,'recorded_after_optimizer_step':True,
            'global_step':step,'epoch':int(epoch),'iteration':int(iteration),
            'model_state_dict':model_state,'optimizer_state_dict':optimizer_state,
            'scheduler_state_dict':scheduler_state,'rng_state':rng,
            'model_training':bool(model.training),'control_state':control,
            'beta':float(beta),'learning_rates':lr,'losses':loss_values,
            'optimizer_update_step_values':update_steps,
            'sample_count':len(header['keys']),'data_path':str(data_path),
            'data_relative_path':str(data_path.relative_to(self.output_dir)),
            'batch_cache_path':str(cached['path']),'data_content_sha256':content_hash,
            'data_file_sha256':cached['sha256'],
            'arbitrary_step_dataloader_resume_guaranteed':False,
        }
        _publish_torch_no_replace(payload,checkpoint_path)
        checkpoint_hash=_sha_file(checkpoint_path)
        row={
            'format_version':FORMAT_VERSION,'global_step':step,'epoch':int(epoch),
            'iteration':int(iteration),'sample_count':len(header['keys']),
            'losses':loss_values,'learning_rates':lr,'lr':lr[0] if len(lr)==1 else lr,
            'beta':float(beta),'optimizer_update_step_values':update_steps,
            'step_checkpoint_path':str(checkpoint_path),'checkpoint_path':str(checkpoint_path),
            'data_path':str(data_path),'batch_cache_path':str(cached['path']),
            'checkpoint_sha256':checkpoint_hash,'data_content_sha256':content_hash,
            'data_file_sha256':cached['sha256'],'checkpoint_bytes':checkpoint_path.stat().st_size,
            'data_file_bytes':cached['size'],'data_is_hard_link':True,
            'recorded_unix':time.time(),
        }
        with self.index_path.open('a') as handle:
            handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
            handle.flush();os.fsync(handle.fileno())
        self._last_global_step=step;self._next_step=step+1
        self._record_count+=1;self._records_this_process+=1
        self._samples_recorded+=len(header['keys']);self._last_row=row
        self._write_progress('recording')
        return row

    def _write_progress(self,status,**extra):
        value=dict(self._last_row or {})
        value.update(status=status,scope='step_records_only',
                     samples_recorded=self._samples_recorded,
                     records_committed=self._record_count,
                     last_global_step=self._last_global_step,
                     next_global_step=self._next_step,
                     formal_training_completed_claimed=False,
                     updated_unix=time.time(),**extra)
        path=self.output_dir/'progress.json'
        temporary=path.with_name(path.name+'.tmp.'+str(os.getpid())+'.'+str(time.time_ns()))
        with temporary.open('x') as handle:
            json.dump(_json_value(value),handle,ensure_ascii=False,indent=2,allow_nan=False)
            handle.write('\n');handle.flush();os.fsync(handle.fileno())
        os.replace(str(temporary),str(path));_sync_directory(path.parent)

    def finalize(self):
        if self._final_result is not None:return self._final_result
        batch_files=list(self.cache_dir.glob('*.pt'))
        summary={
            'format_version':FORMAT_VERSION,'status':'step_recording_finalized',
            'scope':'step_records_only','step_recording_completed':True,
            'formal_training_completed_claimed':False,
            'samples_recorded':self._samples_recorded,
            'output_dir':str(self.output_dir),'record_count':self._record_count,
            'records_this_process':self._records_this_process,
            'last_global_step':self._last_global_step,'next_global_step':self._next_step,
            'unique_batch_cache_files':len(batch_files),
            'unique_batch_cache_bytes':sum(p.stat().st_size for p in batch_files),
            'checkpoint_files':sum(1 for _ in self.checkpoint_dir.glob('step_*.pt')),
            'data_hardlink_files':sum(1 for _ in self.data_dir.glob('step_*.pt')),
            'index_path':str(self.index_path),'index_sha256':_sha_file(self.index_path) if self.index_path.exists() else None,
            'started_unix':self._started,'finalized_unix':time.time(),
            'arbitrary_step_dataloader_resume_guaranteed':False,
            'prior_files_deleted':False,
        }
        path=self.output_dir/'summary.json'
        if path.exists():path=self.output_dir/('summary_'+format(self._last_global_step,'09d')+'_'+str(time.time_ns())+'.json')
        _publish_json_no_replace(summary,path)
        summary['summary_path']=str(path)
        self._write_progress('step_recording_finalized',summary_path=str(path))
        self._final_result=summary;self._closed=True
        fcntl.flock(self._lock,fcntl.LOCK_UN);self._lock.close()
        return summary

    def __del__(self):
        lock=getattr(self,'_lock',None)
        if lock is not None and not lock.closed:
            lock.close()  # Release only our process lock; never remove files.
