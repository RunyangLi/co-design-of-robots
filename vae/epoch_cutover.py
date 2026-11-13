"""Stop only this trainer at a verified complete epoch for lossless migration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import torch

ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    temporary = Path(str(path)+'.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n');handle.flush();os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identical(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(identical(x,y) for x,y in zip(a,b))
    return a == b


def tail_record(path):
    with Path(path).open('rb') as handle:
        handle.seek(max(0, Path(path).stat().st_size-32768))
        lines = handle.read().splitlines()
    return json.loads(lines[-1])


def main():
    def interrupted(signum, frame):
        raise InterruptedError('Epoch cutover cancelled; release any frozen trainer')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--receipt-dir', required=True)
    parser.add_argument('--timeout-seconds', type=float, default=600)
    args = parser.parse_args()
    metadata = json.loads((ROOT/'run_logs/vae_training/current.json').read_text())
    assert metadata['run_name'] == args.run_name
    pid = int(metadata['pid'])
    process = Path('/proc')/str(pid)
    identity = (process/'stat').read_text().split()[21]
    command = (process/'cmdline').read_bytes()
    assert b'vae/train.py' in command and args.run_name.encode() in command
    assert metadata['service'] in (process/'cgroup').read_text()
    checkpoint = Path(metadata['checkpoint_directory'])
    records = checkpoint/'step_records'
    state_path = checkpoint/'last_training_state.pt'
    cache = checkpoint/'data_cache/manifest.json'
    assert cache.is_file(), 'Prepare and validate the cache before stopping the trainer'
    receipt_dir = Path(args.receipt_dir).resolve()
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt = receipt_dir/'cutover.json'
    previous = state_path.stat().st_mtime_ns
    deadline = time.monotonic()+args.timeout_seconds
    frozen = False
    killed = False
    atomic_json(receipt, dict(status='waiting_for_next_complete_epoch', pid=pid,
                             service=metadata['service'], started_unix=time.time()))
    try:
        while time.monotonic() < deadline:
            assert (process/'stat').read_text().split()[21] == identity, 'Trainer PID changed'
            current = state_path.stat().st_mtime_ns
            if current == previous:
                time.sleep(.025)
                continue
            previous = current
            os.kill(pid, signal.SIGSTOP)
            frozen = True
            for _ in range(100):
                if (process/'stat').read_text().split()[2] in ('T','t'):
                    break
                time.sleep(.005)
            assert (process/'stat').read_text().split()[2] in ('T','t')
            state = torch.load(str(state_path), map_location='cpu', weights_only=False)
            progress = json.loads((records/'progress.json').read_text())
            index = tail_record(records/'index.jsonl')
            epoch = int(state['completed_epochs'])
            steps = int(state['optimizer_steps'])
            per_epoch = (metadata['train_samples']+metadata['batch_size']-1)//metadata['batch_size']
            maximum_weights = max(int(p.stem.split('_')[1]) for p in (records/'checkpoints').glob('step_*.pt'))
            maximum_data = max(int(p.stem.split('_')[1]) for p in (records/'data').glob('step_*.pt'))
            temporary = list((records/'checkpoints').glob('*.tmp.*'))+list((records/'data').glob('*.tmp.*'))
            clean = (steps == epoch*per_epoch == progress['global_step'] == index['global_step']
                     == maximum_weights == maximum_data and not temporary
                     and state['samples_seen'] == epoch*metadata['train_samples']
                     and index['epoch'] == epoch and index['iteration'] == per_epoch-1
                     and index['sample_count'] == metadata['train_samples']-(per_epoch-1)*metadata['batch_size'])
            if not clean:
                os.kill(pid, signal.SIGCONT);frozen=False
                print(json.dumps(dict(status='missed_clean_boundary_waiting_next', epoch=epoch,
                                      state_steps=steps, recorded_step=progress['global_step'])), flush=True)
                continue
            last = torch.load(index['checkpoint_path'], map_location='cpu', weights_only=True)
            assert identical(state['model_state'], last['model_state_dict'])
            assert identical(state['optimizer_state'], last['optimizer_state_dict'])
            assert state['epoch_metrics'][-1]['segment_epoch'] == epoch
            assert state['last_recorded_global_step'] == steps
            if epoch >= metadata['epochs']:
                os.kill(pid, signal.SIGCONT);frozen=False
                raise RuntimeError('Training has finished; leave its postprocessing running')
            snapshot = receipt_dir/('epoch_'+str(epoch)+'_training_state.pt')
            shutil.copy2(str(state_path), str(snapshot))
            assert sha(snapshot) == sha(state_path)
            result = dict(status='verified_epoch_boundary', run_name=args.run_name,
                          trainer_pid=pid, service=metadata['service'], completed_epochs=epoch,
                          optimizer_steps=steps, samples_seen=state['samples_seen'],
                          recorded_step=progress['global_step'], model_and_adam_match_last_step=True,
                          no_committed_steps_rolled_back=True, all_step_files_retained=True,
                          uncommitted_GPU_computation_not_observable=True,
                          checkpoint=str(snapshot), checkpoint_sha256=sha(snapshot),
                          cache_manifest=str(cache), cache_manifest_sha256=sha(cache),
                          verified_unix=time.time())
            atomic_json(receipt, result)
            # Queue termination while stopped; deliver it before Python can
            # run another update. The old trainer has default SIGTERM handling.
            os.kill(pid, signal.SIGTERM)
            os.kill(pid, signal.SIGCONT)
            frozen=False;killed=True
            subprocess.run(['systemctl','--user','stop',metadata['service']], check=True)
            assert not process.exists()
            result.update(status='old_trainer_stopped_at_verified_epoch', stopped_unix=time.time())
            atomic_json(receipt, result)
            print(json.dumps(result), flush=True)
            return
        raise TimeoutError('No clean complete epoch reached; original training was left running')
    finally:
        if frozen and not killed:
            try:os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:pass


if __name__ == '__main__':
    main()
