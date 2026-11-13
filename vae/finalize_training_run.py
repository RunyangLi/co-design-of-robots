"""Verify saved training/audit artifacts and publish an honest completion record."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n');handle.flush();os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--reconstruction-dir', help='Optional explicit audit directory for isolated verification.')
    args = parser.parse_args()
    assert Path(args.run_name).name == args.run_name
    checkpoint = ROOT/'vae/checkpoints'/args.run_name
    state = torch.load(str(checkpoint/'last_training_state.pt'), map_location='cpu', weights_only=False)
    assert state['format'] == 'loki_vae_full_training_state_v1'
    assert state['completed_epochs'] == args.epochs
    assert state['provenance']['initialization'] == 'random'
    metrics = [json.loads(line) for line in (checkpoint/'epoch_metrics.jsonl').read_text().splitlines()]
    assert [row['segment_epoch'] for row in metrics] == list(range(1, args.epochs+1))
    recording = checkpoint/'step_records'
    summary = json.loads((recording/'summary.json').read_text())
    assert summary['step_recording_completed']
    assert summary['record_count'] >= state['optimizer_steps']
    index = recording/'index.jsonl'
    assert sha(index) == summary['index_sha256']
    count = 0
    epochs = Counter()
    with index.open() as handle:
        for line in handle:
            row = json.loads(line)
            weight = Path(row['checkpoint_path'])
            batch = Path(row['data_path'])
            assert weight.is_file() and weight.stat().st_size == row['checkpoint_bytes']
            assert batch.is_file() and batch.stat().st_size == row['data_file_bytes']
            assert os.path.samefile(batch, row['batch_cache_path'])
            count += 1
            epochs[row['epoch']] += 1
    assert count == summary['record_count']
    artifacts = {}
    for name in ['model.pt', 'encoder.pt', 'decoder.pt', 'train_z.npy',
                 'train_z_mu.npy', 'train_z_sigma.npy', 'initial_training_state.pt',
                 'recons_loss_plot.png', 'num_loss_plot.png', 'category_loss_plot.png',
                 'bianry_loss_plot.png', 'depth_loss_plot.png']:
        path = checkpoint/name
        assert path.is_file() and path.stat().st_size > 0, str(path)
        artifacts[name] = dict(path=str(path), bytes=path.stat().st_size)
        if path.suffix == '.npy':
            array = np.load(str(path), mmap_mode='r')
            assert array.shape[1:] == (11, 32)
            artifacts[name]['shape'] = list(array.shape)
    # Preserve both the last update and the best validated model distinctly.
    last_weights = checkpoint/'last_model.pt'
    if not last_weights.exists():
        temporary = last_weights.with_suffix('.pt.tmp')
        torch.save(state['model_state'], str(temporary))
        os.replace(str(temporary), str(last_weights))
    restored = torch.load(str(last_weights), map_location='cpu', weights_only=True)
    assert all(torch.equal(restored[key], value) for key,value in state['model_state'].items())
    audit_path = (Path(args.reconstruction_dir).resolve() if args.reconstruction_dir
                  else checkpoint/'reconstruction_test_10')/'manifest.json'
    audit = json.loads(audit_path.read_text())
    assert audit['completed'] and audit['samples'] == 10 and audit['all_requested_samples_retained']
    assert (audit_path.parent/'comparison_grid.png').is_file()
    for record in audit['records']:
        folder = audit_path.parent/('sample_'+record['key'])
        assert (folder/'comparison.png').is_file()
        assert (folder/'model_outputs.pt').is_file()
        assert (folder/'input.xml').is_file()
    result = dict(completed=True, status='completed', run_name=args.run_name,
                  epochs_completed=args.epochs, optimizer_steps=state['optimizer_steps'],
                  per_step_records=count, per_epoch_record_counts=dict(epochs),
                  all_step_weight_and_data_files_exist=True,
                  per_step_hashes_verified_when_written=True,
                  index_sha256=summary['index_sha256'],
                  training_from_random_initialization=True,
                  best_model=str(checkpoint/'model.pt'), last_model=str(last_weights),
                  epoch_state=str(checkpoint/'last_training_state.pt'),
                  artifacts=artifacts, reconstruction_manifest=str(audit_path),
                  reconstruction_samples=10, valid_reconstructions=audit['valid_outputs'],
                  invalid_reconstructions=audit['invalid_outputs'],
                  completed_unix=time.time())
    run_state = ROOT/'run_logs/vae_training'/args.run_name
    run_state.mkdir(parents=True, exist_ok=True)
    atomic_json(run_state/'completion.json', result)
    atomic_json(checkpoint/'run_complete.json', result)
    current = ROOT/'run_logs/vae_training/current.json'
    if current.exists():
        metadata = json.loads(current.read_text())
        if metadata.get('run_name') == args.run_name:
            metadata.update(status='completed', observed_epoch=args.epochs, pid=None,
                            completion_record=str(run_state/'completion.json'), last_verified_unix=time.time())
            atomic_json(current, metadata)
    print(json.dumps(dict(completed=True, epochs=args.epochs, optimizer_steps=state['optimizer_steps'],
                         saved_step_records=count, reconstruction_samples=10)), flush=True)


if __name__ == '__main__':
    main()
