"""Read-only GPU/cgroup sampling and completed-work accounting for live jobs."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def text_file(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ''


def gpu_sample(index):
    fields = ['utilization.gpu', 'memory.used', 'memory.total', 'power.draw', 'temperature.gpu']
    result = subprocess.run(['nvidia-smi', '--id=' + str(index),
                             '--query-gpu=' + ','.join(fields), '--format=csv,noheader,nounits'],
                            text=True, capture_output=True, timeout=10, check=True)
    values = [float(value.strip()) for value in result.stdout.strip().split(',')]
    return dict(zip(['utilization_percent', 'memory_used_mib', 'memory_total_mib',
                     'power_watts', 'temperature_c'], values))


def cgroup_sample(cgroup):
    pairs = {}
    for line in text_file(cgroup / 'cpu.stat').splitlines():
        key, value = line.split()
        pairs[key] = int(value)
    memory = text_file(cgroup / 'memory.current')
    return {'cpu_usage_usec': pairs.get('usage_usec'),
            'cpu_throttled_usec': pairs.get('throttled_usec', 0),
            'memory_current_bytes': int(memory) if memory.isdigit() else None}


def completed_work(identifier, row):
    budget = row.get('budget') or {}
    per_iteration = budget.get('num_envs', 0) * budget.get('timesteps', 0)
    if not per_iteration:
        return None
    progress = row.get('training_progress') or {}
    checkpoint_steps = progress.get('completed_training_steps', 0)
    output = row.get('output_dir')
    if output:
        saved = read_json(Path(output) / 'training_progress.json', {})
        checkpoint_steps = max(checkpoint_steps, saved.get('completed_training_steps', 0))
    iteration = None
    path = Path(row['log'])
    try:
        size = path.stat().st_size
        with path.open('rb') as handle:
            offset = max(0, size - 65536, row.get('log_start_offset', 0))
            handle.seek(offset)
            tail = handle.read().decode(errors='replace')
        matches = re.findall(r'!!\s+(\d+)\s+(\d+)', tail)
        if matches:
            iteration = int(matches[-1][0])
    except OSError:
        pass
    # The banner is printed at the START of iteration i, proving that i
    # previous PPO updates finished. Checkpoint i proves i+1 completed updates.
    steps = max(checkpoint_steps, (iteration or 0) * per_iteration)
    return {'id': identifier, 'stage': row.get('stage'), 'pid': row.get('pid'),
            'completed_training_steps_lower_bound': steps,
            'completed_checkpoint_steps': checkpoint_steps,
            'latest_iteration_start_banner': iteration, 'steps_per_iteration': per_iteration,
            'status': row.get('status')}


def describe(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    return {'mean': statistics.mean(values), 'median': statistics.median(values),
            'min': min(values), 'max': max(values)} if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--duration', type=float, default=360)
    parser.add_argument('--interval', type=float, default=2)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / 'samples.jsonl'
    if target.exists():
        raise FileExistsError(str(target))
    cgroup = Path('/sys/fs/cgroup/user.slice/user-1002.slice/user@1002.service/app.slice/loki-reproduction-epoch191.service')
    started = time.monotonic()
    seen = set()
    rows = []
    with target.open('x', buffering=1) as handle:
        while True:
            moment = time.monotonic()
            state = read_json(args.run_dir / 'pipeline_state.json', {})
            seen.update(state.get('active_jobs', []))
            work = []
            for identifier in sorted(seen):
                record = state.get('jobs', {}).get(identifier)
                if record:
                    item = completed_work(identifier, record)
                    if item:
                        work.append(item)
            record = {'unix': time.time(), 'elapsed_seconds': moment - started,
                      'gpu': gpu_sample(args.gpu), 'cgroup': cgroup_sample(cgroup),
                      'active_jobs': state.get('active_jobs', []), 'work': work}
            handle.write(json.dumps(record, allow_nan=False) + '\n')
            rows.append(record)
            if len(rows) == 1 or len(rows) % 30 == 0:
                print(json.dumps({'label': args.label, 'samples': len(rows),
                                  'elapsed_seconds': round(record['elapsed_seconds'], 1),
                                  'active_jobs': len(record['active_jobs']),
                                  'gpu_util': record['gpu']['utilization_percent']}), flush=True)
            if moment - started >= args.duration:
                break
            time.sleep(max(0.05, args.interval - (time.monotonic() - moment)))
    elapsed = rows[-1]['unix'] - rows[0]['unix']
    first = {item['id']: item for item in rows[0]['work']}
    final = {item['id']: item for item in rows[-1]['work']}
    deltas = {}
    for identifier, item in final.items():
        before = first.get(identifier, {}).get('completed_training_steps_lower_bound', 0)
        deltas[identifier] = item['completed_training_steps_lower_bound'] - before
    cpu = []
    for previous, current in zip(rows, rows[1:]):
        before = previous['cgroup']['cpu_usage_usec']
        after = current['cgroup']['cpu_usage_usec']
        if before is not None and after is not None and after >= before:
            cpu.append((after - before) / 1e6 / (current['unix'] - previous['unix']))
    summary = {'label': args.label, 'sample_count': len(rows), 'elapsed_seconds': elapsed,
               'started_unix': rows[0]['unix'], 'finished_unix': rows[-1]['unix'],
               'physical_gpu': args.gpu,
               'active_job_count': describe([len(item['active_jobs']) for item in rows]),
               'gpu': {key: describe([row['gpu'][key] for row in rows]) for key in rows[0]['gpu']},
               'cpu_cores': describe(cpu),
               'memory_current_bytes': describe([row['cgroup']['memory_current_bytes'] for row in rows]),
               'completed_training_step_deltas': deltas,
               'aggregate_completed_training_steps_per_second': sum(deltas.values()) / elapsed if elapsed else None,
               'measurement_limit': 'Completed PPO updates over this observed time window; short-window boundary effects and cluster differences remain. Candidate scoring steps are excluded.',
               'first_work': rows[0]['work'], 'last_work': rows[-1]['work']}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
