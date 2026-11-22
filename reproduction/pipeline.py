"""Durable local orchestration for the epoch191 full-budget Loki reproduction."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from reproduction import adoption

ROOT = Path(__file__).resolve().parents[1]
STOP = False
MAX_CONCURRENT_JOBS = 32
MAX_EVOLUTION_GPU_JOBS = 6


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


def terminate(signum, _frame):
    global STOP
    STOP = True
    log('Received signal {}; finishing orchestration loop'.format(signum))


class Pipeline:
    def __init__(self, run_dir, concurrency=2, report_interval=300, poll_interval=10):
        self.run = Path(run_dir).resolve()
        self.protocol = read_json(self.run / 'protocol.json')
        if not self.protocol:
            raise RuntimeError('Missing protocol.json')
        self.python = self.protocol['python']
        self.state_path = self.run / 'pipeline_state.json'
        self.state = read_json(self.state_path, {})
        self.state.setdefault('jobs', {})
        self.state.setdefault('stages', {})
        self.state.setdefault('started_unix', time.time())
        self.state.update(schema='loki_pipeline_state_v1', run_dir=str(self.run),
                          pid=os.getpid(), status='running')
        self.concurrency = max(1, min(MAX_CONCURRENT_JOBS, int(concurrency)))
        self.runtime_path = self.run / 'runtime_settings.json'
        self.runtime_settings = {'max_concurrent_jobs': self.concurrency,
                                 'launch_stagger_seconds': 0.0}
        self.last_launch_monotonic = None
        self.handoff = read_json(self.run / 'handoff.json', {})
        self.pending_adoptions = {}
        if self.handoff:
            if (self.handoff.get('schema') != 'loki_process_handoff_v1'
                    or self.handoff.get('run_dir') != str(self.run)):
                raise RuntimeError('Invalid or wrong-run handoff.json')
            self.pending_adoptions = {
                identifier: snapshot for identifier, snapshot in self.handoff.get('jobs', {}).items()
                if self.state['jobs'].get(identifier, {}).get('status') != 'completed'}
            if any(value.get('stage') != 'evolution' for value in self.pending_adoptions.values()):
                raise RuntimeError('This handoff supports evolution trainers only')
        self.report_interval = report_interval
        self.poll_interval = poll_interval
        self.last_report = 0
        self.children = {}
        self.environment = dict(os.environ)
        native = Path(self.python).parent.parent / 'share/loki-native'
        self.environment.update({
            'CUDA_VISIBLE_DEVICES': str(self.protocol['resources']['physical_gpu']),
            'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
            'MUJOCO_PY_MUJOCO_PATH': str(native / 'mujoco210'),
            'MUJOCO_PY_FORCE_CPU': '1',
            'LD_LIBRARY_PATH': ':'.join([str(native / 'osmesa/usr/lib/x86_64-linux-gnu'),
                                          str(native / 'mujoco210/bin'),
                                          str(Path(self.python).parent.parent / 'lib'),
                                          os.environ.get('LD_LIBRARY_PATH', '')]),
            'PYTHONPATH': str(ROOT), 'PYTHONUNBUFFERED': '1',
            'OMP_NUM_THREADS': '16', 'MKL_NUM_THREADS': '16',
            'OPENBLAS_NUM_THREADS': '16', 'MPLBACKEND': 'Agg',
            'WANDB_MODE': 'offline',
        })
        self.refresh_runtime_settings()
        for identifier, row in self.state['jobs'].items():
            if row.get('status') == 'running':
                if identifier in self.pending_adoptions:
                    row['pending_adoption'] = True
                else:
                    row['status'] = 'interrupted'
                    row['interrupted_unix'] = time.time()
        self.save()

    def refresh_runtime_settings(self, fixed_concurrency=None, stage_name=None):
        """Reload admission limits only; existing training processes are untouched."""
        requested = None
        error = None
        source = 'defaults'
        if self.runtime_path.is_file():
            requested = read_json(self.runtime_path)
            try:
                if not isinstance(requested, dict):
                    raise ValueError('runtime_settings.json must contain a JSON object')
                cap = requested.get('max_concurrent_jobs', self.concurrency)
                stagger = requested.get('launch_stagger_seconds', 0.0)
                stage_limits = requested.get('stage_limits', {})
                group_limits = requested.get('group_limits', {})
                if isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= MAX_CONCURRENT_JOBS:
                    raise ValueError('max_concurrent_jobs must be an integer from 1 to 32')
                if (isinstance(stagger, bool) or not isinstance(stagger, (int, float))
                        or not math.isfinite(stagger) or stagger < 0):
                    raise ValueError('launch_stagger_seconds must be finite and nonnegative')
                if (not isinstance(stage_limits, dict) or any(
                        not isinstance(key, str) or isinstance(value, bool)
                        or not isinstance(value, int) or not 1 <= value <= MAX_CONCURRENT_JOBS
                        for key, value in stage_limits.items())):
                    raise ValueError('stage_limits must map stage names to integer caps from 1 to 32')
                if (not isinstance(group_limits, dict) or any(
                        not isinstance(key, str) or isinstance(value, bool)
                        or not isinstance(value, int) or not 1 <= value <= MAX_CONCURRENT_JOBS
                        for key, value in group_limits.items())):
                    raise ValueError('group_limits must map job stages to integer caps from 1 to 32')
                self.runtime_settings = {'max_concurrent_jobs': cap,
                                         'launch_stagger_seconds': float(stagger),
                                         'stage_limits': stage_limits,
                                         'group_limits': group_limits}
                source = 'runtime_settings.json'
            except ValueError as problem:
                error = str(problem)
                source = 'last_valid_settings'
        else:
            self.runtime_settings = {'max_concurrent_jobs': self.concurrency,
                                     'launch_stagger_seconds': 0.0}
        cap = (max(1, min(MAX_CONCURRENT_JOBS, int(fixed_concurrency))) if fixed_concurrency is not None
               else self.runtime_settings['max_concurrent_jobs'])
        if fixed_concurrency is None and stage_name in self.runtime_settings.get('stage_limits', {}):
            cap = min(cap, self.runtime_settings['stage_limits'][stage_name])
        if stage_name == 'evolution':
            cap = min(cap, MAX_EVOLUTION_GPU_JOBS)
        stagger = (0.0 if fixed_concurrency is not None
                   else self.runtime_settings['launch_stagger_seconds'])
        self.state['runtime_settings'] = dict(self.runtime_settings, path=str(self.runtime_path),
                                              source=source, validation_error=error)
        self.state['effective_max_concurrent_jobs'] = cap
        self.state['effective_launch_stagger_seconds'] = stagger
        return cap, stagger

    def group_quotas(self, name, jobs, limit):
        """Share adaptation slots without exceeding explicit per-branch limits."""
        if name != 'adaptation' or limit == 1:
            return {}
        remaining = {}
        for job in jobs:
            row = self.state['jobs'].get(job['id'], {})
            if row.get('status') != 'completed' and not self.job_blocked(row):
                remaining[job['stage']] = remaining.get(job['stage'], 0) + 1
        groups = sorted(remaining)
        if not groups:
            return {}
        caps = self.runtime_settings.get('group_limits', {})
        capacity = {group: min(remaining[group], caps.get(group, limit)) for group in groups}
        base, extra = divmod(limit, len(groups))
        quotas = {group: min(capacity[group], base + (index < extra))
                  for index, group in enumerate(groups)}
        available = limit - sum(quotas.values())
        for group in groups:
            give = min(available, capacity[group] - quotas[group])
            quotas[group] += give
            available -= give
        return quotas

    @staticmethod
    def job_blocked(row):
        return bool(row.get('automatic_restart_blocked') or
                    (row.get('status') == 'failed' and row.get('failed_attempts', 0) >= 2))

    def save(self):
        self.state['updated_unix'] = time.time()
        self.state['active_jobs'] = sorted(set(self.children) | set(self.pending_adoptions))
        self.state['pending_adoptions'] = sorted(self.pending_adoptions)
        self.state['disk_free_bytes'] = shutil.disk_usage(str(self.run)).free
        write_json(self.state_path, self.state)

    def adopt_pending(self, jobs):
        """Attach preserved trainers only when their evolution stage is reached."""
        if not self.pending_adoptions:
            return
        old = self.handoff.get('supervisor', {})
        if old.get('pid'):
            try:
                current = adoption.process_info(old['pid'], include_environment=False)
            except ProcessLookupError:
                current = None
            if (current and current['state'] not in ('Z', 'X')
                    and current['start_ticks'] == old.get('start_ticks')):
                raise RuntimeError('Old supervisor is still alive; refusing concurrent ownership')
        cgroup = adoption.process_info(os.getpid(), include_environment=False)['cgroup']
        available = {job['id']: job for job in jobs}
        if not set(self.pending_adoptions) <= set(available):
            raise RuntimeError('Pending handoff jobs do not match the evolution plan')
        prepared, already_finished = [], []
        try:
            for identifier, snapshot in self.pending_adoptions.items():
                job = available[identifier]
                try:
                    process = adoption.AdoptedProcess(snapshot, job['command'], cgroup,
                                                      self.protocol['resources']['physical_gpu'])
                except ProcessLookupError:
                    complete, missing, progress = self.output_status(job)
                    if not complete:
                        raise RuntimeError('Preserved trainer is no longer alive and cannot be safely restarted: ' + identifier)
                    proof = adoption.validate_output_archives(job)
                    already_finished.append((identifier, job, progress, proof))
                else:
                    prepared.append((identifier, process, job, snapshot))
        except BaseException:
            for _identifier, process, _job, _snapshot in prepared:
                process.close()  # Never signal preserved trainers on a failed pre-adoption check.
            raise
        for identifier, job, progress, proof in already_finished:
            row = self.state['jobs'][identifier]
            row.update(status='completed', return_code=None, exit_status_unknown=True,
                       completion_basis='validated_full_budget_final_actor_and_sidecar',
                       artifact_sha256=self.artifact_hashes(job), training_progress=progress,
                       adopted_completion_validation=proof, finished_unix=time.time())
            row.pop('pending_adoption', None)
        for identifier, process, job, snapshot in prepared:
            path = Path(job['log'])
            handle = path.open('a')
            row = self.state['jobs'][identifier]
            row.setdefault('original_log_start_offset', row.get('log_start_offset', 0))
            row.update(status='running', pid=process.pid, adopted=True, adopted_unix=time.time(),
                       process_start_ticks=snapshot['start_ticks'], process_boot_id=snapshot['boot_id'],
                       process_cgroup=snapshot['cgroup'], log_start_offset=path.stat().st_size,
                       exit_status_unknown=True)
            row.pop('pending_adoption', None)
            for key in ('error', 'message', 'traceback', 'finished_unix', 'interrupted_unix'):
                row.pop(key, None)
                self.state.pop(key, None)
            self.children[identifier] = (process, handle, job)
            log('Adopted {} (unchanged PID {}, start ticks {})'.format(identifier, process.pid, snapshot['start_ticks']))
        self.pending_adoptions.clear()
        self.save()

    @staticmethod
    def signal_child_group(process, signum):
        if isinstance(process, adoption.AdoptedProcess):
            process.signal_group(signum)
        else:
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass

    def report(self, force=False):
        if not force and time.time() - self.last_report < self.report_interval:
            return
        self.save()
        command = [self.python, '-m', 'reproduction.report', '--run-dir', str(self.run)]
        path = self.run / 'report_generation.log'
        with path.open('a') as handle:
            result = subprocess.run(command, cwd=str(ROOT), env=self.environment,
                                    stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            log('Report generation returned {}; see {}'.format(result.returncode, path))
        self.last_report = time.time()

    def verify_inputs(self):
        path = self.run / 'input_verification.json'
        previous = read_json(path, {})
        items = {
            'dataset': (Path(self.protocol['dataset']['path']), self.protocol['dataset']['sha256']),
            'checkpoint': (Path(self.protocol['vae']['checkpoint_dir']) / 'model.pt',
                           self.protocol['vae']['checkpoint_sha256']),
        }
        result = {}
        for name, (source, expected) in items.items():
            stat = source.stat()
            identity = dict(path=str(source), bytes=stat.st_size, inode=stat.st_ino,
                            device=stat.st_dev, mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)
            cached = previous.get(name, {})
            if cached.get('identity') == identity:
                actual = cached.get('sha256')
            else:
                digest = hashlib.sha256()
                with source.open('rb') as handle:
                    for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                        digest.update(block)
                actual = digest.hexdigest()
            if actual != expected:
                raise RuntimeError('{} SHA-256 differs from selected training inputs'.format(name))
            result[name] = dict(identity=identity, sha256=actual)
            log('Verified {}: {}'.format(name, actual))
        write_json(path, result)

    @staticmethod
    def artifact_hashes(job):
        result = {}
        for name in job.get('expected_files', []):
            digest = hashlib.sha256()
            with Path(name).open('rb') as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            result[name] = digest.hexdigest()
        return result

    def output_status(self, job, previous=None):
        missing = [name for name in job.get('expected_files', []) if not Path(name).is_file()]
        if missing:
            return False, missing, {}
        for name in job.get('expected_files', []):
            path = Path(name)
            if path.stat().st_size == 0:
                return False, [name + ' (empty)'], {}
            if path.suffix == '.json':
                try:
                    def invalid_constant(value):
                        raise ValueError('Nonfinite JSON constant: ' + value)
                    value = json.loads(path.read_text(), parse_constant=invalid_constant)
                    if not isinstance(value, dict):
                        return False, [name + ' (not a JSON object)'], {}
                except (ValueError, OSError):
                    return False, [name + ' (invalid JSON)'], {}
        if previous and previous.get('artifact_sha256'):
            if self.artifact_hashes(job) != previous['artifact_sha256']:
                return False, ['Completed output SHA-256 differs from recorded receipt'], {}
        progress = read_json(Path(job['output_dir']) / 'training_progress.json', {}) if job.get('output_dir') else {}
        target = job.get('budget', {}).get('actual_training_steps')
        finished = target is None or progress.get('completed_training_steps', 0) >= target
        return not missing and finished, missing, progress

    def start(self, job):
        identifier = job['id']
        row = self.state['jobs'].setdefault(identifier, {})
        if row.get('automatic_restart_blocked'):
            raise RuntimeError('Preserved trainer cannot be automatically restarted: ' + identifier)
        row.update(stage=job['stage'], status='running', started_unix=time.time(),
                   log=job['log'], command=job['command'], cwd=job['cwd'],
                   budget=job.get('budget'), output_dir=job.get('output_dir'),
                   attempts=row.get('attempts', 0) + 1)
        path = Path(job['log'])
        path.parent.mkdir(parents=True, exist_ok=True)
        row['log_start_offset'] = path.stat().st_size if path.is_file() else 0
        handle = path.open('a')
        environment = dict(self.environment)
        environment.update({key: str(value) for key, value in job.get('env', {}).items()})
        # The run's GPU isolation always takes precedence over job defaults.
        environment['CUDA_VISIBLE_DEVICES'] = str(self.protocol['resources']['physical_gpu'])
        process = subprocess.Popen(job['command'], cwd=job['cwd'], env=environment,
                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        row['pid'] = process.pid
        row['status_path'] = job.get('status_path')
        for key in ('error', 'message', 'traceback', 'finished_unix', 'interrupted_unix'):
            self.state.pop(key, None)
            row.pop(key, None)
        for key in ('last_log', 'missing_expected_files', 'return_code', 'wall_seconds', 'artifact_sha256'):
            row.pop(key, None)
        self.state['status'] = 'running'
        self.last_launch_monotonic = time.monotonic()
        self.children[identifier] = (process, handle, job)
        log('Started {} (PID {}, attempt {})'.format(identifier, process.pid, row['attempts']))
        self.save()

    def reap(self):
        for identifier, (process, handle, job) in list(self.children.items()):
            row = self.state['jobs'][identifier]
            if job.get('status_path'):
                progress = read_json(job['status_path'])
                if progress:
                    row['progress'] = progress
            if job.get('output_dir'):
                training_progress = read_json(Path(job['output_dir']) / 'training_progress.json')
                if training_progress:
                    row['training_progress'] = training_progress
            code = process.poll()
            if code is None:
                continue
            # A crashed trainer can leave simulator workers in its process group.
            self.signal_child_group(process, signal.SIGTERM)
            self.signal_child_group(process, signal.SIGKILL)
            handle.close()
            unknown = isinstance(process, adoption.AdoptedProcess)
            row.update(finished_unix=time.time(), return_code=None if unknown else code,
                       wall_seconds=time.time() - row['started_unix'])
            finished, missing, progress = self.output_status(job)
            if unknown:
                row['exit_status_unknown'] = True
                if finished:
                    try:
                        row['adopted_completion_validation'] = adoption.validate_output_archives(job)
                        row['completion_basis'] = 'validated_full_budget_final_actor_and_sidecar'
                    except Exception as error:
                        finished = False
                        row['error'] = str(error)
            success = (code == 0 or unknown) and finished
            if progress:
                row['training_progress'] = progress
            row['status'] = 'completed' if success else 'failed'
            if success:
                row['artifact_sha256'] = self.artifact_hashes(job)
            else:
                row['failed_attempts'] = row.get('failed_attempts', 0) + 1
                if unknown:
                    row['automatic_restart_blocked'] = True
                    row['failed_attempts'] = max(2, row['failed_attempts'])
                    row.setdefault('error', 'Preserved trainer exited without validated complete artifacts; unsafe automatic restart blocked')
            if missing:
                row['missing_expected_files'] = missing
            if code == 0 and not finished:
                row['error'] = 'Process exited before all expected files and training steps were complete'
            if not success:
                try:
                    with Path(job['log']).open('rb') as stream:
                        stream.seek(0, 2)
                        size = stream.tell()
                        stream.seek(max(0, size - 8000))
                        row['last_log'] = stream.read().decode(errors='replace')
                except OSError:
                    pass
            del self.children[identifier]
            if unknown:
                process.close()
            log('{}: {} (return {}, {:.1f}s)'.format(identifier, row['status'], code, row['wall_seconds']))
        self.save()

    def stage(self, name, jobs, concurrency=None):
        self.state['stage'] = name
        stage = self.state['stages'].setdefault(name, {})
        stage.update(status='running', total=len(jobs))
        stage.setdefault('started_unix', time.time())
        if name == 'evolution':
            self.adopt_pending(jobs)
        reserve = self.protocol['resources'].get('disk_free_reserve_gib', 80) * 1024 ** 3
        for job in jobs:
            row = self.state['jobs'].get(job['id'], {})
            if row.get('status') == 'completed':
                if job.get('always_validate_resume') or not self.output_status(job, row)[0]:
                    row.update(status='interrupted', attempts=0, failed_attempts=0,
                               message='Revalidating stage receipts or incomplete output on restart')
        while not STOP:
            limit, stagger = self.refresh_runtime_settings(concurrency, name)
            stage['effective_max_concurrent_jobs'] = limit
            stage['effective_launch_stagger_seconds'] = stagger
            self.reap()
            rows = [self.state['jobs'].get(job['id'], {}) for job in jobs]
            completed = sum(row.get('status') == 'completed' for row in rows)
            failed = sum(row.get('status') == 'failed' for row in rows)
            running = sum(job['id'] in self.children for job in jobs)
            stage.update(completed=completed, failed=failed, running=running)
            child_stages = sorted(set(job['stage'] for job in jobs) - {name})
            for child_stage in child_stages:
                selected = [job for job in jobs if job['stage'] == child_stage]
                selected_rows = [self.state['jobs'].get(job['id'], {}) for job in selected]
                child_complete = sum(row.get('status') == 'completed' for row in selected_rows)
                child_running = sum(job['id'] in self.children for job in selected)
                child_failed = sum(row.get('status') == 'failed' for row in selected_rows)
                child_state = self.state['stages'].setdefault(child_stage, {})
                child_state.update(total=len(selected), completed=child_complete,
                                   running=child_running, failed=child_failed,
                                   status='completed' if child_complete == len(selected)
                                   else ('running' if child_running else 'pending'))
            if completed == len(jobs):
                stage.update(status='completed', finished_unix=time.time())
                self.save()
                self.report(force=True)
                return
            blocked = [job['id'] for job, row in zip(jobs, rows) if self.job_blocked(row)]
            self.state['blocked_jobs'] = blocked
            self.state['needs_attention'] = bool(blocked)
            stage['blocked'] = len(blocked)
            stage['status'] = 'needs_attention' if blocked else 'running'
            available_disk = shutil.disk_usage(str(self.run)).free
            if available_disk < reserve:
                self.state['status'] = 'waiting_for_disk'
            else:
                self.state['status'] = 'needs_attention' if blocked else 'running'
                quotas = self.group_quotas(name, jobs, limit)
                stage['group_quotas'] = quotas
                for job in jobs:
                    if len(self.children) >= limit:
                        break
                    row = self.state['jobs'].get(job['id'], {})
                    if row.get('status') in ('completed', 'running') or self.job_blocked(row):
                        continue
                    if quotas:
                        active_same = sum(entry[2]['stage'] == job['stage'] for entry in self.children.values())
                        if active_same >= quotas.get(job['stage'], 0):
                            continue
                    if (self.last_launch_monotonic is not None
                            and time.monotonic() - self.last_launch_monotonic < stagger):
                        break
                    self.start(job)
                if blocked:
                    self.state['status'] = 'needs_attention'
            self.save()
            self.report()
            time.sleep(self.poll_interval)
        raise InterruptedError('Pipeline was stopped')

    def plan(self, stage):
        path = self.run / 'plans' / (stage + '_jobs.json')
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            command = [self.python, '-m', 'reproduction.downstream', 'jobs', '--stage', stage,
                       '--run-dir', str(self.run), '--vae-dir', self.protocol['vae']['checkpoint_dir'],
                       '--cluster-dir', str(Path(self.protocol['clustering']['output_dir']) / 'cluster_tars'),
                       '--seed', str(self.protocol['evolution']['seeds'][0]), '--output', str(path)]
            log('Generating {} plan'.format(stage))
            subprocess.run(command, cwd=str(ROOT), env=self.environment, check=True)
        plan = read_json(path)
        if not plan or not isinstance(plan.get('jobs'), list):
            raise RuntimeError('Invalid downstream plan: ' + str(path))
        expected = {'evolution': 40, 'evaluation': 4000, 'finetune': 40}[stage]
        if len(plan['jobs']) != expected:
            raise RuntimeError('{} expected {} jobs, got {}'.format(stage, expected, len(plan['jobs'])))
        if stage == 'evaluation' and sorted(set(job['seed'] for job in plan['jobs'])) != sorted(self.protocol['evaluation']['seeds']):
            raise RuntimeError('Evaluation seeds disagree with protocol')
        return plan['jobs']

    def collect(self):
        command = [self.python, '-m', 'reproduction.downstream', 'collect', '--run-dir', str(self.run)]
        with (self.run / 'selection.log').open('a') as handle:
            subprocess.run(command, cwd=str(ROOT), env=self.environment, check=True,
                           stdout=handle, stderr=subprocess.STDOUT)
        self.report(force=True)

    def wait_for_preflight(self):
        path = self.run / 'preflight' / 'READY.json'
        while not STOP:
            receipt = read_json(path, {})
            if receipt.get('ready'):
                self.state['preflight_receipt'] = str(path)
                self.state['status'] = 'running'
                self.save()
                return
            self.state.update(status='waiting_for_preflight', stage='preflight')
            self.save()
            self.report()
            time.sleep(self.poll_interval)
        raise InterruptedError('Pipeline stopped while waiting for runtime verification')

    def run_pipeline(self):
        self.report(force=True)
        self.verify_inputs()
        clustering = self.protocol['clustering']
        command = [self.python, '-m', 'reproduction.cluster_epoch191',
                   '--checkpoint', str(Path(self.protocol['vae']['checkpoint_dir']) / 'model.pt'),
                   '--data-tar', self.protocol['dataset']['path'],
                   '--out-dir', clustering['output_dir'], '--seed', str(clustering['seed']),
                   '--n-clusters', str(clustering['n_clusters']),
                   '--batch-size', str(clustering['batch_size']), '--device', 'cuda:0']
        self.stage('clustering', [{
            'id': 'clustering_epoch191', 'stage': 'clustering', 'command': command,
            'cwd': str(ROOT), 'env': {}, 'log': str(self.run / 'clustering.log'),
            'status_path': str(Path(clustering['output_dir']) / 'status.json'),
            'expected_files': [str(Path(clustering['output_dir']) / 'summary.json')],
            'budget': clustering, 'always_validate_resume': True,
        }], concurrency=1)
        result = read_json(Path(clustering['output_dir']) / 'summary.json', {})
        if (not result.get('completed') or result.get('counts', {}).get('samples') != self.protocol['dataset']['samples']
                or result.get('metrics', {}).get('n_clusters') != clustering['n_clusters']
                or result.get('provenance', {}).get('inputs', {}).get('data_tar', {}).get('sha256') != self.protocol['dataset']['sha256']
                or result.get('provenance', {}).get('inputs', {}).get('checkpoint', {}).get('sha256') != self.protocol['vae']['checkpoint_sha256']):
            raise RuntimeError('Clustering results disagree with the frozen protocol')
        self.stage('cluster_diagnostics', [{
            'id': 'cluster_diagnostics', 'stage': 'cluster_diagnostics',
            'command': [self.python, '-m', 'reproduction.cluster_diagnostics', '--run-dir', str(self.run)],
            'cwd': str(ROOT), 'env': {}, 'log': str(self.run / 'cluster_diagnostics.log'),
            'expected_files': [str(Path(clustering['output_dir']) / 'diagnostics.json')],
            'budget': {}, 'always_validate_resume': True,
        }], concurrency=1)
        self.wait_for_preflight()
        self.stage('evolution', self.plan('evolution'))
        self.state['stage'] = 'selection'
        self.save()
        self.collect()
        evaluation_jobs = self.plan('evaluation')
        finetune_jobs = self.plan('finetune')
        # Both branches depend only on the same frozen finalist selection.
        # Interleave their queues instead of leaving GPU1 idle for all CPU evals.
        combined = []
        for index in range(max(len(evaluation_jobs), len(finetune_jobs))):
            if index < len(evaluation_jobs):
                combined.append(evaluation_jobs[index])
            if index < len(finetune_jobs):
                combined.append(finetune_jobs[index])
        self.stage('adaptation', combined)
        self.state.update(status='completed', stage='completed', finished_unix=time.time())
        self.save()
        self.report(force=True)
        log('Full pipeline completed')

    def close_children(self):
        for process, _handle, _job in self.children.values():
            self.signal_child_group(process, signal.SIGTERM)
        for identifier, (process, handle, _job) in list(self.children.items()):
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.signal_child_group(process, signal.SIGKILL)
                process.wait()
            # A simulator can outlive a trainer that exited promptly on TERM.
            self.signal_child_group(process, signal.SIGKILL)
            handle.close()
            if isinstance(process, adoption.AdoptedProcess):
                process.close()
            self.state['jobs'][identifier]['status'] = 'interrupted'
        self.children.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--concurrency', type=int, default=2)
    parser.add_argument('--report-interval', type=int, default=300)
    parser.add_argument('--poll-interval', type=int, default=10)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        protocol = read_json(run / 'protocol.json', {})
        environment = dict(os.environ, PYTHONPATH=str(ROOT))
        result = subprocess.run([protocol.get('python', sys.executable), '-m', 'reproduction.report',
                                 '--run-dir', str(run)], cwd=str(ROOT), env=environment)
        raise SystemExit(result.returncode)
    if read_json(run / 'execution_scope.json', {}).get('mode') == 'single_cluster':
        raise SystemExit('Batch pipeline cancelled by the user; use reproduction.single_cluster for the selected job')
    with (run / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipeline = Pipeline(run, args.concurrency, args.report_interval, args.poll_interval)
        try:
            pipeline.run_pipeline()
        except InterruptedError as error:
            pipeline.state.update(status='interrupted', message=str(error))
            raise SystemExit(130)
        except Exception as error:
            pipeline.state.update(status='failed', error=str(error), traceback=traceback.format_exc())
            traceback.print_exc()
            raise
        finally:
            pipeline.close_children()
            pipeline.save()
            pipeline.report(force=True)


if __name__ == '__main__':
    main()
