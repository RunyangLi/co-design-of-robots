"""Strict Linux pidfd supervision for trainers preserved across controller handoff.

An adopted trainer is not our child: its exit status is intentionally unknown.
Only complete, validated artifacts can establish successful completion.
"""
import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import platform
import select
import signal
import subprocess
import sys
import time
import zipfile

UNKNOWN_EXIT_STATUS = -65536
BOOT_ID = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
IDENTITY_FIELDS = ('pid', 'start_ticks', 'pgid', 'session', 'uid', 'cgroup', 'argv', 'boot_id')


def process_info(pid, include_environment=True):
    base = Path('/proc') / str(int(pid))
    try:
        fields = (base / 'stat').read_text().rsplit(')', 1)[1].split()
        environment = ((base / 'environ').read_bytes().split(b'\0')
                       if include_environment else [])
        gpu = next((item.split(b'=', 1)[1].decode() for item in environment
                    if item.startswith(b'CUDA_VISIBLE_DEVICES=')), None)
        return {'pid': int(pid), 'state': fields[0], 'ppid': int(fields[1]),
                'pgid': int(fields[2]), 'session': int(fields[3]),
                'start_ticks': int(fields[19]), 'uid': base.stat().st_uid,
                'cgroup': (base / 'cgroup').read_text().strip(),
                'argv': [os.fsdecode(item) for item in (base / 'cmdline').read_bytes().split(b'\0')[:-1]],
                'cuda_visible_devices': gpu, 'boot_id': BOOT_ID}
    except (FileNotFoundError, ProcessLookupError):
        raise ProcessLookupError(int(pid))


def pidfd_open(pid):
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid, 0)
    # Linux x86_64 UAPI: verified against asm/unistd_64.h. Python 3.8 and
    # glibc 2.35 do not expose named wrappers on this host.
    if platform.machine() not in ('x86_64', 'amd64'):
        raise RuntimeError('A native pidfd_open wrapper is required on this architecture')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return int(result)


def pidfd_signal(fd, signum):
    if hasattr(signal, 'pidfd_send_signal'):
        return signal.pidfd_send_signal(fd, signum, None, 0)
    if platform.machine() not in ('x86_64', 'amd64'):
        raise RuntimeError('A native pidfd_send_signal wrapper is required on this architecture')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(424), ctypes.c_int(fd), ctypes.c_int(signum),
                          ctypes.c_void_p(0), ctypes.c_uint(0))
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def check_snapshot(snapshot, argv, cgroup, gpu):
    if snapshot.get('uid') != os.getuid() or snapshot.get('argv') != list(argv):
        raise ValueError('Handoff UID/argv does not match the frozen job')
    if snapshot.get('cgroup') != cgroup:
        raise ValueError('Handoff process is outside the controller cgroup')
    if snapshot.get('boot_id') != BOOT_ID:
        raise ValueError('Handoff belongs to a different machine boot')
    if snapshot.get('cuda_visible_devices') != str(gpu):
        raise ValueError('Handoff GPU isolation differs from the protocol')
    if snapshot.get('pgid') != snapshot.get('pid') or snapshot.get('session') != snapshot.get('pid'):
        raise ValueError('Handoff trainer must be the original process-group/session leader')


class AdoptedProcess:
    exit_status_unknown = True

    def __init__(self, snapshot, argv, cgroup, gpu):
        check_snapshot(snapshot, argv, cgroup, gpu)
        self.snapshot = dict(snapshot)
        self.pid = snapshot['pid']
        self.args = list(argv)
        self.returncode = None
        self.fd = None
        self._verify_live(include_environment=True)
        self.fd = pidfd_open(self.pid)
        try:
            self._verify_live(include_environment=True)
        except BaseException:
            self.close()
            raise

    def _verify_live(self, include_environment=False):
        observed = process_info(self.pid, include_environment=include_environment)
        if observed['state'] in ('Z', 'X'):
            raise ProcessLookupError(self.pid)
        if any(observed.get(key) != self.snapshot.get(key) for key in IDENTITY_FIELDS):
            raise ValueError('Live trainer identity differs from handoff: {}'.format(self.pid))
        if include_environment and observed['cuda_visible_devices'] != self.snapshot['cuda_visible_devices']:
            raise ValueError('Live trainer GPU isolation differs from handoff')
        return observed

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        poller = select.poll()
        poller.register(self.fd, select.POLLIN | select.POLLHUP | select.POLLERR)
        if poller.poll(0):
            self.returncode = UNKNOWN_EXIT_STATUS
        # The pidfd is pinned to the verified original process. Re-reading
        # /proc here would introduce exit-time permission/argv races and is
        # unnecessary for PID-reuse safety.
        return self.returncode

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.args, timeout)
            time.sleep(.02)
        return self.returncode

    def signal_group(self, signum):
        """Signal identity-checked group members through individual pidfds."""
        try:
            leader = process_info(self.pid, include_environment=False)
            if leader['start_ticks'] != self.snapshot['start_ticks']:
                return  # The numerical PID/PGID has been reused: never signal it.
        except ProcessLookupError:
            pass
        descriptors = []
        try:
            for entry in Path('/proc').iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    if entry.stat().st_uid != self.snapshot['uid']:
                        continue
                    observed = process_info(int(entry.name), include_environment=False)
                    if (observed['pgid'] != self.snapshot['pgid']
                            or observed['session'] != self.snapshot['session']):
                        continue
                    if (observed['cgroup'] != self.snapshot['cgroup']
                            or observed['uid'] != self.snapshot['uid']
                            or observed['start_ticks'] < self.snapshot['start_ticks']):
                        raise ValueError('Refusing to signal an unrelated process in adopted group')
                    if observed['pid'] == self.pid and observed['start_ticks'] != self.snapshot['start_ticks']:
                        return
                    fd = pidfd_open(observed['pid'])
                    try:
                        confirmed = process_info(observed['pid'], include_environment=False)
                        if any(confirmed[key] != observed[key] for key in IDENTITY_FIELDS):
                            os.close(fd)
                            continue
                    except BaseException:
                        os.close(fd)
                        raise
                    descriptors.append(fd)
                except (ProcessLookupError, FileNotFoundError):
                    continue
            for fd in descriptors:
                try:
                    pidfd_signal(fd, signum)
                except OSError as error:
                    if error.errno != errno.ESRCH:
                        raise
        finally:
            for fd in descriptors:
                os.close(fd)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def validate_output_archives(job):
    """An unknown exit status never substitutes for readable policy artifacts."""
    paths = [Path(path) for path in job.get('expected_files', []) if Path(path).suffix == '.pt']
    sidecar = Path(job['output_dir']) / 'last_training_state.pt' if job.get('output_dir') else None
    if sidecar is not None and sidecar.is_file():
        paths.append(sidecar)
    for path in paths:
        with zipfile.ZipFile(str(path)) as archive:
            if archive.testzip() is not None or not any(name.endswith('/data.pkl') for name in archive.namelist()):
                raise ValueError('Adopted trainer policy archive failed integrity validation: ' + str(path))
    root = Path(__file__).resolve().parents[1]
    prefix = Path(sys.executable).parent.parent
    native = prefix / 'share/loki-native'
    environment = dict(os.environ)
    environment.update({'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                        'OPENBLAS_NUM_THREADS': '1',
                        'PYTHONPATH': os.pathsep.join(map(str, [root, root / 'metamorph', root / 'derl'])),
                        'MUJOCO_PY_MUJOCO_PATH': str(native / 'mujoco210'), 'MUJOCO_PY_FORCE_CPU': '1',
                        'LD_LIBRARY_PATH': os.pathsep.join(map(str, [native / 'osmesa/usr/lib/x86_64-linux-gnu', native / 'mujoco210/bin', prefix / 'lib']))})
    result = subprocess.run([sys.executable, '-m', 'reproduction.adoption', '--validate-completion'],
                            input=json.dumps(job), text=True, capture_output=True, env=environment,
                            cwd=str(root), timeout=120)
    if result.returncode:
        raise ValueError('Adopted completion failed CPU state validation: ' + result.stderr[-4000:])
    return json.loads(result.stdout.splitlines()[-1])


def validate_policy_state(job):
    """Match the final actor and observation statistics to the full sidecar."""
    import numpy as np
    import torch
    output = Path(job['output_dir'])
    state = torch.load(str(output / 'last_training_state.pt'), map_location='cpu', weights_only=False)
    policy, ob_rms = torch.load(str(output / 'Unimal-v0.pt'), map_location='cpu', weights_only=False)
    progress = json.loads((output / 'training_progress.json').read_text())
    ppo = state['identity']['ppo']
    steps = (state['iteration'] + 1) * ppo['NUM_ENVS'] * ppo['TIMESTEPS']
    if steps < job['budget']['actual_training_steps'] or progress['iteration'] != state['iteration']:
        raise ValueError('Final sidecar iteration/budget differs from completed progress')
    actual = policy.state_dict()
    expected = state['model_state']
    if set(actual) != set(expected) or not all(torch.equal(actual[key], expected[key]) for key in actual):
        raise ValueError('Final policy parameters differ from final sidecar')
    if not all(torch.isfinite(value).all().item() for value in actual.values()):
        raise ValueError('Final policy contains nonfinite parameters')
    def exact(left, right):
        if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
            return isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor) and torch.equal(left, right)
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and np.array_equal(left, right)
        if isinstance(left, dict) and isinstance(right, dict):
            return set(left) == set(right) and all(exact(left[key], right[key]) for key in left)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(exact(a, b) for a, b in zip(left, right))
        if hasattr(left, '__dict__') and hasattr(right, '__dict__'):
            return type(left) is type(right) and exact(vars(left), vars(right))
        return bool(left == right)
    if not exact(ob_rms, state['ob_rms']):
        raise ValueError('Final policy observation statistics differ from final sidecar')
    return {'validated_on': 'CPU only', 'tensor_count': len(actual), 'iteration': state['iteration'],
            'completed_training_steps': steps, 'actor_equals_final_sidecar': True,
            'ob_rms_equals_final_sidecar': True, 'zip_crc_verified': True}


def write_handoff(run_dir):
    run = Path(run_dir).resolve()
    state = json.loads((run / 'pipeline_state.json').read_text())
    protocol = json.loads((run / 'protocol.json').read_text())
    supervisor = process_info(state['pid'])
    jobs = {}
    for identifier, row in state.get('jobs', {}).items():
        if row.get('status') != 'running':
            continue
        snapshot = process_info(row['pid'])
        check_snapshot(snapshot, row['command'], supervisor['cgroup'], protocol['resources']['physical_gpu'])
        if snapshot['state'] in ('Z', 'X'):
            raise ProcessLookupError(snapshot['pid'])
        jobs[identifier] = dict(snapshot, stage=row['stage'], log=row['log'],
                                original_started_unix=row.get('started_unix'))
    if not jobs:
        raise ValueError('No running trainers to preserve')
    document = {'schema': 'loki_process_handoff_v1', 'created_unix': time.time(),
                'run_dir': str(run), 'supervisor': supervisor, 'jobs': jobs}
    path = run / 'handoff.json'
    temporary = path.with_name('handoff.json.tmp.' + str(os.getpid()))
    with temporary.open('w') as handle:
        json.dump(document, handle, indent=2)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))
    print(json.dumps({'handoff': str(path), 'jobs': {key: {'pid': value['pid'], 'start_ticks': value['start_ticks']}
                                                   for key, value in jobs.items()}}))
    return document


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir')
    operations = parser.add_mutually_exclusive_group(required=True)
    operations.add_argument('--write-handoff', action='store_true')
    operations.add_argument('--validate-completion', action='store_true')
    options = parser.parse_args()
    if options.validate_completion:
        print(json.dumps(validate_policy_state(json.load(sys.stdin))))
    elif not options.run_dir:
        parser.error('--write-handoff requires --run-dir')
    else:
        write_handoff(options.run_dir)
