"""CPU-only orphan-trainer handoff and artifact-integrity regressions."""
import copy
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from reproduction import adoption, pipeline
from reproduction.test_pipeline import process_is_running, wait_for


class AdoptionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='loki_adoption_regression_')
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name)
        self.protocol = {'python': sys.executable,
                         'resources': {'physical_gpu': '', 'disk_free_reserve_gib': 0}}
        (self.run / 'protocol.json').write_text(json.dumps(self.protocol))
        self.controllers = []
        old_stop = pipeline.STOP
        pipeline.STOP = False
        self.addCleanup(setattr, pipeline, 'STOP', old_stop)
        self.addCleanup(self.close_controllers)

    def close_controllers(self):
        for controller in self.controllers:
            controller.close_children()

    @staticmethod
    def cleanup_snapshot(snapshot):
        # All snapshots in this suite originate from our isolated fake trainer.
        handle = object.__new__(adoption.AdoptedProcess)
        handle.snapshot = snapshot
        handle.pid = snapshot['pid']
        handle.fd = None
        handle.signal_group(signal.SIGKILL)

    def orphan(self, name='legacy', workers=False):
        output = self.run / name
        output.mkdir()
        gate = output / 'release'
        ready = output / 'ready'
        worker_ready = output / 'worker.json'
        worker = "import json,os,signal,time;from pathlib import Path;signal.signal(signal.SIGTERM,signal.SIG_IGN);Path({!r}).write_text(json.dumps({{'pid':os.getpid()}}));time.sleep(300)".format(str(worker_ready))
        script = """
import json,os,subprocess,sys,time
from pathlib import Path
if {workers!r}:
    subprocess.Popen([sys.executable,'-c',{worker!r}])
    while not Path({worker_ready!r}).exists(): time.sleep(.01)
Path({ready!r}).write_text('ready')
while not Path({gate!r}).exists(): time.sleep(.01)
""".format(workers=workers, worker=worker, worker_ready=str(worker_ready), ready=str(ready), gate=str(gate))
        command = [sys.executable, '-c', script]
        launcher = """
import json,os,subprocess,time
from pathlib import Path
from reproduction.adoption import process_info
process=subprocess.Popen({command!r},start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
while not Path({ready!r}).exists(): time.sleep(.01)
print(json.dumps({{'trainer':process_info(process.pid),'supervisor':process_info(os.getpid())}}))
""".format(command=command, ready=str(ready))
        result = subprocess.run([sys.executable, '-c', launcher], text=True, capture_output=True,
                                env=dict(os.environ, PYTHONPATH=str(pipeline.ROOT), CUDA_VISIBLE_DEVICES=''), timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        captured = json.loads(result.stdout)
        snapshot = captured['trainer']
        self.addCleanup(self.cleanup_snapshot, snapshot)
        job = {'id': name, 'stage': 'evolution', 'command': command, 'cwd': str(self.run),
               'log': str(self.run / (name + '.log')), 'output_dir': str(output),
               'expected_files': [str(output / file) for file in
                                  ['Unimal-v0.pt', 'Unimal-v0_results.json', 'training_progress.json']],
               'budget': {'actual_training_steps': 100}}
        Path(job['log']).write_text('old log\n')
        return snapshot, captured['supervisor'], job, gate, worker_ready

    def policy_artifacts(self, job, mismatch=False):
        import torch
        output = Path(job['output_dir'])
        actor = torch.nn.Linear(2, 1)
        rms = {'obs': {'mean': [0., 1.], 'var': [1., 1.], 'count': 3.}}
        torch.save([actor, rms], str(output / 'Unimal-v0.pt'))
        weights = {key: value.detach().clone() for key, value in actor.state_dict().items()}
        if mismatch:
            weights['weight'] += 1
        state = {'iteration': 99, 'identity': {'ppo': {'NUM_ENVS': 1, 'TIMESTEPS': 1}},
                 'model_state': weights, 'ob_rms': rms}
        torch.save(state, str(output / 'last_training_state.pt'))
        (output / 'Unimal-v0_results.json').write_text(json.dumps({'reward': [1.]}))
        (output / 'training_progress.json').write_text(json.dumps({'iteration': 99, 'completed_training_steps': 100}))

    def controller(self, snapshot, old_supervisor, job):
        row = dict(job, pid=snapshot['pid'], status='running', started_unix=time.time()-30, attempts=1)
        (self.run / 'pipeline_state.json').write_text(json.dumps({'jobs': {job['id']: row}}))
        handoff = {'schema': 'loki_process_handoff_v1', 'run_dir': str(self.run),
                   'supervisor': old_supervisor, 'jobs': {job['id']: dict(snapshot, stage='evolution')}}
        (self.run / 'handoff.json').write_text(json.dumps(handoff))
        controller = pipeline.Pipeline(self.run, concurrency=4, poll_interval=.01)
        controller.report = mock.Mock()
        self.controllers.append(controller)
        return controller

    def test_orphan_is_preserved_until_evolution_and_completes_with_unknown_exit(self):
        snapshot, old, job, gate, _ = self.orphan()
        self.policy_artifacts(job)
        controller = self.controller(snapshot, old, job)
        self.assertFalse(controller.children)
        self.assertIn(job['id'], controller.pending_adoptions)
        # A single-job pre-evolution stage must not be blocked by old trainers.
        pre = {'id': 'precheck', 'stage': 'clustering', 'command': [sys.executable, '-c', 'pass'],
               'cwd': str(self.run), 'log': str(self.run/'precheck.log'), 'expected_files': []}
        controller.stage('clustering', [pre], concurrency=1)
        self.assertTrue(process_is_running(snapshot['pid']))
        controller.adopt_pending([job])
        process = controller.children[job['id']][0]
        self.assertEqual(process.pid, snapshot['pid'])
        self.assertEqual(adoption.process_info(process.pid)['start_ticks'], snapshot['start_ticks'])
        self.assertNotEqual(adoption.process_info(process.pid)['ppid'], os.getpid())
        gate.touch()
        self.assertTrue(wait_for(lambda: process.poll() is not None))
        controller.reap()
        row = controller.state['jobs'][job['id']]
        self.assertEqual(row['status'], 'completed')
        self.assertIsNone(row['return_code'])
        self.assertTrue(row['exit_status_unknown'])
        self.assertTrue(row['adopted_completion_validation']['actor_equals_final_sidecar'])

    def test_stale_actor_is_not_completed_despite_full_progress_and_valid_zip(self):
        snapshot, old, job, gate, _ = self.orphan()
        self.policy_artifacts(job, mismatch=True)
        controller = self.controller(snapshot, old, job)
        controller.adopt_pending([job])
        process = controller.children[job['id']][0]
        gate.touch()
        self.assertTrue(wait_for(lambda: process.poll() is not None))
        controller.reap()
        row = controller.state['jobs'][job['id']]
        self.assertEqual(row['status'], 'failed')
        self.assertTrue(row['automatic_restart_blocked'])
        self.assertIn('parameters differ', row['error'])
        with self.assertRaisesRegex(RuntimeError, 'cannot be automatically restarted'):
            controller.start(job)

    def test_snapshot_rejects_pid_reuse_wrong_argv_cgroup_gpu_and_boot(self):
        snapshot, _, job, _, _ = self.orphan()
        for key, value in [('start_ticks', snapshot['start_ticks']+1), ('argv', ['wrong']),
                           ('cgroup', 'wrong'), ('cuda_visible_devices', '0'), ('boot_id', 'wrong')]:
            altered = dict(snapshot, **{key: value})
            with self.assertRaises(ValueError):
                adoption.AdoptedProcess(altered, job['command'], snapshot['cgroup'], '')
        self.assertTrue(process_is_running(snapshot['pid']))

    def test_exit_race_is_unknown_instead_of_controller_failure(self):
        snapshot, _, job, _, _ = self.orphan()
        process = adoption.AdoptedProcess(snapshot, job['command'], snapshot['cgroup'], '')
        self.addCleanup(process.close)
        poller = mock.Mock()
        poller.poll.side_effect = [[], [(process.fd, select.POLLIN)]]
        with mock.patch.object(adoption.select, 'poll', return_value=poller), \
                mock.patch.object(process, '_verify_live', side_effect=ProcessLookupError()):
            self.assertIsNone(process.poll())
            self.assertEqual(process.poll(), adoption.UNKNOWN_EXIT_STATUS)

    def test_group_cleanup_kills_orphan_worker_without_touching_other_group(self):
        snapshot, _, job, _, worker_ready = self.orphan(workers=True)
        other, _, _, _, _ = self.orphan(name='unrelated')
        process = adoption.AdoptedProcess(snapshot, job['command'], snapshot['cgroup'], '')
        self.addCleanup(process.close)
        worker = json.loads(worker_ready.read_text())['pid']
        process.signal_group(signal.SIGTERM)
        process.wait(timeout=3)
        process.signal_group(signal.SIGKILL)
        self.assertTrue(wait_for(lambda: not process_is_running(worker)))
        self.assertTrue(process_is_running(other['pid']))


if __name__ == '__main__':
    unittest.main()
