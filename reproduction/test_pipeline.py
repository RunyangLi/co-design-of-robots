"""CPU-only regressions for durable pipeline completion, recovery and cleanup.

Run with: python -m unittest reproduction.test_pipeline -v
The fake trainers use only the standard library and temporary files; no GPU,
MuJoCo, actual policy training, or production run directory is touched.
"""
import json
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from reproduction import pipeline


def process_is_running(pid):
    """A killed orphan can remain a zombie until PID 1 reaps it."""
    try:
        fields = Path("/proc/{}/stat".format(pid)).read_text().rsplit(")", 1)[1].split()
        return fields[0] not in ("Z", "X")
    except FileNotFoundError:
        return False


def wait_for(predicate, seconds=5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


class PipelineRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="loki_pipeline_regression_")
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name)
        protocol = {"python": sys.executable,
                    "resources": {"physical_gpu": "", "disk_free_reserve_gib": 0}}
        (self.run / "protocol.json").write_text(json.dumps(protocol))
        old_stop = pipeline.STOP
        pipeline.STOP = False
        self.addCleanup(setattr, pipeline, "STOP", old_stop)
        self.controller = pipeline.Pipeline(self.run, concurrency=1,
                                            report_interval=3600, poll_interval=0.01)
        self.addCleanup(self.controller.close_children)
        # Report rendering is independent of scheduling and can require PDF
        # dependencies.  The report-only CLI itself has a separate regression.
        self.report_patch = mock.patch.object(self.controller, "report")
        self.report_patch.start()
        self.addCleanup(self.report_patch.stop)

    def trainer_job(self, steps=100, name="trainer"):
        output = self.run / name
        script = """
import json
from pathlib import Path
output = Path({output!r})
output.mkdir(parents=True, exist_ok=True)
with (output / 'executions.txt').open('a') as stream:
    stream.write('run\\n')
(output / 'Unimal-v0.pt').write_bytes(b'nonempty CPU-only policy fixture')
(output / 'Unimal-v0_results.json').write_text(json.dumps({{'reward': [1.0]}}))
(output / 'training_progress.json').write_text(json.dumps({{'completed_training_steps': {steps}}}))
""".format(output=str(output), steps=steps)
        return {"id": name, "stage": "evaluation", "command": [sys.executable, "-c", script],
                "cwd": str(self.run), "env": {"CUDA_VISIBLE_DEVICES": ""},
                "log": str(self.run / (name + ".log")), "output_dir": str(output),
                "expected_files": [str(output / name) for name in
                                   ("Unimal-v0.pt", "Unimal-v0_results.json", "training_progress.json")],
                "budget": {"actual_training_steps": 100}}

    def finish_job(self, job):
        self.controller.start(job)
        process = self.controller.children[job["id"]][0]
        process.wait(timeout=5)
        self.controller.reap()
        return self.controller.state["jobs"][job["id"]]

    def runtime(self, cap, stagger=0):
        pipeline.write_json(self.run / "runtime_settings.json",
                            {"max_concurrent_jobs": cap, "launch_stagger_seconds": stagger})

    def gated_job(self, name, gate, stage="evolution"):
        job = self.trainer_job(name=name)
        output = Path(job["output_dir"])
        wait = """
import time
from pathlib import Path
Path({output!r}).mkdir(parents=True, exist_ok=True)
Path({started!r}).write_text('ready')
while not Path({gate!r}).is_file():
    time.sleep(0.01)
""".format(output=str(output), started=str(output / "started"), gate=str(gate))
        job["command"][-1] = wait + job["command"][-1]
        job["stage"] = stage
        return job

    @contextmanager
    def running_stage(self, name, jobs, gates, concurrency=None):
        errors = []
        def run():
            try:
                self.controller.stage(name, jobs, concurrency=concurrency)
            except Exception as error:
                errors.append(error)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            yield
        finally:
            for gate in gates:
                gate.touch()
            thread.join(timeout=6)
            if thread.is_alive():
                pipeline.STOP = True
                thread.join(timeout=3)
            self.assertFalse(thread.is_alive(), "Temporary scheduler did not stop")
        if errors:
            raise errors[0]

    def test_live_cap_increases_and_decrease_preserve_existing_trainers(self):
        gate = self.run / "release"
        jobs = [self.gated_job("job{}".format(i), gate) for i in range(8)]
        self.runtime(2)
        with self.running_stage("evolution", jobs, [gate]):
            self.assertTrue(wait_for(lambda: len(self.controller.children) == 2))
            initial = {entry[0].pid for entry in list(self.controller.children.values())}
            self.runtime(4)
            self.assertTrue(wait_for(lambda: len(self.controller.children) == 4))
            self.runtime(6)
            self.assertTrue(wait_for(lambda: len(self.controller.children) == 6))
            running = {entry[0].pid for entry in list(self.controller.children.values())}
            self.assertTrue(initial <= running)
            self.runtime(2)
            self.assertTrue(wait_for(lambda: self.controller.state.get("effective_max_concurrent_jobs") == 2))
            time.sleep(.08)
            self.assertEqual({entry[0].pid for entry in list(self.controller.children.values())}, running)
            self.assertTrue(all(process_is_running(pid) for pid in running))
            self.assertFalse((self.run / "job6/started").exists())
        self.assertTrue(all(self.controller.state["jobs"][job["id"]]["status"] == "completed" for job in jobs))

    def test_adaptation_uses_two_plus_two_three_plus_three_and_all_slots(self):
        eval_gate, tune_gate = self.run / "release_eval", self.run / "release_tune"
        jobs = []
        for i in range(8):
            jobs.append(self.gated_job("eval{}".format(i), eval_gate, "evaluation"))
            if i < 3:
                jobs.append(self.gated_job("tune{}".format(i), tune_gate, "finetune"))
        def active(stage):
            return sum(item[2]["stage"] == stage for item in list(self.controller.children.values()))
        self.runtime(4)
        with self.running_stage("adaptation", jobs, [eval_gate, tune_gate]):
            self.assertTrue(wait_for(lambda: active("evaluation") == active("finetune") == 2))
            self.runtime(6)
            self.assertTrue(wait_for(lambda: active("evaluation") == active("finetune") == 3))
            tune_gate.touch()
            self.assertTrue(wait_for(lambda: active("evaluation") == 6 and active("finetune") == 0))
            self.assertEqual(self.controller.state["stages"]["adaptation"]["group_quotas"], {"evaluation": 6})

    def test_launch_stagger_and_fixed_one_job_stage(self):
        gate = self.run / "release_stagger"
        jobs = [self.gated_job("stagger{}".format(i), gate) for i in range(3)]
        self.runtime(4, .12)
        with self.running_stage("evolution", jobs, [gate]):
            self.assertTrue(wait_for(lambda: len(self.controller.children) == 3))
            starts = [self.controller.state["jobs"][job["id"]]["started_unix"] for job in jobs]
            self.assertTrue(all(b-a >= .1 for a, b in zip(starts, starts[1:])))
        gate = self.run / "release_fixed"
        fixed = [self.gated_job("fixed{}".format(i), gate, "clustering") for i in range(2)]
        self.runtime(6, 100)
        with self.running_stage("clustering", fixed, [gate], concurrency=1):
            self.assertTrue(wait_for(lambda: len(self.controller.children) == 1))
            self.assertEqual(self.controller.state["effective_max_concurrent_jobs"], 1)
            self.assertEqual(self.controller.state["effective_launch_stagger_seconds"], 0)

    def test_invalid_runtime_settings_keep_last_valid_cap(self):
        self.runtime(4, 3)
        self.assertEqual(self.controller.refresh_runtime_settings(), (4, 3))
        self.runtime(33)
        self.assertEqual(self.controller.refresh_runtime_settings(), (4, 3))
        self.assertIn("1 to 32", self.controller.state["runtime_settings"]["validation_error"])
        pipeline.write_json(self.run / "runtime_settings.json", {"max_concurrent_jobs": 6,
                            "stage_limits": {"evolution": 6, "adaptation": 4}})
        self.assertEqual(self.controller.refresh_runtime_settings(stage_name="adaptation"), (4, 0))
        self.assertEqual(self.controller.refresh_runtime_settings(1, "clustering"), (1, 0))

    def test_cpu_and_gpu_group_limits_allow_sixteen_plus_two_and_bound_single_branch(self):
        eval_gate, tune_gate = self.run / "cpu_release", self.run / "gpu_release"
        jobs = []
        for i in range(18):
            jobs.append(self.gated_job("cpu_eval{}".format(i), eval_gate, "evaluation"))
            if i < 4:
                jobs.append(self.gated_job("gpu_tune{}".format(i), tune_gate, "finetune"))
        def settings(cap):
            pipeline.write_json(self.run / "runtime_settings.json", {
                "max_concurrent_jobs": cap, "launch_stagger_seconds": 0,
                "group_limits": {"evaluation": 16, "finetune": 2}})
        def active(stage):
            return sum(item[2]["stage"] == stage for item in list(self.controller.children.values()))
        settings(4)
        with self.running_stage("adaptation", jobs, [eval_gate, tune_gate]):
            self.assertTrue(wait_for(lambda: active("evaluation") == active("finetune") == 2))
            settings(18)
            self.assertTrue(wait_for(lambda: active("evaluation") == 16 and active("finetune") == 2))
            tune_gate.touch()
            self.assertTrue(wait_for(lambda: all(self.controller.state["jobs"].get("gpu_tune{}".format(i), {}).get("status") == "completed" for i in range(4))))
            self.assertEqual(active("evaluation"), 16)
            self.assertFalse((self.run / "cpu_eval16/started").exists())
        gate = self.run / "sole_gpu_release"
        tunes = [self.gated_job("sole_tune{}".format(i), gate, "finetune") for i in range(4)]
        with self.running_stage("adaptation", tunes, [gate]):
            self.assertTrue(wait_for(lambda: active("finetune") == 2))
            self.assertFalse((self.run / "sole_tune2/started").exists())

    def test_evolution_is_hard_capped_at_six_even_with_global_and_stage_thirtytwo(self):
        pipeline.write_json(self.run / "runtime_settings.json", {
            "max_concurrent_jobs": 32, "stage_limits": {"evolution": 32, "adaptation": 32}})
        self.assertEqual(self.controller.refresh_runtime_settings(stage_name="evolution"), (6, 0))
        self.assertEqual(self.controller.refresh_runtime_settings(1, "clustering"), (1, 0))
        gate = self.run / "evolution_release"
        jobs = [self.gated_job("bounded_evo{}".format(i), gate) for i in range(8)]
        with self.running_stage("evolution", jobs, [gate]):
            self.assertTrue(wait_for(lambda: len(self.controller.children) == 6))
            self.assertFalse((self.run / "bounded_evo6/started").exists())
            self.assertEqual(self.controller.state["effective_max_concurrent_jobs"], 6)

    def test_exhausted_job_is_isolated_while_healthy_jobs_continue(self):
        gate = self.run / "release_healthy"
        broken = self.trainer_job(steps=50, name="broken")
        healthy = self.gated_job("healthy", gate)
        other = self.trainer_job(name="other")
        self.runtime(2)
        errors = []
        def run():
            try:
                self.controller.stage("evolution", [broken, healthy, other])
            except InterruptedError:
                pass
            except Exception as error:
                errors.append(error)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            self.assertTrue(wait_for(lambda: self.controller.state.get("blocked_jobs") == ["broken"]))
            self.assertTrue(wait_for(lambda: self.controller.state["jobs"].get("other", {}).get("status") == "completed"))
            pid = self.controller.children["healthy"][0].pid
            self.assertTrue(process_is_running(pid))
            self.assertTrue(self.controller.state["needs_attention"])
            gate.touch()
            self.assertTrue(wait_for(lambda: self.controller.state["jobs"]["healthy"].get("status") == "completed"))
            self.assertTrue(thread.is_alive(), "Blocked phase must wait without claiming success")
        finally:
            pipeline.STOP = True
            gate.touch()
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertFalse(errors)

    def test_new_start_records_log_boundary_and_clears_old_stop_errors(self):
        job = self.trainer_job(name="log_boundary")
        previous = b"prior run log\n"
        Path(job["log"]).write_bytes(previous)
        self.controller.state.update(status="interrupted", error="old", message="old stop")
        self.controller.state["jobs"][job["id"]] = {"error": "old", "message": "old stop"}
        row = self.finish_job(job)
        self.assertEqual(row["log_start_offset"], len(previous))
        for item in [row, self.controller.state]:
            self.assertNotIn("error", item)
            self.assertNotIn("message", item)

    def test_existing_policy_with_incomplete_steps_is_not_completed(self):
        job = self.trainer_job(steps=50)
        row = self.finish_job(job)
        self.assertTrue(all(Path(path).is_file() for path in job["expected_files"]))
        self.assertEqual(row["return_code"], 0)
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["training_progress"]["completed_training_steps"], 50)

    def assert_completed_job_recovers(self, damage):
        job = self.trainer_job(name=damage)
        row = self.finish_job(job)
        self.assertEqual(row["status"], "completed")
        self.assertTrue(row.get("artifact_sha256"), "Successful outputs need a SHA256 receipt")
        output = Path(job["output_dir"])
        if damage == "missing_policy":
            (output / "Unimal-v0.pt").unlink()
        elif damage == "corrupt_result_json":
            (output / "Unimal-v0_results.json").write_text("{truncated")
        elif damage == "corrupt_policy":
            (output / "Unimal-v0.pt").write_bytes(b"damaged but nonempty policy fixture")
        else:
            raise AssertionError("Unknown damage fixture")
        # Exercise the scheduler's real restart path, not just output_status.
        self.controller.stage("evaluation", [job], concurrency=1)
        row = self.controller.state["jobs"][job["id"]]
        self.assertEqual(row["status"], "completed")
        self.assertEqual((output / "executions.txt").read_text().splitlines(), ["run", "run"])
        self.assertEqual((output / "Unimal-v0.pt").read_bytes(), b"nonempty CPU-only policy fixture")
        self.assertEqual(json.loads((output / "Unimal-v0_results.json").read_text()), {"reward": [1.0]})

    def test_completed_job_with_missing_policy_is_restarted(self):
        self.assert_completed_job_recovers("missing_policy")

    def test_completed_job_with_corrupt_result_json_is_restarted(self):
        self.assert_completed_job_recovers("corrupt_result_json")

    def test_completed_job_with_corrupt_policy_is_restarted(self):
        self.assert_completed_job_recovers("corrupt_policy")

    def test_report_only_preserves_pipeline_state_bytes(self):
        original = b'{"status": "completed", "jobs": {"old": {"status": "running"}}}\n'
        state = self.run / "pipeline_state.json"
        state.write_bytes(original)
        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            with mock.patch.object(sys, "argv", ["pipeline", "--run-dir", str(self.run), "--report-only"]), \
                    mock.patch.object(pipeline.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as render:
                with self.assertRaises(SystemExit) as result:
                    pipeline.main()
            self.assertEqual(result.exception.code, 0)
            self.assertEqual(state.read_bytes(), original)
            render.assert_called_once()
            self.assertIn("reproduction.report", render.call_args[0][0])
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)

    def test_cancel_kills_parent_and_term_resistant_worker(self):
        ready = self.run / "worker_ready.json"
        worker_script = """
import json, os, signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({ready!r}).write_text(json.dumps({{'worker': os.getpid(), 'parent': os.getppid()}}))
time.sleep(300)
""".format(ready=str(ready))
        parent_script = """
import subprocess, sys, time
subprocess.Popen([sys.executable, '-c', {worker!r}])
time.sleep(300)
""".format(worker=worker_script)
        job = {"id": "cancel_me", "stage": "test", "command": [sys.executable, "-c", parent_script],
               "cwd": str(self.run), "env": {}, "log": str(self.run / "cancel.log"),
               "expected_files": []}
        self.controller.start(job)
        process = self.controller.children[job["id"]][0]
        try:
            self.assertTrue(wait_for(ready.is_file), "Fake worker never became ready")
            pids = json.loads(ready.read_text())
            self.assertEqual(pids["parent"], process.pid)
            self.assertTrue(process_is_running(pids["parent"]))
            self.assertTrue(process_is_running(pids["worker"]))
            pipeline.terminate(signal.SIGTERM, None)
            self.controller.close_children()
            self.assertTrue(wait_for(lambda: not process_is_running(pids["parent"])) , "Training parent survived cancellation")
            self.assertTrue(wait_for(lambda: not process_is_running(pids["worker"])), "Term-resistant worker survived cancellation")
            self.assertEqual(self.controller.state["jobs"][job["id"]]["status"], "interrupted")
            self.assertEqual(self.controller.children, {})
        finally:
            # Even a regression must not leak our temporary subprocesses.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
