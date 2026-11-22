"""Isolated GPU1-only numerical/performance check of distribution validation.

Never changes model source, optimizer state, production configuration or a live
training process. The caller must run this outside a production timing window.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--fixture-dir', type=Path, default=Path('/tmp/loki-candidate-cache-proof-vlf9qxg3'))
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--rounds', type=int, default=4)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        parser.error('This isolated benchmark requires CUDA_VISIBLE_DEVICES=1; GPU0 is forbidden')
    if not 100 <= args.iterations <= 300:
        parser.error('Use 100..300 act calls per timed block')
    import numpy as np
    import torch
    from torch.distributions import Distribution
    from metamorph.config import cfg
    from metamorph.algos.ppo.envs import make_env
    from metamorph.algos.ppo.model import Agent
    output = args.run_dir / 'performance/20261114/distribution_validation'
    output.mkdir(parents=True, exist_ok=True)
    target = output.parent / 'distribution_validation_benchmark.json'
    receipt = {'format': 'loki_normal_validation_isolated_gpu1_v1', 'formal_training_results': False,
               'physical_gpu': 1, 'gpu0_used': False, 'production_source_modified': False,
               'production_processes_modified': False, 'started_unix': time.time(),
               'iterations_per_block': args.iterations, 'rounds_per_mode': args.rounds,
               'warmup_calls_per_block': 20, 'timer_d2h_policy': 'No per-step D2H or scalar reads added; CUDA events and synchronization only at block boundaries. Existing validation=True synchronizations are part of the measured path.'}
    source = args.run_dir / 'evolution/cluster_00/Unimal-v0.pt'
    config_path = source.parent / 'config.yaml'
    for attempt in range(4):
        try:
            before = source.stat()
            blob = source.read_bytes()
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                assert archive.testzip() is None
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('Checkpoint changed while taking read-only snapshot')
            break
        except (ValueError, zipfile.BadZipFile, AssertionError):
            if attempt == 3:
                raise
            time.sleep(.1)
    snapshot = output / 'actor_snapshot.pt'
    snapshot.write_bytes(blob)
    actor, ob_rms = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=False)
    cfg.merge_from_file(str(config_path))
    cfg.ENV.WALKER_DIR = str(args.fixture_dir)
    cfg.ENV.WALKERS = [str(i) for i in range(20)]
    cfg.LOKI.TRAIN = True
    cfg.MODEL.MAX_LIMBS = 12
    cfg.MODEL.MAX_JOINTS = 20
    cfg.PPO.NUM_ENVS = 32
    # This is only the isolated gradient fixture size; production config is untouched.
    cfg.PPO.BATCH_SIZE = 32
    cfg.DEVICE = 'cpu'
    env = make_env('Unimal-eval-v0', 3429, 0, xml_file='0', tmp_sample=True)()
    try:
        raw = env.reset()
    finally:
        env.close()
    observations = {key: np.repeat(np.asarray(value)[None], 32, axis=0) for key, value in raw.items()}
    for key, rms in (ob_rms or {}).items():
        observations[key] = np.clip((observations[key]-rms.mean) / np.sqrt(rms.var+1e-8), -10., 10.)
    fixture = {key: torch.from_numpy(np.asarray(value)).float() for key, value in observations.items()}
    assert fixture['obs_padding_mask'].bool().any() and not fixture['obs_padding_mask'].bool().all()
    assert fixture['act_padding_mask'].bool().any()
    fixture_path = output / 'observation_batch32_cpu.pt'
    torch.save(fixture, str(fixture_path))
    receipt.update(actor_checkpoint_source=str(source), actor_checkpoint_sha256=digest(blob),
                   actor_checkpoint_snapshot=str(snapshot), config_source=str(config_path),
                   config_sha256=digest(config_path.read_bytes()), fixture_source=str(args.fixture_dir / 'tmp_samples/xml/0.xml'),
                   fixture_xml_sha256=digest((args.fixture_dir / 'tmp_samples/xml/0.xml').read_bytes()),
                   fixture_path=str(fixture_path), observation_shapes={key: list(value.shape) for key, value in fixture.items()},
                   observation_sha256={key: digest(value.numpy().tobytes()) for key, value in fixture.items()},
                   padding_obs_true=int(fixture['obs_padding_mask'].bool().sum()),
                   padding_action_true=int(fixture['act_padding_mask'].bool().sum()),
                   normalization='Frozen checkpoint ob_rms, clip10, epsilon1e-8; statistics not updated',
                   gradient_fixture_only_batch_size_override=32,
                   cpu_preparation_initialized_cuda=torch.cuda.is_initialized())
    assert not torch.cuda.is_initialized(), 'CPU preparation unexpectedly initialized CUDA'
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK
    torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
    torch.cuda.set_device(0)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(.012, 0)
    cfg.DEVICE = 'cuda:0'
    device = torch.device('cuda:0')
    actor.to(device)
    observation = {key: value.to(device) for key, value in fixture.items()}
    agent = Agent(actor)
    receipt.update(torch_version=torch.__version__, numpy_version=np.__version__, python=sys.version,
                   gpu_name=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   cudnn_benchmark=torch.backends.cudnn.benchmark,
                   cudnn_deterministic=torch.backends.cudnn.deterministic,
                   allocator_limit_fraction=.012)
    original_validation = Distribution._validate_args
    checks, timings = {}, []

    def cpu_rng():
        return torch.get_rng_state().clone()

    def cuda_rng():
        return [state.clone() for state in torch.cuda.get_rng_state_all()]

    def run_case(validate, training, initial_cpu, initial_cuda):
        actor.train(training)
        Distribution.set_default_validate_args(validate)
        torch.set_rng_state(initial_cpu)
        torch.cuda.set_rng_state_all(initial_cuda)
        actor.zero_grad(set_to_none=True)
        with torch.no_grad():
            value, pi, _, _ = actor(observation)
            action = pi.sample()
            logp = pi.log_prob(action)
            mask = observation['act_padding_mask'].bool()
            logp[mask] = 0
            logp = logp.sum(-1, keepdim=True)
            entropy = pi.entropy()
            entropy[mask] = 0
            entropy = entropy.mean()
        tensors = {key: val.detach().cpu().clone() for key, val in
                   [('sampled_value', value), ('sampled_action', action), ('sampled_logprob', logp), ('sampled_entropy', entropy)]}
        after_act_cpu, after_act_cuda = cpu_rng(), cuda_rng()
        val2, _, logp2, entropy2 = actor(observation, act=action)
        loss = val2.square().mean() + logp2.mean() - .01 * entropy2
        loss.backward()
        tensors.update({key: val.detach().cpu().clone() for key, val in
                        [('gradient_forward_value', val2), ('gradient_forward_logprob', logp2), ('gradient_forward_entropy', entropy2)]})
        gradients = {name: None if param.grad is None else param.grad.detach().cpu().clone()
                     for name, param in actor.named_parameters()}
        return {'tensors': tensors, 'gradients': gradients,
                'after_act_cpu': after_act_cpu, 'after_act_cuda': after_act_cuda,
                'after_gradient_cpu': cpu_rng(), 'after_gradient_cuda': cuda_rng()}

    try:
        for training in [False, True]:
            torch.manual_seed(2087)
            torch.cuda.manual_seed_all(2087)
            initial_cpu, initial_cuda = cpu_rng(), cuda_rng()
            baseline = run_case(True, training, initial_cpu, initial_cuda)
            candidate = run_case(False, training, initial_cpu, initial_cuda)
            exact = {name: torch.equal(value, candidate['tensors'][name]) for name, value in baseline['tensors'].items()}
            gradient_equal = {name: ((value is None and candidate['gradients'][name] is None)
                                    or (value is not None and candidate['gradients'][name] is not None
                                        and torch.equal(value, candidate['gradients'][name])))
                              for name, value in baseline['gradients'].items()}
            rng_equal = {key: torch.equal(baseline[key], candidate[key]) for key in ['after_act_cpu', 'after_gradient_cpu']}
            rng_equal.update({key: len(baseline[key]) == len(candidate[key]) and all(torch.equal(a,b) for a,b in zip(baseline[key], candidate[key]))
                              for key in ['after_act_cuda', 'after_gradient_cuda']})
            finite = all(torch.isfinite(value).all().item() for value in candidate['tensors'].values())
            finite = finite and all(value is None or torch.isfinite(value).all().item() for value in candidate['gradients'].values())
            case = {'all_outputs_bitwise_equal': all(exact.values()), 'output_checks': exact,
                    'all_gradients_bitwise_equal': all(gradient_equal.values()), 'gradient_parameters_compared': len(gradient_equal),
                    'gradient_mismatches': [name for name, equal in gradient_equal.items() if not equal],
                    'rng_bitwise_equal': rng_equal, 'all_finite': finite,
                    'passed': all(exact.values()) and all(gradient_equal.values()) and all(rng_equal.values()) and finite}
            checks['train' if training else 'eval'] = case
            print(json.dumps({'equivalence_mode': 'train' if training else 'eval', **case}), flush=True)
        actor.zero_grad(set_to_none=True)
        for training in [False, True]:
            actor.train(training)
            for round_index in range(args.rounds):
                for validate in ([True, False] if round_index % 2 == 0 else [False, True]):
                    Distribution.set_default_validate_args(validate)
                    torch.manual_seed(4300+round_index)
                    torch.cuda.manual_seed_all(4300+round_index)
                    for _ in range(20):
                        agent.act(observation)
                    torch.cuda.synchronize()
                    start_event = torch.cuda.Event(enable_timing=True)
                    stop_event = torch.cuda.Event(enable_timing=True)
                    started_cpu, started_wall = time.process_time(), time.perf_counter()
                    start_event.record()
                    for _ in range(args.iterations):
                        agent.act(observation)
                    stop_event.record()
                    stop_event.synchronize()
                    row = {'mode': 'train' if training else 'eval', 'round': round_index,
                           'validate_args': validate, 'act_calls': args.iterations,
                           'wall_seconds': time.perf_counter()-started_wall,
                           'process_cpu_seconds': time.process_time()-started_cpu,
                           'cuda_elapsed_ms': start_event.elapsed_time(stop_event)}
                    timings.append(row)
                    print(json.dumps(row), flush=True)
        summaries = {}
        for mode in ['eval', 'train']:
            values = {}
            for validate in [True, False]:
                selected = [row for row in timings if row['mode'] == mode and row['validate_args'] == validate]
                values[str(validate).lower()] = {key: statistics.median([row[key]/args.iterations for row in selected])
                                                for key in ['wall_seconds', 'process_cpu_seconds', 'cuda_elapsed_ms']}
            values['median_wall_speedup'] = values['true']['wall_seconds']/values['false']['wall_seconds']
            values['median_cuda_elapsed_speedup'] = values['true']['cuda_elapsed_ms']/values['false']['cuda_elapsed_ms']
            summaries[mode] = values
        receipt.update(completed=True, equivalence=checks, equivalence_passed=all(row['passed'] for row in checks.values()),
                       timed_blocks=timings, timing_summary=summaries,
                       cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                       cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                       memory_limit_note='Allocator capped at 1.2% of physical GPU1 RAM; driver/library context memory is additional.',
                       timing_limitations='One repeated, real normalized padded observation with batch32; act microbenchmark while four production jobs remain active. Does not establish end-to-end RL speedup.',
                       finished_unix=time.time())
        result = subprocess.run(['nvidia-smi', '--id=1', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],capture_output=True,text=True)
        receipt['own_nvml_memory_mib'] = next((float(line.split(',')[1].strip()) for line in result.stdout.splitlines()
                                              if line.split(',')[0].strip() == str(os.getpid())), None)
        temporary = target.with_name(target.name+'.tmp')
        temporary.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        os.replace(str(temporary),str(target))
        print(json.dumps({'receipt':str(target),'equivalence_passed':receipt['equivalence_passed'],'timing_summary':summaries,
                          'own_nvml_memory_mib':receipt['own_nvml_memory_mib']}),flush=True)
    finally:
        Distribution.set_default_validate_args(original_validation)


if __name__ == '__main__':
    main()
