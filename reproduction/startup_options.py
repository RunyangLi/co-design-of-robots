"""Proof-gated performance options applied only inside a new trainer process."""
import hashlib
import json
import os
from pathlib import Path
import time


SCHEMA = 'loki_performance_options_v1'
PROOF_FORMAT = 'loki_normal_validation_isolated_gpu1_v1'
OUTPUT_CHECKS = ('sampled_value', 'sampled_action', 'sampled_logprob', 'sampled_entropy',
                 'gradient_forward_value', 'gradient_forward_logprob', 'gradient_forward_entropy')
RNG_CHECKS = ('after_act_cpu', 'after_act_cuda', 'after_gradient_cpu', 'after_gradient_cuda')


def validated_proof(path, torch_version, expected_sha256=None):
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and expected_sha256 != digest:
        raise ValueError('Distribution-validation proof SHA256 mismatch')
    proof = json.loads(data)
    if (proof.get('format') != PROOF_FORMAT or proof.get('completed') is not True
            or proof.get('equivalence_passed') is not True):
        raise ValueError('Missing successful distribution-validation equivalence proof')
    if proof.get('torch_version') != torch_version:
        raise ValueError('Distribution-validation proof torch version differs from this process')
    if proof.get('physical_gpu') != 1 or proof.get('gpu0_used') is not False:
        raise ValueError('Distribution-validation proof does not describe the isolated GPU1 test')
    for mode in ('eval', 'train'):
        case = proof.get('equivalence', {}).get(mode, {})
        if any(case.get(key) is not True for key in ('passed', 'all_outputs_bitwise_equal',
                                                    'all_gradients_bitwise_equal', 'all_finite')):
            raise ValueError('Distribution-validation proof failed output/gradient checks: ' + mode)
        if any(case.get('output_checks', {}).get(key) is not True for key in OUTPUT_CHECKS):
            raise ValueError('Distribution-validation proof lacks exact output checks: ' + mode)
        if any(case.get('rng_bitwise_equal', {}).get(key) is not True for key in RNG_CHECKS):
            raise ValueError('Distribution-validation proof lacks exact RNG checks: ' + mode)
        if case.get('gradient_mismatches') != [] or case.get('gradient_parameters_compared', 0) < 1:
            raise ValueError('Distribution-validation proof has missing/mismatched gradients: ' + mode)
    return digest


def apply_startup_options(output_dir):
    """Find the nearest run option file and preserve defaults unless explicitly enabled."""
    import torch
    from torch.distributions import Distribution
    output = Path(output_dir).resolve()
    options_path = next((parent / 'performance_options.json' for parent in [output] + list(output.parents)
                         if (parent / 'performance_options.json').is_file()), None)
    before = bool(Distribution._validate_args)
    audit = {'schema': 'loki_startup_optimizations_v1', 'pid': os.getpid(), 'applied_unix': time.time(),
             'torch_version': torch.__version__, 'output_dir': str(output),
             'options_path': None if options_path is None else str(options_path),
             'disable_distribution_validation': False, 'proof_path': None, 'proof_sha256': None,
             'distribution_validate_args_before': before, 'distribution_validate_args_after': before,
             'other_optimizations_enabled': []}
    enabled = False
    if options_path is not None:
        raw = options_path.read_bytes()
        options = json.loads(raw)
        if options.get('schema') != SCHEMA:
            raise ValueError('Unsupported performance_options.json schema: ' + str(options_path))
        enabled = options.get('disable_distribution_validation', False)
        if not isinstance(enabled, bool):
            raise ValueError('disable_distribution_validation must be a boolean')
        audit['options_sha256'] = hashlib.sha256(raw).hexdigest()
        if enabled:
            specified = options.get('distribution_validation_receipt')
            if not isinstance(specified, str) or not specified:
                raise ValueError('Explicit distribution_validation_receipt is required to enable this option')
            proof_path = Path(specified)
            if not proof_path.is_absolute():
                proof_path = options_path.parent / proof_path
            proof_path = proof_path.resolve(strict=True)
            proof_sha = validated_proof(proof_path, torch.__version__, options.get('distribution_validation_receipt_sha256'))
            audit.update(disable_distribution_validation=True, proof_path=str(proof_path), proof_sha256=proof_sha)
    # Validate and durably record the requested setting before changing the
    # process-local default. A bad proof never changes Distribution behavior.
    audit['distribution_validate_args_after'] = False if enabled else before
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'startup_optimizations.json'
    temporary = destination.with_name(destination.name + '.tmp.' + str(os.getpid()))
    with temporary.open('w') as handle:
        json.dump(audit, handle, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    os.replace(str(temporary), str(destination))
    if enabled:
        Distribution.set_default_validate_args(False)
    print(json.dumps({'startup_optimizations': audit}), flush=True)
    return audit
