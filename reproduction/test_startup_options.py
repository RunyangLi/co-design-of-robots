"""CPU-only tests of startup gating; synthetic proof fixtures are not measurements."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.distributions import Distribution

from reproduction import startup_options as options


class StartupOptionsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='loki_startup_options_fixture_')
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name)
        self.output = self.run / 'evolution/cluster_fixture'
        previous = Distribution._validate_args
        self.addCleanup(Distribution.set_default_validate_args, previous)
        Distribution.set_default_validate_args(True)

    def configure(self, invalid=False, bad_sha=False):
        case = {'passed': True, 'all_outputs_bitwise_equal': True,
                'all_gradients_bitwise_equal': True, 'all_finite': True,
                'output_checks': dict.fromkeys(options.OUTPUT_CHECKS, True),
                'rng_bitwise_equal': dict.fromkeys(options.RNG_CHECKS, True),
                'gradient_mismatches': [], 'gradient_parameters_compared': 1}
        proof = {'format': options.PROOF_FORMAT, 'completed': True, 'equivalence_passed': True,
                 'physical_gpu': 1, 'gpu0_used': False, 'torch_version': torch.__version__,
                 'equivalence': {'eval': case, 'train': case}, 'synthetic_unit_fixture': True}
        if invalid:
            proof['equivalence']['train']['rng_bitwise_equal']['after_gradient_cuda'] = False
        path = self.run / 'fixture_proof.json'
        path.write_text(json.dumps(proof))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        config = {'schema': options.SCHEMA, 'disable_distribution_validation': True,
                  'distribution_validation_receipt': path.name,
                  'distribution_validation_receipt_sha256': 'bad' if bad_sha else sha}
        (self.run / 'performance_options.json').write_text(json.dumps(config))
        return path, sha

    def test_missing_options_preserve_the_current_process_default(self):
        audit = options.apply_startup_options(self.output)
        self.assertTrue(Distribution._validate_args)
        self.assertFalse(audit['disable_distribution_validation'])
        Distribution.set_default_validate_args(False)
        options.apply_startup_options(self.output)
        self.assertFalse(Distribution._validate_args)

    def test_explicit_option_requires_proof_and_records_process_local_application(self):
        path, sha = self.configure()
        audit = options.apply_startup_options(self.output)
        self.assertFalse(Distribution._validate_args)
        self.assertTrue(audit['disable_distribution_validation'])
        self.assertEqual(audit['proof_path'], str(path))
        self.assertEqual(audit['proof_sha256'], sha)
        self.assertEqual(json.loads((self.output / 'startup_optimizations.json').read_text()), audit)
        self.assertFalse(torch.cuda.is_initialized())

    def test_false_equivalence_field_rejects_without_changing_default(self):
        self.configure(invalid=True)
        with self.assertRaisesRegex(ValueError, 'RNG'):
            options.apply_startup_options(self.output)
        self.assertTrue(Distribution._validate_args)
        self.assertFalse((self.output / 'startup_optimizations.json').exists())

    def test_proof_hash_mismatch_rejects_without_changing_default(self):
        self.configure(bad_sha=True)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            options.apply_startup_options(self.output)
        self.assertTrue(Distribution._validate_args)


if __name__ == '__main__':
    unittest.main()
