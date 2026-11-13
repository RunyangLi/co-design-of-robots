"""Small interface checks; real geometry/render evidence is saved by preflight."""
import io
from pathlib import Path
import random
import tarfile
import tempfile
import unittest

import torch

from vae.reconstruction_audit import decode_outputs, dfs_parents, read_selected, select_holdout
from tools.util import TOTAL_CATEGORY, BINARY_TOKEN, validity_check


class ReconstructionAuditChecks(unittest.TestCase):
    def test_noncontiguous_archive_groups_remain_paired_and_all_holdout_is_sampled(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "fixture.tar"
            members = [(str(key), role) for key in range(200) for role in ("xml", "pkl", "pt")]
            random.Random(18).shuffle(members)
            with tarfile.open(str(archive), "w") as handle:
                for key, role in members:
                    payload = (key + "/" + role).encode()
                    member = tarfile.TarInfo(key + "." + role)
                    member.size = len(payload)
                    handle.addfile(member, io.BytesIO(payload))
            selection = select_holdout(archive, num_samples=10, seed=42)
            self.assertEqual(selection["population_holdout"], 20)
            self.assertEqual(selection["total_numeric_pt"], 200)
            self.assertEqual(selection, select_holdout(archive, num_samples=10, seed=42))
            self.assertEqual(len(set(selection["keys"])), 10)
            for key, group in read_selected(archive, selection):
                self.assertEqual(int(key) % 10, 0)
                for role, payload in group.items():
                    self.assertEqual(payload, (key + "/" + role).encode())

    def test_category_argmax_and_strict_logit_threshold(self):
        continuous = torch.full((1, 11, 4), .25)
        logits = torch.zeros((1, 11, TOTAL_CATEGORY + BINARY_TOKEN))
        logits[:, :, TOTAL_CATEGORY] = 1
        depth = torch.zeros((1, 11, 11))
        decoded = decode_outputs(continuous, logits, depth)[0]
        self.assertEqual(tuple(decoded.shape), (11, 14))
        self.assertTrue(torch.equal(decoded[:, :4], torch.full((11, 4), .25)))
        self.assertTrue(torch.all(decoded[:, 8] == 1))
        self.assertTrue(torch.all(decoded[:, 9:13] == 0))
        with self.assertRaisesRegex(ValueError, "no EOS"):
            validity_check(decoded)

    def test_predicted_depth_parentage_and_invalid_output_are_not_repaired(self):
        decoded = torch.zeros((11, 14))
        decoded[1:5, 8] = 1
        decoded[4, 12] = 1
        decoded[:5, 13] = torch.tensor([0, 1, 2, 1, 2])
        sequence = validity_check(decoded)
        self.assertEqual(sequence, 5)
        self.assertEqual(dfs_parents(decoded, sequence), [-1, 0, 1, 0, 3])
        broken = decoded.clone()
        broken[2, 13] = 5
        with self.assertRaises(ValueError):
            validity_check(broken)
        self.assertEqual(float(broken[2, 13]), 5)


if __name__ == "__main__":
    unittest.main()
