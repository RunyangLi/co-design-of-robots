"""CPU integration checks; all probe/fixture files remain under test_outputs/."""
import hashlib
import json
from pathlib import Path
import time
import unittest

from audit_incremental import generation


class GenerationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = generation.REPOSITORY / 'audit_incremental/test_outputs' / str(time.time_ns())
        generation.setup_worker(cls.output, population=500000, min_limbs=4, max_limbs=10)
        cls.raw = generation.REPOSITORY / 'derl/webdataset/ft'
        cls.existing_xml = next(path for path in (cls.raw/'xml').glob('*.xml')
                                if (cls.raw/'unimal_init'/(path.stem+'.pkl')).is_file())

    def test_existing_read_matches_official_and_preserves_bytes(self):
        import numpy as np
        path = self.existing_xml
        pkl = self.raw/'unimal_init'/(path.stem+'.pkl')
        before = (path.read_bytes(), pkl.read_bytes())
        result = generation.inspect_existing(path, pkl)
        self.assertEqual(result['status'], 'ok', result)
        direct_id, direct_features = generation.OFFICIAL_ORIENTATIONS(str(path))
        self.assertEqual(direct_id, result['body_id'])
        self.assertTrue(np.array_equal(np.asarray(result['orientations']), np.asarray(direct_features)))
        self.assertEqual((path.read_bytes(), pkl.read_bytes()), before)
        self.assertEqual(result['xml_sha256'], hashlib.sha256(before[0]).hexdigest())
        self.assertEqual(result['pkl_sha256'], hashlib.sha256(before[1]).hexdigest())

    def test_incomplete_pair_is_preserved_and_generation_refuses_overwrite(self):
        body_id = 'fixture-incomplete'
        path = self.output/'xml'/(body_id+'.xml')
        payload = b'<partial-test-fixture/>'
        path.write_bytes(payload)
        result = generation.inspect_existing(path)
        self.assertEqual(result['error_kind'], 'incomplete_pair')
        result = generation.generate_one(1,body_id)
        self.assertEqual(result['error_kind'], 'id_collision')
        self.assertEqual(path.read_bytes(), payload)

    def test_mismatched_stems_are_rejected_without_touching_inputs(self):
        original_pkl = self.raw/'unimal_init'/(self.existing_xml.stem+'.pkl')
        other = self.output/'unimal_init/not-the-same-id.pkl'
        other.write_bytes(original_pkl.read_bytes())
        before = other.read_bytes()
        result = generation.inspect_existing(self.existing_xml, other)
        self.assertEqual(result['error_kind'], 'id_mismatch')
        self.assertEqual(other.read_bytes(), before)

    def test_real_official_generation_and_duplicate_id_protection(self):
        body_id = '0-0-inctest' + str(time.time_ns())
        result = generation.generate_one(0, body_id)
        self.assertEqual(result['status'], 'ok', result)
        xml, pkl = Path(result['xml']), Path(result['pkl'])
        before = (xml.read_bytes(), pkl.read_bytes())
        again = generation.generate_one(0, body_id)
        self.assertEqual(again['error_kind'], 'id_collision')
        self.assertEqual((xml.read_bytes(),pkl.read_bytes()), before)
        record = json.loads(Path(result['claim']).read_text())
        self.assertEqual(record['status'], 'completed')
        from tools.evolution import limb_count_pop_init
        self.assertIs(generation.OFFICIAL_GENERATOR, limb_count_pop_init)
        (self.output/'real_probe.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    unittest.main()
