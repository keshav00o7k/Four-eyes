import unittest
import numpy as np
from ai.src.output.package import ObservationPackager

class PackagerTests(unittest.TestCase):
    def setUp(self):
        self.p = ObservationPackager(device_id="TEST-DEVICE")

    def test_sample_without_evidence_is_supported(self):
        payload = self.p.create_payload(2, [1, 2, 2], 0, evidence=None, kind="sample")
        self.assertEqual(payload["kind"], "sample")
        self.assertEqual(payload["persons"], 2)
        self.assertIsNone(payload["evidence"])
        self.assertEqual(payload["deviceId"], "TEST-DEVICE")

    def test_tamper_without_evidence_is_supported(self):
        payload = self.p.create_payload(0, [0, 0, 0], 0, evidence=None, tamper={"type":"camera_moved"}, kind="tamper")
        self.assertEqual(payload["kind"], "tamper")
        self.assertIsNone(payload["evidence"])

    def test_legacy_method_remains_available(self):
        payload = self.p.create_sample_observation(1, [1, 1, 1], 0, None)
        self.assertEqual(payload["kind"], "sample")

    def test_invalid_kind_rejected(self):
        with self.assertRaises(ValueError):
            self.p.create_payload(0, [], 0, kind="invalid")

if __name__ == "__main__":
    unittest.main()
