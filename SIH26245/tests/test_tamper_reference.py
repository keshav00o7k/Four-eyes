import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from ai.src.tamper.tamper_detector import TamperDetector


class TamperReferenceTests(unittest.TestCase):
    def make_scene(self):
        rng = np.random.default_rng(42)
        gray = rng.integers(30, 220, size=(480, 640), dtype=np.uint8)
        # Add stable geometric structure so ORB has repeatable features.
        for x in range(30, 620, 60):
            cv2.rectangle(gray, (x, 40), (x + 25, 430), 255, 2)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def test_reference_persists_and_reloads(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "camera_reference.npz"
            detector = TamperDetector(reference_path=path, min_reference_features=10)
            scene = self.make_scene()
            result = detector.register_reference(scene)
            self.assertTrue(result["registered"])
            self.assertTrue(path.exists())

            reloaded = TamperDetector(reference_path=path, min_reference_features=10)
            self.assertTrue(reloaded.is_registered)
            result = reloaded.check(scene)
            self.assertTrue(result["ready"])
            self.assertFalse(result["tampered"])

    def test_missing_reference_is_not_reported_as_normal(self):
        detector = TamperDetector()
        result = detector.check(self.make_scene())
        self.assertFalse(result["ready"])
        self.assertFalse(result["tampered"])
        self.assertIn("camera_reference_missing", result["reasons"])

    def test_rejects_empty_frame(self):
        detector = TamperDetector()
        with self.assertRaises(ValueError):
            detector.check(None)


if __name__ == "__main__":
    unittest.main()
