"""Camera tamper detection with explicit, persistent reference enrollment.

The reference file contains only grayscale edge data and ORB descriptors; it
never stores a camera photograph. Load with allow_pickle=False.
"""
from pathlib import Path
import os
import tempfile

import cv2
import numpy as np


class TamperDetector:
    """Detect dark/covered frames and changes from an enrolled camera view."""

    def __init__(
        self,
        target_width=320,
        dark_threshold=25.0,
        blur_threshold=15.0,
        std_threshold=12.0,
        moved_threshold=0.25,
        required_consecutive=2,
        reference_path=None,
        min_reference_features=20,
    ):
        if target_width < 64:
            raise ValueError("target_width must be at least 64")
        if required_consecutive < 1:
            raise ValueError("required_consecutive must be >= 1")
        if not 0.0 <= moved_threshold <= 1.0:
            raise ValueError("moved_threshold must be between 0 and 1")

        self.target_width = int(target_width)
        self.dark_threshold = float(dark_threshold)
        self.blur_threshold = float(blur_threshold)
        self.std_threshold = float(std_threshold)
        self.moved_threshold = float(moved_threshold)
        self.required_consecutive = int(required_consecutive)
        self.min_reference_features = int(min_reference_features)
        self.consecutive_tampered = 0

        self.reference_edges = None
        self.reference_descriptors = None
        self.reference_path = Path(reference_path) if reference_path else None
        self.orb = cv2.ORB_create(nfeatures=1000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        if self.reference_path and self.reference_path.is_file():
            self.load_reference(self.reference_path)

    @property
    def is_registered(self):
        return self.reference_descriptors is not None

    def _resize(self, frame):
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("A non-empty camera frame is required")
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a BGR or grayscale camera frame")
        height, width = frame.shape[:2]
        if width == self.target_width:
            return frame.copy()
        new_height = max(1, int(round(height * self.target_width / float(width))))
        return cv2.resize(frame, (self.target_width, new_height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _edges(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return gray, cv2.Canny(gray, 50, 150)

    def register_reference(self, frame, save_path=None):
        """Explicitly enroll the current trusted camera view and persist it."""
        small = self._resize(frame)
        _, edges = self._edges(small)
        _, descriptors = self.orb.detectAndCompute(edges, None)
        count = 0 if descriptors is None else len(descriptors)
        if count < self.min_reference_features:
            raise ValueError(
                f"Reference has only {count} ORB features; need at least "
                f"{self.min_reference_features}. Use a clear, textured scene."
            )

        self.reference_edges = edges
        self.reference_descriptors = descriptors
        destination = Path(save_path) if save_path else self.reference_path
        if destination:
            self.save_reference(destination)
            self.reference_path = destination

        self.consecutive_tampered = 0
        return {
            "registered": True,
            "width": int(small.shape[1]),
            "height": int(small.shape[0]),
            "keypoints": int(count),
            "reference_path": str(destination) if destination else None,
        }

    def save_reference(self, path=None):
        """Atomically save descriptors/edges; never save raw camera imagery."""
        destination = Path(path) if path else self.reference_path
        if destination is None:
            raise ValueError("No reference path configured")
        if not self.is_registered or self.reference_edges is None:
            raise RuntimeError("Cannot save: camera reference is not registered")
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent))
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(
                    stream,
                    format_version=np.asarray([1], dtype=np.int32),
                    edges=self.reference_edges,
                    descriptors=self.reference_descriptors,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, destination)
            try:
                os.chmod(destination, 0o600)
            except OSError:
                pass  # Windows ACLs are managed separately by the installer.
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def load_reference(self, path=None):
        source = Path(path) if path else self.reference_path
        if source is None or not source.is_file():
            raise FileNotFoundError(f"Camera reference not found: {source}")
        # allow_pickle=False prevents object-array deserialization.
        with np.load(source, allow_pickle=False) as data:
            version = int(data["format_version"][0])
            if version != 1:
                raise ValueError(f"Unsupported camera reference version: {version}")
            edges = data["edges"]
            descriptors = data["descriptors"]
        if edges.ndim != 2 or edges.dtype != np.uint8:
            raise ValueError("Invalid camera reference edge data")
        if descriptors.ndim != 2 or descriptors.shape[1] != 32 or descriptors.dtype != np.uint8:
            raise ValueError("Invalid camera reference descriptors")
        if len(descriptors) < self.min_reference_features:
            raise ValueError("Stored camera reference has insufficient features")
        self.reference_edges = edges.copy()
        self.reference_descriptors = descriptors.copy()
        self.reference_path = source
        self.consecutive_tampered = 0
        return {"registered": True, "keypoints": int(len(descriptors)), "reference_path": str(source)}

    def _check_dark(self, gray):
        mean = float(np.mean(gray))
        return mean < self.dark_threshold, mean

    def _check_covered(self, gray):
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        gray_std = float(np.std(gray))
        covered = blur_score < self.blur_threshold and gray_std < self.std_threshold
        return covered, blur_score, gray_std

    def _check_moved(self, edges):
        if not self.is_registered:
            return False, 0.0, 0
        _, descriptors = self.orb.detectAndCompute(edges, None)
        if descriptors is None or len(descriptors) == 0:
            return True, 0.0, 0
        if len(self.reference_descriptors) < 2:
            return True, 0.0, 0
        matches = self.matcher.knnMatch(self.reference_descriptors, descriptors, k=2)
        good = []
        for pair in matches:
            if len(pair) >= 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good.append(m)
        ratio = len(good) / float(len(self.reference_descriptors))
        return ratio < self.moved_threshold, ratio, len(good)

    def check(self, frame):
        small = self._resize(frame)
        gray, edges = self._edges(small)
        dark, brightness = self._check_dark(gray)
        covered, blur_score, gray_std = self._check_covered(gray)
        moved, match_ratio, good_matches = self._check_moved(edges)

        reasons = []
        if dark:
            reasons.append("camera_dark")
        if covered:
            reasons.append("camera_covered_or_blank")
        if self.is_registered and moved:
            reasons.append("camera_moved_or_redirected")
        if not self.is_registered:
            reasons.append("camera_reference_missing")

        raw_tampered = dark or covered or (self.is_registered and moved)
        if raw_tampered:
            self.consecutive_tampered += 1
        else:
            self.consecutive_tampered = 0

        return {
            "ready": self.is_registered,
            "referenceRegistered": self.is_registered,
            "tampered": bool(self.is_registered and self.consecutive_tampered >= self.required_consecutive),
            "rawTampered": bool(raw_tampered),
            "reasons": reasons,
            "brightness": round(brightness, 2),
            "blurScore": round(blur_score, 2),
            "grayStd": round(gray_std, 2),
            "matchRatio": round(match_ratio, 3),
            "goodMatches": int(good_matches),
            "consecutiveTampered": int(self.consecutive_tampered),
        }

    def reset(self):
        self.consecutive_tampered = 0
