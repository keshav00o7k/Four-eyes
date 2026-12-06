import unittest
from ai.src.camera.camera_manager import CameraConfig, CameraManager

class CameraConfigTests(unittest.TestCase):
    def test_usb_index(self):
        c = CameraConfig.from_dict({"device_id":"USB_1", "source":0})
        self.assertEqual(c.source, 0)
    def test_reject_unsupported_scheme(self):
        with self.assertRaises(ValueError):
            CameraConfig.from_dict({"device_id":"CAM1", "source":"file:///etc/passwd"})
    def test_reject_embedded_credentials(self):
        with self.assertRaises(ValueError):
            CameraConfig.from_dict({"device_id":"CAM1", "source":"rtsp://user:pass@192.168.1.2/stream"})
    def test_duplicate_ids(self):
        a = CameraConfig.from_dict({"device_id":"CAM1", "source":0})
        with self.assertRaises(ValueError):
            CameraManager([a,a], lambda *_: None)

if __name__ == '__main__': unittest.main()
