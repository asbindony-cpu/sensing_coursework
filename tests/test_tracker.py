"""Unit tests - run with:  python -m unittest discover tests -v

They check each part on its own, without a camera or the rig:
    * detectors find both balls in the sample photos (and the right one)
    * the Kalman filter smooths, coasts through missed frames and gives up later
    * the controller clamps, respects the dead-band and holds when lost
    * serial commands are formatted/clamped correctly and flow control works
"""
import math
import os
import sys
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tracker.config import load_objects  # noqa: E402
from tracker.controller import PanTiltController  # noqa: E402
from tracker.detectors import ORBDetector, make_detector  # noqa: E402
from tracker.filters import COASTING, LOST, TRACKING, KalmanTracker  # noqa: E402
from tracker.rig import MockRig, format_command  # noqa: E402

# approximate ball centres in the sample photos (full resolution 1512x2016)
EXPECTED = {
    "both_balls_1.jpg": {"A": (1083, 898), "B": (549, 961)},
    "both_balls_2.jpg": {"A": (1094, 1094), "B": (436, 1106)},
    "both_balls_3.jpg": {"A": (408, 1090), "B": (1117, 1019)},
}


class TestDetectors(unittest.TestCase):
    def test_balls_in_sample_photos(self):
        objs = load_objects()
        for name, exp in EXPECTED.items():
            img = cv2.imread(os.path.join(ROOT, "samples", name))
            for key, (x, y) in exp.items():
                d = make_detector(objs[key]).detect(img)
                self.assertIsNotNone(d, f"{key} not found in {name}")
                self.assertLess(math.hypot(d.x - x, d.y - y), 80, f"{key} wrong place in {name}")

    def test_empty_frame_gives_none(self):
        img = np.zeros((480, 640, 3), np.uint8)
        for key in ("A", "B"):
            self.assertIsNone(make_detector(load_objects()[key]).detect(img))

    def test_orb_finds_rotated_template(self):
        rng = np.random.default_rng(0)
        tmpl = (rng.integers(0, 255, (120, 160)) > 128).astype(np.uint8) * 255
        tmpl = cv2.cvtColor(cv2.resize(tmpl, (320, 240), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        scene = np.full((480, 640, 3), 90, np.uint8)
        M = cv2.getRotationMatrix2D((160, 120), 25, 0.8)
        rot = cv2.warpAffine(tmpl, M, (320, 240), borderValue=(90, 90, 90))
        scene[150:390, 250:570] = rot
        det = ORBDetector({"type": "orb"}, template=tmpl)
        d = det.detect(scene)
        self.assertIsNotNone(d)
        self.assertLess(math.hypot(d.x - 410, d.y - 270), 30)


class TestKalman(unittest.TestCase):
    def test_smooths_and_coasts(self):
        kf = KalmanTracker(max_coast_frames=5)
        rng = np.random.default_rng(1)
        t, vxs = 0.0, []
        for i in range(90):                       # object moving at 100 px/s + noise
            t = i / 30
            st = kf.update((100 + 100 * t + rng.normal(0, 3), 200 + rng.normal(0, 3)), t)
            if i >= 30:
                vxs.append(st.vx)
        self.assertEqual(st.status, TRACKING)
        self.assertAlmostEqual(float(np.mean(vxs)), 100, delta=15)   # velocity learned
        st = kf.update(None, t + 1 / 30)          # one missed frame -> coast forward
        self.assertEqual(st.status, COASTING)
        self.assertGreater(st.x, 100 + 100 * t)
        for k in range(2, 8):                     # too many misses -> lost
            st = kf.update(None, t + k / 30)
        self.assertEqual(st.status, LOST)

    def test_rejects_single_outlier(self):
        kf = KalmanTracker(gate_px=80)
        for i in range(20):
            kf.update((300, 300), i / 30)
        st = kf.update((600, 50), 20 / 30)        # one wild false detection
        self.assertLess(math.hypot(st.x - 300, st.y - 300), 20)


class TestController(unittest.TestCase):
    def test_moves_towards_object_and_clamps(self):
        c = PanTiltController(kp=2, ki=0, kd=0, max_rate=10)
        for _ in range(500):
            pan, tilt = c.update((640, 0), 640, 480, 1 / 30)   # object at far right/top
        self.assertEqual(pan, 1.0)
        self.assertEqual(tilt, -1.0)

    def test_deadband_and_hold(self):
        c = PanTiltController(deadband=0.05, ki=0, kd=0)
        self.assertEqual(c.update((325, 242), 640, 480, 1 / 30), (0.0, 0.0))
        c.pan, c.tilt = 0.3, -0.2
        self.assertEqual(c.update(None, 640, 480, 1 / 30), (0.3, -0.2))


class TestRig(unittest.TestCase):
    def test_format_and_clamp(self):
        self.assertEqual(format_command(0.5, -0.25), "0.500 -0.250\n")
        self.assertEqual(format_command(3, -7), "1.000 -1.000\n")
        self.assertLessEqual(len(format_command(-1, -1)), 32)

    def test_flow_control(self):
        now = [0.0]
        rig = MockRig(max_rate_hz=20, ack_delay_s=0.01, clock=lambda: now[0])
        self.assertTrue(rig.send(0.1, 0.1))
        self.assertFalse(rig.send(0.2, 0.2))      # still waiting for OK / too soon
        now[0] = 0.06
        self.assertTrue(rig.send(0.2, 0.2))
        now[0] = 0.12
        self.assertFalse(rig.send(0.2001, 0.2))   # change too small -> not sent
        now[0] = 1.0
        self.assertTrue(rig.send(0.2001, 0.2))    # but keep-alive resends it
        self.assertEqual(rig.ack_count, 2)


if __name__ == "__main__":
    unittest.main()
