"""compare_filters.py - Show the effect of the Kalman filter (evidence for the README).

Runs the same recorded video through the simulated closed loop three times,
once per filter mode (raw, ema, kalman), and also with artificially dropped
detections, then prints a comparison table and saves a plot of the x position
estimates.

    python tools/compare_filters.py --video recordings/ball_A_normal.mp4 --object A
"""
import argparse
import contextlib
import csv
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracker import config as cfg  # noqa: E402
from tracker.app import TrackerApp  # noqa: E402
from tracker.camera import open_source  # noqa: E402
from tracker.rig import SimRig  # noqa: E402
from tracker.sim import VirtualPanTiltCamera  # noqa: E402


class DroppingDetector:
    """Wraps a detector and throws away every n-th detection (simulated misses)."""

    def __init__(self, det, every):
        self.det, self.every, self.i = det, every, 0

    def __getattr__(self, k):
        return getattr(self.det, k)

    def detect(self, frame, hint=None):
        self.i += 1
        d = self.det.detect(frame, hint)
        return None if self.every and self.i % self.every < 2 else d


def run(video, obj, mode, drop_every):
    s, o = cfg.load_settings(), cfg.load_objects()
    s["filter"]["mode"] = mode
    sim = VirtualPanTiltCamera(open_source(video), **s["sim"])
    app = TrackerApp(sim, SimRig(sim, **s["serial"]), s, o, obj, headless=True,
                     log_tag=f"compare_{obj}_{mode}_drop{drop_every}", sim=sim, realtime=False)
    if drop_every:
        app.detector = DroppingDetector(app.detector, drop_every)
    with contextlib.redirect_stdout(io.StringIO()):
        app.run()
    return app.logger.path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--object", default="A")
    ap.add_argument("--drop-every", type=int, default=6,
                    help="drop 2 detections every N frames in the second test")
    a = ap.parse_args()
    from analyse_log import load, stats  # same folder
    print("| filter | dropped detections | tracked frames % | mean err px | 95th % px | jitter x1000 |")
    print("|---|---|---|---|---|---|")
    for drop in (0, a.drop_every):
        for mode in ("raw", "ema", "kalman"):
            path = run(a.video, a.object, mode, drop)
            d = load(path)
            s = stats(d)
            with open(path, newline="") as f:
                tracked = sum(r["status"] != "LOST" for r in csv.DictReader(f)) / max(s["frames"], 1)
            print(f"| {mode} | {'2 every ' + str(drop) if drop else 'none'} | {100 * tracked:.1f} "
                  f"| {s['mean_err']:.1f} | {s['p95_err']:.1f} | {s['jitter_x1000']:.2f} |")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
