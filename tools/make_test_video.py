"""make_test_video.py - Build a synthetic test video from a photo of the balls.

The ball is cut out of a sample photo and moved over a background along a
figure-of-eight path, with speed changes and short 'occlusions' (the ball is
hidden for a few frames) so you can test detection, Kalman coasting and the
simulated closed loop before you have recorded real videos.

    python tools/make_test_video.py --object A --out recordings/synthetic_A.mp4
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracker.config import load_objects, resolve_path  # noqa: E402
from tracker.detectors import make_detector  # noqa: E402


def cut_out_ball(photo, profile):
    """Detect the ball in the photo and return (patch, circular alpha mask)."""
    d = make_detector(profile, proc_width=640).detect(photo)
    if d is None:
        raise RuntimeError("ball not found in sample photo")
    r = int(d.size * 0.98)
    x, y = int(d.x), int(d.y)
    patch = photo[y - r:y + r, x - r:x + r].copy()
    mask = np.zeros(patch.shape[:2], np.float32)
    cv2.circle(mask, (r, r), r, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    return patch, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", choices=["A", "B"], default="A")
    ap.add_argument("--photo", default="samples/both_balls_2.jpg")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--size", default="1280x960", help="world size WxH")
    ap.add_argument("--radius", type=int, default=45, help="ball radius in px")
    a = ap.parse_args()

    out = a.out or f"recordings/synthetic_{a.object}.mp4"
    os.makedirs(os.path.dirname(resolve_path(out)), exist_ok=True)
    W, H = (int(v) for v in a.size.split("x"))
    photo = cv2.imread(resolve_path(a.photo))
    patch, mask = cut_out_ball(photo, load_objects()[a.object])
    d = 2 * a.radius
    patch = cv2.resize(patch, (d, d), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (d, d))[..., None]

    # background: the empty table at the top of the photo, stretched to fill the world
    bg = cv2.resize(photo[: photo.shape[0] // 3], (W, H))
    fps = 30
    n = int(a.seconds * fps)
    vw = cv2.VideoWriter(resolve_path(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    rng = np.random.default_rng(1)
    phase = 0.0
    for i in range(n):
        t = i / fps
        speed = 0.5 if t < a.seconds / 3 else (1.0 if t < 2 * a.seconds / 3 else 1.6)  # slow -> normal -> fast
        phase += speed * 2 * math.pi / 8.0 / fps
        cx = W / 2 + 0.22 * W * math.sin(phase)
        cy = H / 2 + 0.18 * H * math.sin(2 * phase)
        frame = bg.copy()
        hidden = (int(t * 10) % 37) in (5, 6, 7)        # brief occlusions
        if not hidden:
            x0, y0 = int(cx - a.radius), int(cy - a.radius)
            roi = frame[y0:y0 + d, x0:x0 + d].astype(np.float32)
            frame[y0:y0 + d, x0:x0 + d] = (patch * mask + roi * (1 - mask)).astype(np.uint8)
        noise = rng.normal(0, 4, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        vw.write(frame)
    vw.release()
    print(f"wrote {out} ({n} frames, {W}x{H})")


if __name__ == "__main__":
    main()
