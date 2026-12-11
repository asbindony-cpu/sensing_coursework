"""record_video.py - Record test videos from your webcam for offline development.

    python tools/record_video.py --camera 0 --out recordings/ball_A_slow.mp4

Press 'r' to start/stop recording, 'q' to quit. Record each object moving
slowly, at normal hand speed, leaving the frame and coming back, and with
other things in the background - these clips become your test set.
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracker.camera import LiveCamera  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    a = ap.parse_args()
    cam = LiveCamera(a.camera, a.width, a.height, 30)
    writer, path, n = None, None, 0
    while True:
        ok, frame, _ = cam.read()
        if not ok:
            continue
        if writer is not None:
            writer.write(frame)
            n += 1
        vis = frame.copy()
        msg = f"REC {n} frames -> {path}" if writer else "r: record   q: quit"
        cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255) if writer else (0, 255, 0), 2)
        cv2.imshow("record", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("r"):
            if writer is None:
                os.makedirs("recordings", exist_ok=True)
                path = a.out or time.strftime("recordings/rec_%Y%m%d_%H%M%S.mp4")
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                n = 0
            else:
                writer.release()
                print(f"saved {path} ({n} frames)")
                writer = None
        elif k in (ord("q"), 27):
            break
    if writer:
        writer.release()
        print(f"saved {path} ({n} frames)")
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
