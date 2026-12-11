"""hsv_picker.py - Find good HSV ranges for a new object or new lighting.

    python tools/hsv_picker.py --source 0                    (webcam)
    python tools/hsv_picker.py --source samples/both_balls_1.jpg

Drag a box over the object with the mouse. The script prints the 5th-95th
percentile of H, S and V inside the box and a suggested hsv_lower/hsv_upper
(with a safety margin) that you can paste into config/objects.json.
Press 'q' to quit, any other key to pick again.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracker.camera import open_source  # noqa: E402


def suggest(hsv_roi):
    px = hsv_roi.reshape(-1, 3).astype(np.int32)
    lo = np.percentile(px, 5, axis=0)
    hi = np.percentile(px, 95, axis=0)
    margin = np.array([4, 40, 40])
    lower = np.clip(lo - margin, 0, [179, 255, 255]).astype(int)
    upper = np.clip(hi + margin, 0, [179, 255, 255]).astype(int)
    return lo, hi, lower.tolist(), upper.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    a = ap.parse_args()
    src = open_source(a.source)
    while True:
        ok, frame, _ = src.read()
        if not ok:
            break
        r = cv2.selectROI("drag over the object, ENTER to confirm", frame, False)
        x, y, w, h = (int(v) for v in r)
        if w and h:
            hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
            lo, hi, lower, upper = suggest(hsv[y:y + h, x:x + w])
            print(f"5-95% H {lo[0]:.0f}-{hi[0]:.0f}  S {lo[1]:.0f}-{hi[1]:.0f}  V {lo[2]:.0f}-{hi[2]:.0f}")
            print(f'  "hsv_lower": {lower},\n  "hsv_upper": {upper}')
        if (cv2.waitKey(0) & 0xFF) == ord("q"):
            break
    src.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
