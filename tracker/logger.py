"""logger.py - Per-frame CSV logging and summary statistics.

One row per processed frame. These logs are the evidence for the README:
centring error, frame rate, detection rate, processing time and the commands
sent. tools/analyse_log.py turns a log into tables and plots, and
tools/replay_commands.py can play the logged commands back to the rig.
"""
import csv
import math
import os
import time

FIELDS = ["t", "frame", "object", "filter", "fps", "proc_ms", "detected",
          "raw_x", "raw_y", "est_x", "est_y", "lead_x", "lead_y", "status",
          "err_x_px", "err_y_px", "err_px", "pan", "tilt", "sent",
          "ack_ms", "width", "height"]


class RunLogger:
    def __init__(self, folder="logs", tag="run"):
        os.makedirs(folder, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(folder, f"{tag}_{stamp}.csv")
        self.f = open(self.path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS)
        self.w.writeheader()
        self.rows = 0
        # running stats for the on-exit summary
        self.err_sum = self.err_sq = 0.0
        self.err_n = self.det_n = 0
        self.fps_sum = self.proc_sum = 0.0

    def log(self, **row):
        self.w.writerow({k: _fmt(row.get(k, "")) for k in FIELDS})
        self.rows += 1
        self.fps_sum += row.get("fps", 0) or 0
        self.proc_sum += row.get("proc_ms", 0) or 0
        if row.get("detected"):
            self.det_n += 1
        e = row.get("err_px")
        if e is not None and e == e:          # skip NaN (object lost)
            self.err_sum += e
            self.err_sq += e * e
            self.err_n += 1

    def summary(self):
        n = max(self.rows, 1)
        en = max(self.err_n, 1)
        return {
            "frames": self.rows,
            "detection_rate_%": 100.0 * self.det_n / n,
            "mean_fps": self.fps_sum / n,
            "mean_proc_ms": self.proc_sum / n,
            "mean_err_px": self.err_sum / en,
            "rms_err_px": math.sqrt(self.err_sq / en),
        }

    def close(self):
        self.f.close()


def _fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.4f}"
    return v
