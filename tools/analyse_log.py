"""analyse_log.py - Turn one or more run logs into README-ready numbers and plots.

    python tools/analyse_log.py logs/serial_A_kalman_*.csv
    python tools/analyse_log.py logs/a.csv logs/b.csv --out results

For each log it prints a Markdown table row with:
    detection rate, mean / median / 95th-percentile / RMS centring error (px and
    % of frame width), mean FPS, mean processing time, commands sent per second,
    and jitter (mean absolute second difference of the pan/tilt commands)
and saves plots: error vs time, commands vs time, raw vs filtered x position.
"""
import argparse
import csv
import glob
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def col(name):
        return np.array([float(r[name]) if r[name] not in ("", None) else np.nan for r in rows])
    return {k: col(k) for k in ("t", "fps", "proc_ms", "detected", "raw_x", "raw_y", "est_x",
                                "est_y", "err_px", "err_x_px", "err_y_px", "pan", "tilt",
                                "sent", "width")}


def stats(d):
    det = d["detected"] == 1
    e = d["err_px"][det]                        # error only where the object was seen
    w = np.nanmedian(d["width"])
    pan, tilt = d["pan"], d["tilt"]
    jitter = np.nanmean(np.abs(np.diff(pan, 2)) + np.abs(np.diff(tilt, 2))) if len(pan) > 2 else np.nan
    dur = d["t"][-1] - d["t"][0] if len(d["t"]) > 1 else 1
    return {
        "frames": len(d["t"]),
        "det_%": 100 * det.mean(),
        "mean_err": np.nanmean(e), "median_err": np.nanmedian(e),
        "p95_err": np.nanpercentile(e, 95) if e.size else np.nan,
        "rms_err": math.sqrt(np.nanmean(e ** 2)) if e.size else np.nan,
        "mean_err_%w": 100 * np.nanmean(e) / w,
        "fps": np.nanmean(d["fps"]), "proc_ms": np.nanmean(d["proc_ms"]),
        "cmd_per_s": np.nansum(d["sent"]) / max(dur, 1e-6),
        "jitter_x1000": 1000 * jitter,
    }


def plot(d, name, out):
    t = d["t"] - d["t"][0]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(t, d["err_x_px"], label="error x")
    ax[0].plot(t, d["err_y_px"], label="error y")
    ax[0].set_ylabel("centring error (px)")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].legend(loc="upper right")
    ax[1].plot(t, d["pan"], label="pan")
    ax[1].plot(t, d["tilt"], label="tilt")
    ax[1].set_ylabel("command (-1..1)")
    ax[1].legend(loc="upper right")
    ax[2].plot(t, d["raw_x"], ".", ms=3, label="raw detection x")
    ax[2].plot(t, d["est_x"], label="filtered x")
    ax[2].set_ylabel("x (px)")
    ax[2].set_xlabel("time (s)")
    ax[2].legend(loc="upper right")
    fig.suptitle(name)
    fig.tight_layout()
    p = os.path.join(out, name + ".png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = [p for pattern in a.logs for p in glob.glob(pattern)]
    hdr = ("| log | frames | detected % | mean err px | median | 95th % | RMS | mean err % width "
           "| FPS | proc ms | cmds/s | jitter x1000 |")
    print(hdr)
    print("|" + "---|" * 12)
    for p in paths:
        d = load(p)
        s = stats(d)
        name = os.path.splitext(os.path.basename(p))[0]
        print(f"| {name} | {s['frames']} | {s['det_%']:.1f} | {s['mean_err']:.1f} | {s['median_err']:.1f} "
              f"| {s['p95_err']:.1f} | {s['rms_err']:.1f} | {s['mean_err_%w']:.1f} | {s['fps']:.1f} "
              f"| {s['proc_ms']:.1f} | {s['cmd_per_s']:.1f} | {s['jitter_x1000']:.2f} |")
        plot(d, name, a.out)
    print(f"\nplots saved in {a.out}/")


if __name__ == "__main__":
    main()
