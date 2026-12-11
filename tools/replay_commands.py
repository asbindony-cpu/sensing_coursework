"""replay_commands.py - Play the pan/tilt commands from a log file back to a rig.

Use it to check the rig (or the mock) does what the log says, without needing
the camera or the object:

    python tools/replay_commands.py logs/sim_A_kalman_x.csv --rig mock
    python tools/replay_commands.py logs/sim_A_kalman_x.csv --rig serial --port COM5

It respects the original timing, uses the same flow control as the tracker
(rate limit, wait for OK) and prints how many commands were acknowledged and
the mean OK latency. With --plot it saves a figure of the commands.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracker.config import load_settings  # noqa: E402
from tracker.rig import MockRig, SerialRig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--rig", choices=["mock", "serial"], default="mock")
    ap.add_argument("--port")
    ap.add_argument("--speed", type=float, default=1.0, help="2 = twice as fast")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    with open(a.log, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["sent"] == "1"]
    if not rows:
        sys.exit("no sent commands in this log")
    ser = load_settings()["serial"]
    rig = SerialRig(a.port, **ser) if a.rig == "serial" else MockRig(**ser)

    t0_log, t0 = float(rows[0]["t"]), time.perf_counter()
    for r in rows:
        due = (float(r["t"]) - t0_log) / a.speed
        while time.perf_counter() - t0 < due:
            rig.poll()
            time.sleep(0.001)
        rig.send(float(r["pan"]), float(r["tilt"]), force=False)
    time.sleep(0.2)
    rig.poll()
    print(f"commands in log: {len(rows)}, sent: {rig.sent_count}, OK received: {rig.ack_count}, "
          f"timeouts: {rig.timeouts}, mean OK latency: {rig.mean_ack_ms:.1f} ms")
    rig.close()

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = [float(r["t"]) - t0_log for r in rows]
        plt.figure(figsize=(9, 3))
        plt.plot(t, [float(r["pan"]) for r in rows], label="pan")
        plt.plot(t, [float(r["tilt"]) for r in rows], label="tilt")
        plt.xlabel("time (s)")
        plt.ylabel("command")
        plt.legend()
        plt.tight_layout()
        out = os.path.splitext(a.log)[0] + "_commands.png"
        plt.savefig(out, dpi=110)
        print(f"plot saved: {out}")


if __name__ == "__main__":
    main()
