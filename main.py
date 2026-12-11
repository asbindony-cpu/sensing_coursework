"""main.py - Command-line entry point for the pan-tilt tracker.

Examples
--------
Develop with your own webcam, no rig (commands go to a mock rig and the log):
    python main.py --source 0 --rig mock

Replay a recorded video through the pipeline:
    python main.py --source recordings/ball.mp4 --rig mock --object A

Closed-loop simulation (a virtual pan-tilt camera cut out of the video):
    python main.py --source recordings/ball.mp4 --rig sim

The real rig in the lab (the Arduino's COM port is found automatically):
    python main.py --source 1 --rig serial
    python main.py --source 1 --rig serial --port COM5     (or give it yourself)

Batch evaluation without windows (for logging results quickly):
    python main.py --source recordings/ball.mp4 --rig sim --headless
"""
import argparse
import sys

from tracker import config as cfg
from tracker.app import TrackerApp
from tracker.camera import open_source
from tracker.rig import MockRig, SerialRig, SimRig
from tracker.sim import VirtualPanTiltCamera


def find_arduino_port():
    """Return the first serial port that looks like an Arduino (or None)."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    keys = ("arduino", "ch340", "ch341", "usb serial", "usb-serial", "wch", "cp210", "ftdi", "acm")
    for p in ports:
        text = f"{p.device} {p.description} {p.manufacturer or ''}".lower()
        if any(k in text for k in keys):
            return p.device
    # fall back to any port that is not the built-in COM1
    others = [p.device for p in ports if p.device.upper() != "COM1"]
    return others[0] if len(others) == 1 else None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="PDE4446 pan-tilt object tracker")
    p.add_argument("--source", default="0", help="camera index, video file or image")
    p.add_argument("--rig", choices=["serial", "mock", "sim"], default="mock")
    p.add_argument("--port", default="auto", help="serial port, e.g. COM5, or 'auto' to find the Arduino")
    p.add_argument("--object", choices=["A", "B", "C"], default="A")
    p.add_argument("--filter", choices=["kalman", "ema", "raw"], default=None)
    p.add_argument("--headless", action="store_true", help="no windows (batch testing)")
    p.add_argument("--loop", action="store_true", help="loop a video file")
    p.add_argument("--fast", action="store_true", help="process video as fast as possible")
    p.add_argument("--save-overlay", default=None, help="save the annotated video here")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--tag", default=None, help="name prefix for the log file")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    settings, objects = cfg.load_settings(), cfg.load_objects()
    if a.filter:
        settings["filter"]["mode"] = a.filter
    cam = settings["camera"]
    source = open_source(a.source, cam["width"], cam["height"], cam["fps"], loop=a.loop)

    sim = None
    if a.rig == "serial":
        port = find_arduino_port() if a.port == "auto" else a.port
        if not port:
            sys.exit("Arduino not found. Check the cable, then run: python -m serial.tools.list_ports -v")
        print(f"[main] using serial port {port}")
        rig = SerialRig(port, **settings["serial"])
    elif a.rig == "sim":
        sim = VirtualPanTiltCamera(source, **settings["sim"])
        source = sim                       # the app now reads the virtual camera
        rig = SimRig(sim, **settings["serial"])
    else:
        rig = MockRig(**settings["serial"])

    tag = a.tag or f"{a.rig}_{a.object}_{settings['filter']['mode']}"
    app = TrackerApp(source, rig, settings, objects, a.object, headless=a.headless,
                     log_tag=tag, sim=sim, realtime=not a.fast,
                     save_overlay=a.save_overlay, max_frames=a.max_frames)
    app.run()


if __name__ == "__main__":
    main()