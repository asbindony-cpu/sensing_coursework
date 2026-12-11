"""app.py - The main tracking loop that connects all the parts.

Information flow for every frame:

    camera.read()                      frame + timestamp
        -> detector.detect(frame,hint) Detection (x, y, size) or None
        -> filter.update(meas, t)      TrackState (smoothed x,y, velocity, lead point)
        -> controller.update(lead,dt)  pan, tilt in -1..+1
        -> rig.send(pan, tilt)         "pan tilt\\n" over serial, waits for "OK"
        -> logger.log(...)             CSV row (error, fps, commands)
        -> ui.draw_overlay(...)        what you see on screen

Hint: the detector is given the filter's prediction, so it prefers the blob
where the object is expected to be.
"""
import math
import os
import time

import cv2
import numpy as np

from . import config as cfg
from .controller import PanTiltController
from .detectors import make_detector
from .filters import FILTER_MODES, LOST, make_filter
from .logger import RunLogger
from . import ui


class TrackerApp:
    def __init__(self, source, rig, settings, objects, object_key="A",
                 headless=False, log_tag="run", sim=None, realtime=True,
                 save_overlay=None, max_frames=None):
        self.source, self.rig, self.sim = source, rig, sim
        self.settings, self.objects = settings, objects
        self.headless = headless
        self.realtime = realtime and type(source).__name__ != "LiveCamera"
        self.max_frames = max_frames
        self.proc_width = settings.get("processing_width", 640)

        self.filter_params = dict(settings["filter"])
        self.filter_mode = self.filter_params.pop("mode", "kalman")
        self.ctrl = PanTiltController(**settings["controller"])
        self.motors = True
        self.show_mask = True
        self.show_help = not headless
        self.paused = False
        self.writer = None             # raw-frame recorder ('r')
        self.overlay_writer_path = save_overlay
        self.overlay_writer = None

        self.logger = RunLogger(os.path.join(cfg.ROOT, "logs"), log_tag)
        self.panel = None if headless else ui.ControlPanel()
        if not headless:
            cv2.namedWindow(ui.WIN, cv2.WINDOW_NORMAL)
        self.select_object(object_key)

    # ------------------------------------------------------------ setup ----
    @staticmethod
    def _load_template(profile):
        path = cfg.resolve_path(profile.get("template", ""))
        img = cv2.imread(path) if os.path.exists(path) else None
        return img

    def select_object(self, key):
        """Switch between objects A / B / C (keys 1, 2, 3)."""
        if key not in self.objects:
            print(f"[app] no profile for object {key}")
            return
        self.obj_key = key
        self.profile = self.objects[key]
        self.detector = make_detector(self.profile, self.proc_width, self._load_template)
        if self.profile["type"] == "orb" and not self.detector.ready:
            print("[app] Object C has no template yet: hold it in view and press 't'")
        self.filt = make_filter(self.filter_mode, self.filter_params)
        self.ctrl.reset_dynamics()
        if self.panel:
            self.panel.set(ui.profile_to_bars(self.profile, self.ctrl, self.filter_params))
        print(f"[app] tracking {self.profile['name']}")

    def apply_panel(self, v):
        """Copy trackbar values into the detector, controller and filter."""
        if self.profile["type"] == "hsv":
            self.profile["hsv_lower"] = [int(v["H low"]), int(v["S low"]), int(v["V low"])]
            self.profile["hsv_upper"] = [int(v["H high"]), int(v["S high"]), int(v["V high"])]
            self.profile["min_area"] = int(v["Min area"])
            self.profile["min_circularity"] = round(v["Min circ x100"], 2)
            self.detector.update_profile(self.profile)
        c = self.ctrl
        c.kp, c.ki, c.kd = v["Kp x100"], v["Ki x100"], v["Kd x100"]
        c.deadband, c.max_rate = v["Deadband x1000"], max(v["Max rate x10"], 0.1)
        fp = self.filter_params
        fp["accel_std"] = max(v["Kalman accel /100"], 100.0)
        fp["meas_std"] = max(v["Kalman meas px"], 1.0)
        fp["lead_time_s"] = v["Lead ms"]
        f = self.filt
        if hasattr(f, "accel_std"):
            f.accel_std, f.meas_std, f.lead = fp["accel_std"], fp["meas_std"], fp["lead_time_s"]
            if f.kf is not None:
                f.kf.measurementNoiseCov = np.eye(2) * f.meas_std ** 2

    def save_settings(self):
        s = self.settings
        s["controller"].update(kp=self.ctrl.kp, ki=self.ctrl.ki, kd=self.ctrl.kd,
                               deadband=self.ctrl.deadband, max_rate=self.ctrl.max_rate,
                               pan_sign=self.ctrl.pan_sign, tilt_sign=self.ctrl.tilt_sign)
        s["filter"] = {"mode": self.filter_mode, **self.filter_params}
        cfg.save_json(cfg.SETTINGS_PATH, s)
        cfg.save_json(cfg.OBJECTS_PATH, self.objects)
        print("[app] settings saved to config/")

    def grab_template(self, frame):
        """Select Object C with the mouse and save it as the ORB template."""
        if self.headless:
            return
        r = cv2.selectROI("Select Object C then press ENTER", frame, False)
        cv2.destroyWindow("Select Object C then press ENTER")
        x, y, w, h = (int(v) for v in r)
        if w < 20 or h < 20:
            return
        tmpl = frame[y:y + h, x:x + w].copy()
        path = cfg.resolve_path(self.objects["C"].get("template", "config/object_c_template.png"))
        cv2.imwrite(path, tmpl)
        self.select_object("C")
        print(f"[app] template saved ({self.detector.set_template(tmpl)} keypoints)")

    # ------------------------------------------------------------- loop ----
    def run(self):
        fps, t_wall_prev, t_prev = 0.0, time.perf_counter(), None
        wall_start, t_first = time.perf_counter(), None
        frame_no = 0
        frame = None
        self._t = 0.0
        if self.rig.name != "serial" and type(self.source).__name__ != "LiveCamera":
            self.rig.clock = lambda: self._t      # flow control in video time
        try:
            while True:
                if not self.paused or frame is None:
                    ok, frame, t = self.source.read()
                    if not ok:
                        print("[app] end of source")
                        break
                if t_first is None:
                    t_first = t
                if self.realtime and not self.headless:       # play video at its real speed
                    lag = (t - t_first) - (time.perf_counter() - wall_start)
                    if lag > 0:
                        time.sleep(lag)

                self._t = t
                t0 = time.perf_counter()
                H, W = frame.shape[:2]
                dt = (t - t_prev) if t_prev is not None else 1.0 / 30
                t_prev = t

                if self.paused:
                    key = self._show(frame, None, self.filt.state, 0.0, fps, frame_no, sent=False)
                    if self._handle_key(key, frame):
                        break
                    t_prev = None
                    continue

                # 1) detect (with the filter's prediction as a hint)
                st = self.filt.state
                hint = (st.x + st.vx * dt, st.y + st.vy * dt) if st.valid else None
                det = self.detector.detect(frame, hint)
                meas = (det.x, det.y) if det else None
                # 2) filter / predict
                track = self.filt.update(meas, t)
                target = (track.lead_x, track.lead_y) if track.valid else None
                # 3) control
                if self.motors:
                    pan, tilt = self.ctrl.update(target, W, H, dt)
                    sent = self.rig.send(pan, tilt)
                else:
                    self.rig.poll()
                    sent = False
                proc_ms = (time.perf_counter() - t0) * 1000.0

                now = time.perf_counter()
                inst = 1.0 / max(now - t_wall_prev, 1e-6)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
                t_wall_prev = now

                # 4) log: error measured from the RAW detection (where the object
                #    really is), falling back to the estimate while coasting
                if det is not None:
                    ex, ey = det.x - W / 2, det.y - H / 2
                elif track.valid:
                    ex, ey = track.x - W / 2, track.y - H / 2
                else:
                    ex = ey = float("nan")
                err = math.hypot(ex, ey)
                self.logger.log(
                    t=t, frame=frame_no, object=self.obj_key, filter=self.filter_mode,
                    fps=fps, proc_ms=proc_ms, detected=int(det is not None),
                    raw_x=det.x if det else float("nan"), raw_y=det.y if det else float("nan"),
                    est_x=track.x, est_y=track.y, lead_x=track.lead_x, lead_y=track.lead_y,
                    status=track.status, err_x_px=ex, err_y_px=ey, err_px=err,
                    pan=self.ctrl.pan, tilt=self.ctrl.tilt, sent=int(sent),
                    ack_ms=self.rig.mean_ack_ms, width=W, height=H)
                frame_no += 1

                key = self._show(frame, det, track, proc_ms, fps, frame_no, sent, ex, ey, err)
                if self._handle_key(key, frame):
                    break
                if self.max_frames and frame_no >= self.max_frames:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    # ------------------------------------------------------------ display ----
    def _show(self, frame, det, track, proc_ms, fps, frame_no, sent,
              ex=float("nan"), ey=float("nan"), err=float("nan")):
        if self.writer is not None:
            self.writer.write(frame)
        if self.panel:
            v = self.panel.changed()
            if v:
                self.apply_panel(v)
        if self.headless and self.overlay_writer_path is None:
            return -1
        vis = frame.copy()
        info = dict(object=self.obj_key, object_name=self.profile["name"],
                    status=track.status if track else LOST, filter=self.filter_mode,
                    fps=fps, proc_ms=proc_ms, err_x=_z(ex), err_y=_z(ey), err=_z(err),
                    pan=self.ctrl.pan, tilt=self.ctrl.tilt, motors=self.motors,
                    rig=self.rig.status if self.rig.connected else "DISCONNECTED",
                    sent=self.rig.sent_count, ack_ms=_z(self.rig.mean_ack_ms),
                    recording=self.writer is not None)
        mask = self.detector.debug_mask if self.show_mask else None
        world = self.sim.world_preview() if self.sim else None
        ui.draw_overlay(vis, info, det, track, self.ctrl.deadband, mask,
                        ui.command_plot(self.rig.history), world, self.show_help)
        if self.overlay_writer_path:
            if self.overlay_writer is None:
                h, w = vis.shape[:2]
                self.overlay_writer = cv2.VideoWriter(self.overlay_writer_path,
                                                      cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            self.overlay_writer.write(vis)
        if self.headless:
            return -1
        cv2.imshow(ui.WIN, vis)
        return cv2.waitKey(1) & 0xFF

    def _handle_key(self, key, frame):
        """Return True to quit."""
        if key in (ord("q"), 27):
            return True
        if not self.headless and not ui.window_open():
            return True
        if key in (ord("1"), ord("2"), ord("3")):
            self.select_object("ABC"[key - ord("1")])
        elif key == ord("k"):
            i = (FILTER_MODES.index(self.filter_mode) + 1) % len(FILTER_MODES)
            self.filter_mode = FILTER_MODES[i]
            self.filt = make_filter(self.filter_mode, self.filter_params)
            print(f"[app] filter -> {self.filter_mode}")
        elif key == ord("m"):
            self.show_mask = not self.show_mask
        elif key == ord("h"):
            self.show_help = not self.show_help
        elif key == ord("p"):
            self.motors = not self.motors
            self.ctrl.reset_dynamics()
        elif key == ord("c"):
            self.ctrl.home()
            self.rig.send(0.0, 0.0, force=True)
        elif key == ord("x"):
            self.ctrl.pan_sign *= -1
            print(f"[app] pan_sign = {self.ctrl.pan_sign}")
        elif key == ord("y"):
            self.ctrl.tilt_sign *= -1
            print(f"[app] tilt_sign = {self.ctrl.tilt_sign}")
        elif key == ord("s"):
            self.save_settings()
        elif key == ord("t"):
            self.grab_template(frame)
        elif key == ord(" "):
            self.paused = not self.paused
        elif key == ord("r"):
            self._toggle_recording(frame)
        return False

    def _toggle_recording(self, frame):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            print("[app] recording stopped")
            return
        os.makedirs(os.path.join(cfg.ROOT, "recordings"), exist_ok=True)
        path = os.path.join(cfg.ROOT, "recordings", time.strftime("rec_%Y%m%d_%H%M%S.mp4"))
        h, w = frame.shape[:2]
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        print(f"[app] recording raw frames to {path}")

    def close(self):
        for w in (self.writer, self.overlay_writer):
            if w is not None:
                w.release()
        self.rig.close()
        self.source.release()
        self.logger.close()
        if not self.headless:
            cv2.destroyAllWindows()
        s = self.logger.summary()
        print(f"[app] log saved: {self.logger.path}")
        print("[app] summary: " + ", ".join(f"{k}={v:.2f}" for k, v in s.items()))
        self.summary = s


def _z(v):
    """NaN -> 0 for display."""
    return 0.0 if v != v else v
