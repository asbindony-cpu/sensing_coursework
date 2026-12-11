"""ui.py - On-screen overlay and the tuning control panel.

Two OpenCV windows:
    "Tracker"   - live image with the overlay:
                  * frame centre crosshair + dead-band box
                  * detection outline (green) and raw centre (red dot)
                  * filtered estimate (blue) and predicted lead point (cyan)
                    with a velocity arrow
                  * text panel: object, filter, status, FPS, processing time,
                    centring error, pan/tilt command, serial status
                  * insets: detection mask, pan/tilt command plot, sim world view
    "Controls"  - trackbars to tune HSV range, shape, PID and Kalman live

Keyboard (shown on screen with 'H'):
    1/2/3 object A/B/C     k filter mode      m mask inset     space pause video
    p motors on/off        c centre (home)    x/y flip pan/tilt direction
    t grab template (C)    s save settings    r record video   q / Esc quit
"""
import cv2
import numpy as np

WIN, PANEL = "Tracker", "Controls"

GREEN, RED, BLUE, CYAN = (0, 220, 0), (0, 0, 255), (255, 120, 0), (255, 255, 0)
WHITE, YELLOW, GREY = (255, 255, 255), (0, 255, 255), (160, 160, 160)

HELP = ["1/2/3: object A/B/C", "k: filter raw/ema/kalman", "m: mask inset",
        "p: motors on/off", "c: centre camera", "x / y: flip pan / tilt",
        "t: grab template for C", "s: save settings", "r: record video",
        "space: pause video", "h: hide help", "q: quit"]

# (trackbar name, max value, scale)  value_in_code = trackbar_value * scale
BARS = [("H low", 179, 1), ("H high", 179, 1), ("S low", 255, 1), ("S high", 255, 1),
        ("V low", 255, 1), ("V high", 255, 1), ("Min area", 3000, 1),
        ("Min circ x100", 100, 0.01), ("Kp x100", 500, 0.01), ("Ki x100", 200, 0.01),
        ("Kd x100", 50, 0.01), ("Deadband x1000", 200, 0.001),
        ("Max rate x10", 50, 0.1), ("Kalman accel /100", 100, 100.0),
        ("Kalman meas px", 30, 1.0), ("Lead ms", 300, 0.001)]


def _noop(_):
    pass


class ControlPanel:
    """Trackbar window. read() returns a dict of the current values."""

    def __init__(self):
        cv2.namedWindow(PANEL, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(PANEL, 420, 620)
        for name, mx, _ in BARS:
            cv2.createTrackbar(name, PANEL, 0, mx, _noop)
        self._last = None

    def set(self, values):
        """values: dict name -> value in code units."""
        for name, _, scale in BARS:
            if name in values:
                cv2.setTrackbarPos(name, PANEL, int(round(values[name] / scale)))
        self._last = self.read()

    def read(self):
        return {name: cv2.getTrackbarPos(name, PANEL) * scale for name, _, scale in BARS}

    def changed(self):
        """Return the values if any trackbar moved since last call, else None."""
        cur = self.read()
        if cur != self._last:
            self._last = cur
            return cur
        return None


def profile_to_bars(profile, ctrl, kal):
    v = {"Kp x100": ctrl.kp, "Ki x100": ctrl.ki, "Kd x100": ctrl.kd,
         "Deadband x1000": ctrl.deadband, "Max rate x10": ctrl.max_rate,
         "Kalman accel /100": kal.get("accel_std", 1500), "Kalman meas px": kal.get("meas_std", 4),
         "Lead ms": kal.get("lead_time_s", 0.08)}
    if profile["type"] == "hsv":
        lo, hi = profile["hsv_lower"], profile["hsv_upper"]
        v.update({"H low": lo[0], "S low": lo[1], "V low": lo[2],
                  "H high": hi[0], "S high": hi[1], "V high": hi[2],
                  "Min area": profile["min_area"], "Min circ x100": profile["min_circularity"]})
    return v


# ---------------------------------------------------------------- overlay ----
def _text(img, s, org, color=WHITE, scale=0.5):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _inset(dst, src, corner="tr", margin=8):
    if src is None:
        return
    if src.ndim == 2:
        src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    H, W = dst.shape[:2]
    w = min(src.shape[1], W // 3)
    h = int(src.shape[0] * w / src.shape[1])
    src = cv2.resize(src, (w, h))
    x = W - w - margin if "r" in corner else margin
    y = margin if "t" in corner else H - h - margin
    dst[y:y + h, x:x + w] = src
    cv2.rectangle(dst, (x, y), (x + w, y + h), GREY, 1)


def command_plot(history, width=220, height=90):
    """Strip chart of the last pan (orange) and tilt (magenta) commands."""
    img = np.full((height, width, 3), 30, np.uint8)
    cv2.line(img, (0, height // 2), (width, height // 2), (80, 80, 80), 1)
    if len(history) >= 2:
        h = list(history)[-width:]
        for i, col in ((1, (0, 165, 255)), (2, (255, 0, 255))):
            pts = np.array([[x, int(height / 2 - v[i] * (height / 2 - 4))]
                            for x, v in enumerate(h)], np.int32)
            cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
    _text(img, "pan", (4, 12), (0, 165, 255), 0.4)
    _text(img, "tilt", (40, 12), (255, 0, 255), 0.4)
    return img


def draw_overlay(frame, info, det, track, deadband, show_mask_img=None,
                 plot_img=None, world_img=None, show_help=True):
    """Draw everything onto `frame` (in place) and return it."""
    H, W = frame.shape[:2]
    cx, cy = W // 2, H // 2
    # frame centre + dead-band box
    cv2.drawMarker(frame, (cx, cy), YELLOW, cv2.MARKER_CROSS, 30, 1)
    dbx, dby = int(deadband * W / 2), int(deadband * H / 2)
    cv2.rectangle(frame, (cx - dbx, cy - dby), (cx + dbx, cy + dby), YELLOW, 1)

    if det is not None:
        if det.contour is not None:
            cv2.drawContours(frame, [det.contour], -1, GREEN, 2)
        cv2.circle(frame, (int(det.x), int(det.y)), max(int(det.size), 2), GREEN, 1)
        cv2.circle(frame, (int(det.x), int(det.y)), 4, RED, -1)
    if track is not None and track.valid:
        ex, ey = int(track.x), int(track.y)
        cv2.circle(frame, (ex, ey), 6, BLUE, 2)
        lx, ly = int(track.lead_x), int(track.lead_y)
        cv2.arrowedLine(frame, (ex, ey), (lx, ly), CYAN, 2, tipLength=0.3)
        cv2.circle(frame, (lx, ly), 4, CYAN, -1)
        cv2.line(frame, (cx, cy), (lx, ly), (0, 200, 255), 1, cv2.LINE_AA)  # error vector

    # text panel
    status_col = {"TRACKING": GREEN, "COASTING": YELLOW, "LOST": RED}.get(info["status"], WHITE)
    lines = [
        (info['object_name'], WHITE),
        (f"Status: {info['status']}   filter: {info['filter']}", status_col),
        (f"FPS {info['fps']:.1f}   proc {info['proc_ms']:.1f} ms", WHITE),
        (f"Error x {info['err_x']:+.0f}px  y {info['err_y']:+.0f}px  |e| {info['err']:.0f}px", WHITE),
        (f"Cmd pan {info['pan']:+.3f}  tilt {info['tilt']:+.3f}  {'MOTORS ON' if info['motors'] else 'MOTORS OFF'}",
         GREEN if info["motors"] else RED),
        (f"Rig: {info['rig']}  sent {info['sent']}  ack {info['ack_ms']:.1f} ms", GREY),
    ]
    if info.get("recording"):
        lines.append(("REC", RED))
    y = 20
    for s, col in lines:
        _text(frame, s, (8, y), col)
        y += 20
    if show_help:
        for s in HELP:
            _text(frame, s, (8, y), GREY, 0.42)
            y += 16

    _inset(frame, show_mask_img, "tr")
    _inset(frame, plot_img, "br")
    _inset(frame, world_img, "bl")
    return frame


def window_open(name=WIN):
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False

