"""sim.py - A simulated pan-tilt camera for closed-loop testing without the rig.

Idea: treat a wide recorded video (or your live webcam) as 'the world' and cut
a smaller window out of it. The window is the virtual camera. Pan/tilt
commands move the window, so the whole loop
    detect -> filter -> control -> serial command -> camera moves -> detect ...
runs on your laptop exactly like it will on the rig.

The virtual servos have realistic imperfections, so the tuning carries over:
    * latency           - a command takes effect `latency_s` later
                          (serial + Arduino + servo start-up)
    * first-order lag   - the servo approaches the target with time constant
                          `servo_time_constant_s`
    * rate limit        - max speed `servo_max_rate` command-units per second
    * gain              - one command unit moves the view by
                          `pan_gain_views` view widths (85 deg per unit on the real
                          rig / ~60 deg camera field of view ~= 1.4)

Sign convention in the simulator: +pan moves the view right, +tilt moves it
down. So pan_sign = tilt_sign = +1 is correct here; on the real rig you may
need to flip one of them ('x' / 'y' keys in the app).
"""
import math
from collections import deque

import cv2


class VirtualPanTiltCamera:
    def __init__(self, source, view_fraction=0.5, servo_time_constant_s=0.08,
                 servo_max_rate=3.0, latency_s=0.05, pan_gain_views=1.4,
                 tilt_gain_views=1.2, **_):
        self.source = source
        self.fps = getattr(source, "fps", 30.0)
        self.frac = view_fraction
        self.tau = servo_time_constant_s
        self.max_rate = servo_max_rate
        self.latency = latency_s
        self.pan_gain, self.tilt_gain = pan_gain_views, tilt_gain_views
        self.t = 0.0
        self.pan = self.tilt = 0.0           # actual (simulated) servo positions
        self.cmd_queue = deque()             # (t_effective, pan, tilt)
        self.target = (0.0, 0.0)
        self.world = None
        self.view_rect = (0, 0, 0, 0)

    def command(self, pan, tilt):
        """Called by SimRig when a serial command is 'sent'."""
        self.cmd_queue.append((self.t + self.latency, pan, tilt))

    def _step_servos(self, dt):
        while self.cmd_queue and self.cmd_queue[0][0] <= self.t:
            _, p, q = self.cmd_queue.popleft()
            self.target = (p, q)
        a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
        max_step = self.max_rate * dt
        for name, tgt in (("pan", self.target[0]), ("tilt", self.target[1])):
            cur = getattr(self, name)
            step = max(-max_step, min(max_step, (tgt - cur) * a))
            setattr(self, name, cur + step)

    def read(self):
        ok, world, t = self.source.read()
        if not ok:
            return False, None, t
        dt = max(t - self.t, 1e-3) if self.t else 1.0 / self.fps
        self.t = t
        self._step_servos(dt)
        H, W = world.shape[:2]
        vw, vh = int(W * self.frac), int(H * self.frac)
        cx = W / 2 + self.pan * self.pan_gain * vw
        cy = H / 2 + self.tilt * self.tilt_gain * vh
        x0 = int(min(max(cx - vw / 2, 0), W - vw))
        y0 = int(min(max(cy - vh / 2, 0), H - vh))
        self.world, self.view_rect = world, (x0, y0, vw, vh)
        view = world[y0:y0 + vh, x0:x0 + vw]
        view = cv2.resize(view, (W, H), interpolation=cv2.INTER_LINEAR)
        return True, view, t

    def world_preview(self, width=240):
        """Small picture of the whole world with the camera's view drawn on it."""
        if self.world is None:
            return None
        H, W = self.world.shape[:2]
        s = width / W
        img = cv2.resize(self.world, (width, int(H * s)))
        x, y, w, h = (int(v * s) for v in self.view_rect)
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
        return img

    def release(self):
        self.source.release()
