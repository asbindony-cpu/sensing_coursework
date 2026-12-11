"""controller.py - Turns the object's pixel position into pan/tilt commands.

The servos are POSITION servos: the command (-1..+1) is an absolute angle. So
the controller works in 'velocity form': each frame it moves the command by an
amount proportional to the remaining error

    e      = (target - frame_centre) / half_frame_size      (normalised, -1..+1)
    rate   = Kp * e + Ki * integral(e) + Kd * de/dt         (command units / s)
    cmd   += sign * clamp(rate, -max_rate, +max_rate) * dt
    cmd    = clamp(cmd, limits)                             (never outside -1..+1)

Why velocity form: the command naturally holds its value when the error is
zero, so the camera stays where the object is; the step size per second does
not depend on the frame rate; and the rate limit stops violent jumps.

Extra safety / smoothness features:
    deadband   - errors smaller than this are treated as zero -> no jitter when
                 the object is already centred
    derivative - computed on the error, but low-pass filtered, to damp overshoot
    anti-windup- integral is clamped and reset when the object is lost
    hold       - when the object is lost the command is simply not changed
    sign flags - flip pan/tilt direction to match how the rig is mounted
"""


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class PanTiltController:
    def __init__(self, kp=1.2, ki=0.0, kd=0.06, deadband=0.03, max_rate=1.5,
                 pan_sign=1, tilt_sign=1, pan_limits=(-1, 1), tilt_limits=(-1, 1)):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.deadband = deadband
        self.max_rate = max_rate
        self.pan_sign, self.tilt_sign = pan_sign, tilt_sign
        self.pan_limits, self.tilt_limits = tuple(pan_limits), tuple(tilt_limits)
        self.pan, self.tilt = 0.0, 0.0       # current command (start at centre)
        self.reset_dynamics()

    def reset_dynamics(self):
        self.i_x = self.i_y = 0.0
        self.prev_ex = self.prev_ey = None
        self.d_x = self.d_y = 0.0

    def home(self):
        self.pan, self.tilt = 0.0, 0.0
        self.reset_dynamics()

    @staticmethod
    def normalised_error(x, y, width, height):
        """Error of a pixel position from the frame centre, scaled to -1..+1."""
        return (x - width / 2.0) / (width / 2.0), (y - height / 2.0) / (height / 2.0)

    def _axis(self, e, prev, integ, deriv, dt):
        if abs(e) < self.deadband:
            e = 0.0
        integ = clamp(integ + e * dt, -0.5, 0.5)             # anti-windup
        if prev is not None:
            raw_d = (e - prev) / dt
            deriv = 0.7 * deriv + 0.3 * raw_d                 # low-pass the derivative
        rate = self.kp * e + self.ki * integ + self.kd * deriv
        rate = clamp(rate, -self.max_rate, self.max_rate)
        return rate, integ, deriv

    def update(self, target, width, height, dt):
        """target = (x, y) in px or None if the object is lost. Returns (pan, tilt)."""
        dt = clamp(dt, 1e-3, 0.2)
        if target is None:
            self.reset_dynamics()                              # hold position
            return self.pan, self.tilt
        ex, ey = self.normalised_error(target[0], target[1], width, height)
        rx, self.i_x, self.d_x = self._axis(ex, self.prev_ex, self.i_x, self.d_x, dt)
        ry, self.i_y, self.d_y = self._axis(ey, self.prev_ey, self.i_y, self.d_y, dt)
        self.prev_ex, self.prev_ey = ex, ey
        self.pan = clamp(self.pan + self.pan_sign * rx * dt, *self.pan_limits)
        self.tilt = clamp(self.tilt + self.tilt_sign * ry * dt, *self.tilt_limits)
        return self.pan, self.tilt
