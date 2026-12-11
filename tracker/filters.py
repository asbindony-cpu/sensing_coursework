"""filters.py - Position estimators that sit between the detector and controller.

Three interchangeable modes (press 'k' in the app to cycle and compare them):
    raw     - use the detection as it is (jittery, no help when detection drops)
    ema     - exponential moving average (smooth but always *behind* the object)
    kalman  - constant-velocity Kalman filter (smooth AND predictive)

Common interface:
    update(detection_xy_or_None, t) -> TrackState
    reset()

The Kalman filter (state = [x, y, vx, vy]):
  * predict step - moves the estimate forward using the velocity, so when a
    frame has no detection it 'coasts' along the predicted path (bridges missed
    frames) for up to `max_coast_frames`, then declares the object lost
  * correct step - blends prediction and measurement weighted by their noise
    (accel_std = how fast the hand can change speed, meas_std = detector jitter)
  * lead / latency compensation - the controller is given x + vx * lead_time,
    i.e. where the object WILL be when the camera has finished moving
    (camera exposure + processing + serial + servo delay ~ 50-100 ms)
  * gating - a measurement more than `gate_px` away from the prediction is
    treated as an outlier (e.g. a false detection) unless it repeats
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

TRACKING, COASTING, LOST = "TRACKING", "COASTING", "LOST"


@dataclass
class TrackState:
    status: str = LOST
    x: float = float("nan")       # filtered position (px)
    y: float = float("nan")
    vx: float = 0.0               # velocity (px/s)
    vy: float = 0.0
    lead_x: float = float("nan")  # position predicted `lead_time` ahead (control target)
    lead_y: float = float("nan")

    @property
    def valid(self):
        return self.status != LOST


class RawFilter:
    """No filtering - baseline for comparison."""

    def __init__(self, **_):
        self.reset()

    def reset(self):
        self.state = TrackState()

    def update(self, meas, t):
        if meas is None:
            self.state = TrackState()
        else:
            self.state = TrackState(TRACKING, meas[0], meas[1], 0, 0, meas[0], meas[1])
        return self.state


class EMAFilter:
    """Exponential moving average: x <- x + alpha * (z - x)."""

    def __init__(self, ema_alpha=0.4, max_coast_frames=5, **_):
        self.alpha = ema_alpha
        self.max_coast = max_coast_frames
        self.reset()

    def reset(self):
        self.state = TrackState()
        self.missed = 0

    def update(self, meas, t):
        st = self.state
        if meas is None:
            self.missed += 1
            if st.valid and self.missed <= self.max_coast:
                st.status = COASTING          # hold last smoothed value
            else:
                self.state = TrackState()
            return self.state
        self.missed = 0
        if not st.valid:
            x, y = meas
        else:
            x = st.x + self.alpha * (meas[0] - st.x)
            y = st.y + self.alpha * (meas[1] - st.y)
        self.state = TrackState(TRACKING, x, y, 0, 0, x, y)
        return self.state


class KalmanTracker:
    """Constant-velocity Kalman filter built on cv2.KalmanFilter."""

    def __init__(self, accel_std=1500.0, meas_std=4.0, lead_time_s=0.08,
                 max_coast_frames=12, gate_px=120, **_):
        self.accel_std = accel_std
        self.meas_std = meas_std
        self.lead = lead_time_s
        self.max_coast = max_coast_frames
        self.gate = gate_px
        self.reset()

    def reset(self):
        self.kf = None
        self.t_last = None
        self.missed = 0
        self.outliers = 0
        self.state = TrackState()

    def _init(self, z, t):
        kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float64)
        kf.measurementNoiseCov = np.eye(2) * self.meas_std ** 2
        kf.statePost = np.array([[z[0]], [z[1]], [0.0], [0.0]])
        # start uncertain about velocity, confident about position
        kf.errorCovPost = np.diag([self.meas_std ** 2, self.meas_std ** 2, 500.0 ** 2, 500.0 ** 2])
        self.kf, self.t_last = kf, t
        self.missed = self.outliers = 0

    def _set_dt(self, dt):
        """Rebuild F and Q for the actual time step (frame rate is not constant)."""
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        self.kf.transitionMatrix = F
        # discrete white-noise acceleration model
        q = self.accel_std ** 2
        g = np.array([[0.5 * dt * dt], [dt]])
        Q1 = q * (g @ g.T)
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = Q1
        Q[np.ix_([1, 3], [1, 3])] = Q1
        self.kf.processNoiseCov = Q

    def update(self, meas, t):
        if self.kf is None:
            if meas is None:
                return self.state
            self._init(meas, t)
            return self._publish(TRACKING)

        dt = min(max(t - self.t_last, 1e-3), 0.2)
        self.t_last = t
        self._set_dt(dt)
        pred = self.kf.predict()

        if meas is not None:
            d = math.hypot(meas[0] - pred[0, 0], meas[1] - pred[1, 0])
            if d > self.gate and self.outliers < 2:
                self.outliers += 1          # probably a false detection: ignore it
                meas = None
            elif d > self.gate:
                self._init(meas, t)         # it repeated: the object really jumped
                return self._publish(TRACKING)

        if meas is None:
            self.missed += 1
            if self.missed > self.max_coast:
                self.reset()
                return self.state
            # no correction: statePost must follow the prediction
            self.kf.statePost = self.kf.statePre.copy()
            self.kf.errorCovPost = self.kf.errorCovPre.copy()
            return self._publish(COASTING)

        self.missed = self.outliers = 0
        self.kf.correct(np.array([[meas[0]], [meas[1]]], np.float64))
        return self._publish(TRACKING)

    def _publish(self, status):
        x, y, vx, vy = self.kf.statePost[:, 0]
        # damp the velocity used for lead while coasting so we do not run away
        lead = self.lead if status == TRACKING else self.lead * 0.5
        self.state = TrackState(status, x, y, vx, vy, x + vx * lead, y + vy * lead)
        return self.state


def make_filter(mode, params):
    return {"raw": RawFilter, "ema": EMAFilter, "kalman": KalmanTracker}[mode](**params)


FILTER_MODES = ["kalman", "ema", "raw"]
