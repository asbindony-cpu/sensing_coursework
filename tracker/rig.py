"""rig.py - Talking to the pan-tilt rig.

PanTiltSerial protocol (firmware is fixed, see usage.md in its repository):
    * 115200 baud
    * command: "<pan> <tilt>\\n", both floats in -1.0..+1.0, "0.0 0.0" = centre
    * reply:   "OK" after each valid command (no newline after it)
    * the board prints a usage banner on boot, and the Arduino resets when the
      port is opened, so we wait ~2 s and throw the banner away
    * with DETACH_WHEN_IDLE the servos go limp ~1 s after the last move;
      re-sending the same command re-attaches them -> we send a keep-alive

Classes (same interface so the app does not care which one it gets):
    SerialRig - the real board over pyserial
    MockRig   - no hardware: acknowledges instantly, logs and plots commands
    SimRig    - drives the simulated camera in sim.py (closed-loop testing)

Flow control in send():
    1. clamp values to -1..+1 (never send anything out of range)
    2. do not send while waiting for the previous OK (until ack_timeout)
    3. never send faster than max_rate_hz
    4. skip commands that changed by less than min_delta (no flooding) but
       resend every keepalive_s so the servos hold position
"""
import time
from collections import deque


def clamp(v, lo=-1.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def format_command(pan, tilt):
    """Format a command exactly as the firmware expects (max 32 chars)."""
    return f"{clamp(pan):.3f} {clamp(tilt):.3f}\n"


class BaseRig:
    """Shared flow-control logic. Subclasses implement _write() and _read_acks()."""

    name = "base"

    def __init__(self, max_rate_hz=40, ack_timeout_s=0.15, min_delta=0.004,
                 keepalive_s=0.7, clock=None, **_):
        # clock: wall clock for the real rig. For mock/sim runs on recorded video
        # the app swaps in the *video* clock, so flow control behaves the same
        # whether the video is processed in real time or as fast as possible.
        self.clock = clock or time.perf_counter
        self.min_interval = 1.0 / max_rate_hz
        self.ack_timeout = ack_timeout_s
        self.min_delta = min_delta
        self.keepalive = keepalive_s
        self.last_sent = None            # (pan, tilt)
        self.t_sent = -1e9               # time of last send (long ago)
        self.awaiting_ack = False
        self.sent_count = 0
        self.ack_count = 0
        self.timeouts = 0
        self.ack_latencies = deque(maxlen=200)   # seconds, for the overlay/README
        self.connected = True
        self.status = "ready"
        self.history = deque(maxlen=300)         # (t, pan, tilt) for plotting

    # ---- to be provided by subclasses ----
    def _write(self, line):
        raise NotImplementedError

    def _read_acks(self):
        """Return the number of OKs received since last call."""
        raise NotImplementedError

    # ---- public API ----
    def poll(self):
        """Read acknowledgements. Call once per frame."""
        n = self._read_acks()
        now = self.clock()
        if n > 0:
            self.ack_count += n
            if self.awaiting_ack:
                self.ack_latencies.append(now - self.t_sent)
            self.awaiting_ack = False
        elif self.awaiting_ack and now - self.t_sent > self.ack_timeout:
            self.timeouts += 1           # board missed it / busy: allow next send
            self.awaiting_ack = False

    def send(self, pan, tilt, force=False):
        """Send a command if flow control allows it. Returns True if sent."""
        pan, tilt = clamp(pan), clamp(tilt)
        now = self.clock()
        self.poll()
        if not self.connected:
            return False
        if not force:
            if self.awaiting_ack:
                return False
            if now - self.t_sent < self.min_interval:
                return False
            if self.last_sent is not None:
                change = max(abs(pan - self.last_sent[0]), abs(tilt - self.last_sent[1]))
                if change < self.min_delta and now - self.t_sent < self.keepalive:
                    return False
        try:
            self._write(format_command(pan, tilt))
        except Exception as exc:          # serial unplugged etc.
            self._on_error(exc)
            return False
        self.last_sent, self.t_sent = (pan, tilt), now
        self.awaiting_ack = True
        self.sent_count += 1
        self.history.append((now, pan, tilt))
        return True

    def _on_error(self, exc):
        self.connected = False
        self.status = f"error: {exc}"

    @property
    def mean_ack_ms(self):
        if not self.ack_latencies:
            return float("nan")
        return 1000.0 * sum(self.ack_latencies) / len(self.ack_latencies)

    def close(self):
        pass


class SerialRig(BaseRig):
    """The real PanTiltSerial Arduino."""

    name = "serial"

    def __init__(self, port, baud=115200, **kw):
        super().__init__(**kw)
        import serial                      # pyserial; imported here so mock mode works without it
        self._serial_mod = serial
        self.port, self.baud = port, baud
        self.ser = None
        self._buf = ""
        self._t_reconnect = 0.0
        self._open()

    def _open(self):
        self.ser = self._serial_mod.Serial(self.port, self.baud, timeout=0, write_timeout=0.05)
        time.sleep(2.0)                    # Arduino auto-resets when the port opens
        self.ser.reset_input_buffer()      # discard the boot banner
        self.connected, self.status = True, f"connected {self.port}"
        self.awaiting_ack = False
        self.send(0.0, 0.0, force=True)    # start centred

    def _write(self, line):
        self.ser.write(line.encode("ascii"))

    def _read_acks(self):
        if not self.connected:
            self._try_reconnect()
            return 0
        try:
            waiting = self.ser.in_waiting
            if waiting:
                self._buf += self.ser.read(waiting).decode("ascii", errors="ignore")
        except Exception as exc:
            self._on_error(exc)
            return 0
        # "OK" has no newline, so count occurrences and keep any partial "O"
        n = self._buf.count("OK")
        if n:
            self._buf = self._buf[self._buf.rfind("OK") + 2:]
        self._buf = self._buf[-4:]         # keep buffer tiny (banner text etc.)
        return n

    def _try_reconnect(self):
        now = time.perf_counter()
        if now - self._t_reconnect < 2.0:
            return
        self._t_reconnect = now
        try:
            if self.ser:
                self.ser.close()
            self._open()
        except Exception as exc:
            self.status = f"reconnecting... ({exc})"

    def close(self):
        try:
            if self.ser and self.connected:
                self.ser.write(format_command(0.0, 0.0).encode("ascii"))  # park at centre
                time.sleep(0.05)
                self.ser.close()
        except Exception:
            pass


class MockRig(BaseRig):
    """Pretends to be the board: every command is acknowledged after `ack_delay_s`."""

    name = "mock"

    def __init__(self, ack_delay_s=0.004, **kw):
        super().__init__(**kw)
        self.ack_delay = ack_delay_s
        self.status = "mock rig (no hardware)"
        self.log = []                      # every line that would be sent

    def _write(self, line):
        self.log.append((self.clock(), line.strip()))

    def _read_acks(self):
        if self.awaiting_ack and self.clock() - self.t_sent >= self.ack_delay:
            return 1
        return 0


class SimRig(MockRig):
    """Mock rig that also moves the simulated camera (see sim.py)."""

    name = "sim"

    def __init__(self, sim_camera, **kw):
        super().__init__(**kw)
        self.sim = sim_camera
        self.status = "simulated rig + virtual camera"

    def _write(self, line):
        super()._write(line)
        pan, tilt = (float(v) for v in line.split())
        self.sim.command(pan, tilt)
