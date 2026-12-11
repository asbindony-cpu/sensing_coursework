"""camera.py - Frame sources.

All sources share one interface:
    read()   -> (ok, frame_bgr, timestamp_s)
    release()

The timestamp matters: the Kalman filter and the PID controller need the real
time between frames (dt). For a live camera this is the wall clock; for a
recorded video it is frame_index / video_fps, so replaying a video gives the
same result every time no matter how fast your laptop processes it.
"""
import platform
import threading
import time

import cv2


class LiveCamera:
    """Webcam reader that runs in a background thread.

    OpenCV buffers several frames inside the driver. If the main loop is slower
    than the camera, cap.read() returns an *old* frame, which adds latency to the
    control loop. The thread keeps reading so we always process the newest frame.
    """

    def __init__(self, index=0, width=640, height=480, fps=30):
        # CAP_DSHOW opens much faster on Windows than the default MSMF backend
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.fps = fps
        self._lock = threading.Lock()
        self._frame, self._stamp, self._seq = None, 0.0, 0
        self._last_seq = -1
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame, self._stamp = frame, time.perf_counter()
                self._seq += 1

    def read(self):
        """Wait (max 1 s) for a frame newer than the last one returned."""
        t_end = time.perf_counter() + 1.0
        while time.perf_counter() < t_end:
            with self._lock:
                if self._frame is not None and self._seq != self._last_seq:
                    self._last_seq = self._seq
                    return True, self._frame.copy(), self._stamp
            time.sleep(0.001)
        return False, None, time.perf_counter()

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


class VideoFile:
    """Recorded video played frame by frame with video-time timestamps."""

    def __init__(self, path, loop=False):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.loop = loop
        self.index = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok:
            return False, None, 0.0
        t = self.index / self.fps
        self.index += 1
        return True, frame, t

    def release(self):
        self.cap.release()


class StillImage:
    """A single photo repeated as a 'video' (handy for tuning HSV ranges)."""

    def __init__(self, path, fps=30.0):
        self.frame = cv2.imread(path)
        if self.frame is None:
            raise RuntimeError(f"Could not read image {path}")
        self.fps = fps
        self.index = 0

    def read(self):
        t = self.index / self.fps
        self.index += 1
        return True, self.frame.copy(), t

    def release(self):
        pass


def open_source(source, width=640, height=480, fps=30, loop=False):
    """Pick the right source: '0'/'1' -> webcam, image file -> still, else video."""
    if str(source).isdigit():
        return LiveCamera(int(source), width, height, fps)
    if str(source).lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        return StillImage(source, fps)
    return VideoFile(source, loop=loop)
