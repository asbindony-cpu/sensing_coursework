LINK FOR THE EXPLANATION VIDEO IN YOUTUBE LINK:https://youtu.be/nphvVwH7Q_o?feature=shared

# Pan-Tilt Object Tracker — PDE4446 Sensing and Control

A Python + OpenCV vision system that detects an object in a USB camera feed and
drives a pan-tilt servo rig (Arduino running the fixedto keep the
object centred in the frame.

**Author:** Asbin Dony A  (M01155024)— MSc Robotics, Middlesex University Dubai

| Object | What | Detection method |
|---|---|---|
| A | Orange ball (accepted as the "tennis ball" by the module leader) | HSV colour blob + circularity |
| B | Small stress-ball football (white with black pentagons) | HSV "white" blob + hole filling + circularity + dark-pattern check |
| C | _Your choice — a textured, non-spherical object (e.g. a book or a snack box)_ | ORB feature matching + RANSAC homography |

---

## 1. Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python main.py --source 0 --rig mock          # webcam, no hardware
python main.py --source 0 --rig sim           # webcam + simulated pan-tilt (closed loop)
python main.py --source 1 --rig serial --port COM5   # the real rig
```

| Option | Meaning |
|---|---|
| `--source` | `0`, `1` … camera index, or a video / image file |
| `--rig` | `serial` (real board), `mock` (logs commands only), `sim` (virtual pan-tilt camera) |
| `--port` | serial port of the Arduino, e.g. `COM5` or `/dev/ttyACM0` |
| `--object` | start with object `A`, `B` or `C` |
| `--filter` | `kalman` (default), `ema` or `raw` |
| `--headless` | no windows — for batch tests |
| `--fast` | process a video as fast as possible instead of at real speed |
| `--save-overlay file.mp4` | save the annotated video (useful for the demo video) |

### Keyboard controls

| Key | Action |
|---|---|
| `1` `2` `3` | switch to object A / B / C |
| `k` | cycle filter: kalman → ema → raw (to show the effect of the Kalman filter) |
| `p` | motors on/off (detection keeps running) |
| `c` | centre the camera |
| `x` / `y` | flip pan / tilt direction (if the rig moves the wrong way) |
| `t` | draw a box around Object C to capture its template |
| `s` | save the tuned values to `config/` |
| `r` | start/stop recording raw frames to `recordings/` |
| `m` | show/hide mask inset, `h` help, `space` pause video, `q` quit |

The **Controls** window has trackbars for the HSV range, minimum area and
circularity, PID gains (Kp, Ki, Kd), dead-band, maximum rate, Kalman noise
values and the prediction lead time. All values apply immediately.

---

## 2. Design and architecture

### 2.1 Information flow

```
 ┌────────────┐  frame + time   ┌────────────┐  (x, y) or None   ┌────────────────┐
 │  camera.py │ ──────────────▶ │detectors.py│ ────────────────▶ │   filters.py   │
 │ LiveCamera │                 │ HSV / ORB  │ ◀── hint (pred.)─ │ Kalman / EMA   │
 │ VideoFile  │                 └────────────┘                   │ predict+correct│
 │ VirtualCam │                                                   └───────┬────────┘
 └─────▲──────┘                                    lead point (x,y)+status│
       │ (sim only: view moves)                                           ▼
 ┌─────┴──────┐   "pan tilt\n" / "OK"   ┌────────────┐  pan, tilt  ┌────────────────┐
 │   rig.py   │ ◀────────────────────── │  app.py    │ ◀────────── │ controller.py  │
 │ SerialRig  │                         │ main loop  │             │ PID, velocity  │
 │ MockRig    │                         │ logger, UI │             │ form, clamps   │
 │ SimRig     │                         └────────────┘             └────────────────┘
 └────────────┘
```

Every frame (`tracker/app.py`, `TrackerApp.run`):

1. **Capture** – `camera.py` returns the newest frame and its timestamp. The
   live camera runs in a background thread so the loop never processes an old,
   buffered frame (this removes latency).
2. **Detect** – the active detector returns the object centre and outline, or
   `None`. It receives the Kalman prediction as a *hint* and prefers the
   candidate closest to it.
3. **Filter / predict** – the Kalman filter smooths the position, estimates
   velocity, coasts through missed frames and predicts the position
   `lead_time` ahead (latency compensation).
4. **Control** – the PID controller converts the error between the predicted
   position and the frame centre into new pan/tilt commands in −1…+1.
5. **Send** – the rig class formats `"<pan> <tilt>\n"`, applies flow control and
   counts the `OK` replies.
6. **Log and display** – one CSV row per frame and the on-screen overlay.

### 2.2 Modules

| File | Responsibility |
|---|---|
| `main.py` | command-line options, builds the parts and starts the app |
| `tracker/camera.py` | threaded webcam reader, video file and still-image sources |
| `tracker/detectors.py` | `HSVBlobDetector` (A, B) and `ORBDetector` (C) |
| `tracker/filters.py` | `KalmanTracker`, `EMAFilter`, `RawFilter` with a common interface |
| `tracker/controller.py` | `PanTiltController` — PID in velocity form, dead-band, clamping |
| `tracker/rig.py` | `SerialRig` (PanTiltSerial protocol), `MockRig`, `SimRig` |
| `tracker/sim.py` | `VirtualPanTiltCamera` — closed-loop simulator with latency and servo lag |
| `tracker/logger.py` | per-frame CSV log and summary statistics |
| `tracker/ui.py` | overlay drawing and the trackbar control panel |
| `config/*.json` | all tunable parameters and object profiles |
| `tools/` | recording, HSV picking, log analysis, filter comparison, command replay |
| `tests/` | unit tests for every module |

### 2.3 Detection (Objects A and B)

`HSVBlobDetector` pipeline, all standard OpenCV calls:

1. resize to ≤ 640 px wide (keeps processing at 2–4 ms per frame)
2. `GaussianBlur` 5×5 to reduce sensor noise
3. `cvtColor` to **HSV** — hue describes colour independently of brightness,
   so the threshold is much less sensitive to lighting than RGB
4. `inRange` with the profile's lower/upper HSV values (supports hue wrap-around)
5. morphology: `OPEN` removes speckles and breaks thin bridges (e.g. table glare
   touching the ball), `CLOSE` fills small gaps
6. **hole filling** (Object B only): the black pentagons leave holes in the white
   mask; filling the outer contour gives a solid disc
7. `findContours` → candidates, tested on their **convex hull** for:
   area, circularity `4πA/P²`, solidity `A/A_hull` and fill ratio `A/πr²`.
   Using the hull means a black pentagon on the ball's edge does not break the
   circularity test
8. **pattern check** (Object B only): 5–45 % of pixels inside the circle must be
   dark. This rejects plain white objects such as paper or a white wall, which
   would otherwise pass the "white and round" test
9. the centre is taken from image **moments** (area-weighted, more stable than
   the enclosing-circle centre); the best candidate maximises
   `area × circularity / (1 + distance_to_prediction / 100)`

Why colour + shape instead of a learned detector for A and B: both objects
have distinctive colours, are spherical (their outline is a circle from every
viewing angle), and the method runs in a few milliseconds on a laptop CPU,
which leaves the whole frame budget for control. Tuned HSV values were
measured from photos of the actual objects (`samples/`), see section 4.

### 2.4 Detection (Object C — non-spherical)

`ORBDetector`: ORB keypoints of a template image (captured in the app with `t`)
are matched to the frame with a brute-force Hamming matcher, filtered with
Lowe's ratio test, and a homography is fitted with RANSAC. The template's
corners are projected into the frame; their mean is the object's centre.

Why ORB: a non-spherical object's outline changes as it rotates, so the
circularity test used for A/B fails. ORB matches surface texture instead, is
rotation invariant, handles scale through its image pyramid, is free and
built into OpenCV, and runs at roughly 10–20 ms per frame on a CPU — real time
without a GPU (a YOLO model on CPU would typically be several times slower).
Limitations: the object needs printed texture; strong rotation out of the
camera plane (seeing the edge of the box) loses the match — the Kalman filter
then coasts for a few frames.

> **TODO (you):** name your Object C, say why you chose it, and describe how its
> shape and rotation affected detection in your tests.

### 2.5 Filtering — Kalman filter

`KalmanTracker` uses `cv2.KalmanFilter` with a constant-velocity model, state
`[x, y, vx, vy]`, measurement `[x, y]`:

* **Variable time step** — the transition matrix `F` and process noise `Q`
  (discrete white-noise-acceleration model, `accel_std` px/s²) are rebuilt every
  frame from the real `dt`, so a slower frame rate does not break the model.
* **Smoothing** — `meas_std` (px) tells the filter how noisy the detector is.
* **Bridging missed frames** — with no detection the filter only predicts
  (status `COASTING`, yellow) for up to `max_coast_frames`, then reports `LOST`.
* **Latency compensation** — the controller is given
  `x + vx · lead_time` (cyan point on screen): where the object will be when the
  camera finishes moving (exposure + processing + serial + servo delay).
* **Outlier gating** — a measurement more than `gate_px` from the prediction is
  ignored once or twice (false detection); if it persists the filter re-starts
  there (the object really moved).

`EMAFilter` and `RawFilter` are kept for comparison (`k` key or `--filter`).

### 2.6 Control

The servos are position-controlled, so the controller uses the **velocity
form** of PID: each frame the command moves by an amount proportional to the
normalised error `e = (target − centre) / half_frame`:

```
rate = Kp·e + Ki·∫e dt + Kd·de/dt      (command units per second)
cmd  = clamp(cmd + sign · clamp(rate, ±max_rate) · dt, −1, +1)
```

* the command holds its value when the error is zero — the camera stays put;
* step size is independent of the frame rate;
* the **dead-band** (yellow box) removes jitter when the object is centred;
* the derivative is low-pass filtered and damps overshoot;
* the integral (anti-windup clamp) removes the lag when following a moving
  object;
* when the object is **lost**, the command is simply not changed, so the
  camera **holds steady**.

### 2.7 Serial communication

`SerialRig` implements the PanTiltSerial protocol (115200 baud, `"pan tilt\n"`,
reply `OK` with no newline):

* waits 2 s after opening (the Arduino resets) and discards the boot banner;
* all values are **clamped** to −1…+1 before formatting (`0.500 -0.250\n`);
* **no flooding**: a new command is sent only after the previous `OK` (or a
  150 ms timeout), never faster than 40 Hz, and only if it changed by more than
  0.004;
* a **keep-alive** resend every 0.7 s keeps the servos attached, because the
  firmware detaches them after 1 s idle;
* `OK` round-trip latency and timeouts are measured and shown on screen;
* serial errors (cable pulled) are caught, the status shows `DISCONNECTED` and
  it reconnects every 2 s; on exit the camera is parked at the centre.

### 2.8 Development and testing without the rig

| Tool | Use |
|---|---|
| `--rig mock` | runs the full pipeline, acknowledges commands, plots them on screen |
| `--rig sim` | **closed-loop simulator**: a small window cut out of a wide video is the "camera"; commands move the window with 50 ms latency, 80 ms servo lag and a rate limit |
| `tools/record_video.py` | record test clips of each object |
| `tools/make_test_video.py` | synthetic video from the sample photos (slow → normal → fast, with occlusions) |
| `tools/hsv_picker.py` | drag over the object to get HSV ranges |
| `tools/compare_filters.py` | raw vs EMA vs Kalman on the same video, with and without dropped detections |
| `tools/analyse_log.py` | statistics table + plots from any log |
| `tools/replay_commands.py` | play logged commands back to the mock or the real rig |
| `tests/` | `python -m unittest discover tests -v` |

---

## 3. Running the project correctly

1. Install Python 3.10+ and the requirements (section 1).
2. Plug in the camera and find its index (`--source 0`, `1`, …).
3. Find the Arduino port (Device Manager → Ports, or Arduino IDE → Tools → Port).
   **Close the Arduino Serial Monitor** — only one program can use the port.
4. Run with the real rig, motors off first: start, press `p` to turn motors off,
   check detection, press `c` to centre, then `p` to turn motors on.
5. If the camera moves *away* from the object, press `x` (pan) or `y` (tilt),
   then `s` to save.
6. Tune: lower `Kp` if it oscillates, raise it if it is slow; raise `Kd` to
   reduce overshoot. Press `s` to save.

---

## 4. Performance results

### 4.1 Simulation (synthetic video, `--rig sim`, before testing on the rig)

Measured with `tools/compare_filters.py` on `synthetic_A.mp4` (20 s, ball
moving slow → normal → fast, hidden for 0.3 s every 3.7 s).
Error in pixels of the 1280-px-wide displayed frame.

| Filter | Dropped detections | Tracked frames % | Mean error px | 95th % px | Jitter ×1000 |
|---|---|---|---|---|---|
| raw | none | 91.0 | 84.2 | 183.2 | 2.00 |
| EMA | none | 100.0 | 87.5 | 192.0 | 1.52 |
| **Kalman** | none | **100.0** | **75.8** | **160.6** | 1.62 |
| raw | 2 every 6 frames | 60.7 | 122.4 | 254.5 | 9.03 |
| EMA | 2 every 6 frames | 99.8 | 90.6 | 200.5 | 1.66 |
| **Kalman** | 2 every 6 frames | **99.8** | **76.4** | **159.6** | 2.06 |

The Kalman filter keeps tracking through occlusions and missed detections
(raw loses the object), has the lowest error because of its latency
compensation, and its jitter stays low. The raw filter's jitter rises 4–5× when
detections drop out, because the controller stops and starts.
Object B gave almost identical results. Detection + filtering + control took
**2–4 ms per frame** on the development laptop.

### 4.2 Real rig

> **TODO (you):** fill this in from your lab session logs with
> `python tools/analyse_log.py logs/serial_*.csv --out results`

| Test | Object | Speed | Detected % | Mean err px | 95th % px | Mean err % width | FPS | OK latency ms |
|---|---|---|---|---|---|---|---|---|
| 1 | A | slow | | | | | | |
| 2 | A | normal | | | | | | |
| 3 | B | slow | | | | | | |
| 4 | B | normal | | | | | | |
| 5 | C | normal | | | | | | |

**How the measurements were obtained:** every frame the app logs the pixel
distance between the *raw detection* (where the object really is) and the frame
centre, the loop FPS (exponential average of 1/frame time), processing time,
pan/tilt commands and `OK` latency. `tools/analyse_log.py` computes the
statistics over frames where the object was detected. Jitter is the mean
absolute second difference of the commands (how "shaky" the command signal is).

---

## 5. Libraries used

| Library | Why |
|---|---|
| OpenCV | colour conversion, thresholding, morphology, contours, ORB, homography, `KalmanFilter`, windows and trackbars — one well-optimised library for the whole vision pipeline |
| NumPy | array maths for masks and the filter matrices |
| pyserial | cross-platform serial port access for the Arduino |
| Matplotlib | offline plots of logs (not used in the real-time loop) |

No pre-trained models are used.

---

## 6. Git workflow

Branches used: `main` (working versions), `feature/detection`,
`feature/kalman`, `feature/serial`, `feature/sim-tools`, `feature/object-c`,
each merged into `main` with a pull request / merge commit.
#   s e n s i n g _ c o u r s e w o r k 
 
 
