"""Pan-tilt object tracker for PDE4446 Sensing and Control coursework.

Package layout (information flows top to bottom):
    camera.py      - frame sources (live webcam, recorded video, still image)
    detectors.py   - OpenCV object detectors (HSV colour blobs, ORB features)
    filters.py     - position estimators (raw, EMA, Kalman) that smooth and predict
    controller.py  - PID controller that turns pixel error into pan/tilt commands
    rig.py         - serial link to the PanTiltSerial Arduino + mock rig for testing
    sim.py         - simulated pan-tilt camera for closed-loop testing without the rig
    logger.py      - CSV logging of centring error, FPS and commands
    ui.py          - on-screen overlay and tuning trackbars
    config.py      - loads/saves JSON settings and object profiles
"""
