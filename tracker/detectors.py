"""detectors.py - OpenCV object detectors.

Every detector has the same interface:
    detect(frame_bgr, hint=None) -> Detection or None
    debug_mask                    -> last binary mask (for the mask inset on screen)

`hint` is the position the Kalman filter predicts for this frame. When several
candidate blobs pass the tests, the one closest to the hint wins, so the tracker
does not jump to a similar-coloured distraction elsewhere in the frame.

Detectors:
    HSVBlobDetector  - colour threshold + morphology + contour shape tests.
                       Used for Object A (orange ball) and Object B (white/black
                       football). Fast (~2-4 ms at 640x480) and rotation
                       invariant, which suits spherical objects.
    ORBDetector      - ORB keypoints matched to a template image + RANSAC
                       homography. Used for Object C (a textured, non-spherical
                       object). Handles rotation and outline changes because it
                       matches surface texture instead of outline shape.
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np


@dataclass
class Detection:
    """Result of one detection, in full-frame pixel coordinates."""
    x: float                 # centre x (px)
    y: float                 # centre y (px)
    size: float              # radius or half-diagonal (px)
    score: float = 1.0       # detector confidence / quality
    contour: np.ndarray = field(default=None, repr=False)  # outline to draw


def _scale_for(frame, proc_width):
    """Return the factor used to shrink the frame to `proc_width` pixels wide."""
    h, w = frame.shape[:2]
    return 1.0 if w <= proc_width else proc_width / float(w)


class HSVBlobDetector:
    """Find a coloured, roughly round blob.

    Pipeline (each step is one OpenCV call):
        1. resize       - process at <=640 px wide to keep it real-time
        2. GaussianBlur - remove sensor noise before thresholding
        3. cvtColor HSV - hue separates colour from brightness, so the threshold
                          survives changes in lighting much better than RGB
        4. inRange      - binary mask of pixels inside the HSV box
                          + (Object A) YCrCb test Cb <= cb_max to reject skin
        5. morphology   - OPEN removes speckles, CLOSE joins broken regions
        6. fill holes   - (football) the black pentagons leave holes in the white
                          mask; drawing the outer contour filled removes them
        7. contours     - each white region becomes a candidate
        8. shape tests  - area, circularity 4*pi*A/P^2 (on the convex hull),
                          solidity A/hull_area and fill ratio A/(pi r^2)
                          reject glare streaks, edges and odd shapes
        9. pattern test - (football) a real football has 5-45 % dark pixels
                          inside its circle, in 2+ separate pentagon-sized
                          patches; plain white paper/walls do not
       10. scoring      - prefer big, round blobs close to the predicted position
    """

    def __init__(self, profile, proc_width=640):
        self.proc_width = proc_width
        self.debug_mask = None
        self.update_profile(profile)

    def update_profile(self, profile):
        self.profile = profile
        self.lower = np.array(profile["hsv_lower"], dtype=np.uint8)
        self.upper = np.array(profile["hsv_upper"], dtype=np.uint8)
        self.min_area = profile.get("min_area", 150)
        self.min_circ = profile.get("min_circularity", 0.55)
        self.fill_holes = profile.get("fill_holes", False)
        self.dark_pattern = profile.get("dark_pattern", False)
        self.min_solidity = profile.get("min_solidity", 0.8)
        self.open_k = int(profile.get("open_kernel", 5)) | 1  # odd kernel size
        # blobs bigger than this fraction of the frame are background (walls, ceiling)
        self.max_area_frac = profile.get("max_area_frac", 0.25)
        # second colour test in YCrCb (skin rejection), see _threshold()
        self.cr_min = int(profile.get("cr_min", 0))
        self.cb_max = int(profile.get("cb_max", 255))

    def _threshold(self, hsv, bgr):
        lo, hi = self.lower, self.upper
        if lo[0] <= hi[0]:
            mask = cv2.inRange(hsv, lo, hi)
        else:
            # Hue wraps around (e.g. red: 170..10) -> combine two ranges
            m1 = cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]], np.uint8))
            m2 = cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi)
            mask = cv2.bitwise_or(m1, m2)
        if self.cr_min > 0 or self.cb_max < 255:
            # Skin rejection. In YCrCb, Cr = "how red", Cb = "how blue".
            # Skin has Cb ~ 85-115 under most lighting; the orange ball has
            # Cb ~ 30-60 (almost no blue). So "Cb <= cb_max" keeps the ball
            # and removes fingers/hands, even when HSV cannot tell them apart.
            ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            m_ycc = cv2.inRange(ycc, np.array([0, self.cr_min, 0], np.uint8),
                                np.array([255, 255, self.cb_max], np.uint8))
            mask = cv2.bitwise_and(mask, m_ycc)
        return mask

    def detect(self, frame, hint=None):
        s = _scale_for(frame, self.proc_width)
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        blur = cv2.GaussianBlur(small, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        mask = self._threshold(hsv, blur)

        # OPEN with a bigger kernel breaks thin bridges (e.g. table glare touching
        # the ball); CLOSE with a small kernel fills small gaps in the object.
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.open_k, self.open_k))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if self.fill_holes and contours:
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)
        self.debug_mask = mask

        min_area = self.min_area  # measured in processed (<=640 px wide) pixels
        max_area = self.max_area_frac * mask.shape[0] * mask.shape[1]
        best, best_score = None, -1.0
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            # Shape is measured on the convex hull: dents in the outline (e.g. a
            # black pentagon on the football's edge) do not spoil circularity.
            # Solidity = area / hull area then tells us how big the dents are.
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            perim = cv2.arcLength(hull, True)
            if perim <= 0 or hull_area <= 0:
                continue
            circularity = 4.0 * math.pi * hull_area / (perim * perim)
            solidity = area / hull_area
            (cx, cy), r = cv2.minEnclosingCircle(hull)
            fill = hull_area / (math.pi * r * r + 1e-6)
            if circularity < self.min_circ or fill < 0.6 or solidity < self.min_solidity:
                continue
            if self.dark_pattern and not self._has_dark_pattern(hsv, cx, cy, r):
                continue
            # moments give the area-weighted centre, more stable than the circle centre
            m = cv2.moments(c)
            if m["m00"] > 0:
                cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            score = area * circularity
            if hint is not None:
                d = math.hypot(cx / s - hint[0], cy / s - hint[1])
                score /= (1.0 + d / 100.0)  # closer to prediction -> higher score
            if score > best_score:
                best_score = score
                best = Detection(cx / s, cy / s, r / s, score, (c / s).astype(np.int32))
        return best

    @staticmethod
    def _has_dark_pattern(hsv, cx, cy, r):
        """True if the inside of the circle looks like a football.

        A football shows several separate, small dark patches (pentagons). A
        white wall, shirt or paper either has no dark patches or one big dark
        region (a door, hair, a shadow). So we require:
          * 5-45 % of the pixels inside the circle to be dark, and
          * at least 2 separate dark blobs, each 0.5-15 % of the circle's area.
        """
        circle = np.zeros(hsv.shape[:2], np.uint8)
        cv2.circle(circle, (int(cx), int(cy)), max(int(r * 0.9), 1), 255, -1)
        n = int(np.count_nonzero(circle))
        if n == 0:
            return False
        dark = ((hsv[..., 2] < 90) & (circle > 0)).astype(np.uint8)
        frac = np.count_nonzero(dark) / n
        if not 0.05 <= frac <= 0.45:
            return False
        count, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] / n          # skip label 0 (background)
        patches = int(np.sum((areas >= 0.005) & (areas <= 0.15)))
        return patches >= 2


class ORBDetector:
    """Find a textured object by matching ORB features to a template image.

    Why ORB for Object C:
      * the object is not spherical, so its outline changes as it rotates;
        colour + circularity tests would fail, but surface texture stays
        recognisable
      * ORB is rotation invariant and works across scale via an image pyramid
      * it is free (no patent), built into OpenCV and runs at ~10-20 ms per
        640x480 frame on a laptop CPU - fast enough for real time, unlike a
        YOLO model on CPU without a GPU
    Pipeline: ORB keypoints -> BFMatcher (Hamming) knn -> Lowe ratio test ->
    findHomography with RANSAC -> project the template corners -> centre.
    """

    def __init__(self, profile, proc_width=640, template=None):
        self.proc_width = proc_width
        self.debug_mask = None
        self.profile = profile
        self.orb = cv2.ORB_create(nfeatures=profile.get("n_features", 800))
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ratio = profile.get("ratio", 0.75)
        self.min_inliers = profile.get("min_inliers", 12)
        self.tmpl_kp, self.tmpl_des, self.tmpl_shape = None, None, None
        if template is not None:
            self.set_template(template)

    def update_profile(self, profile):
        self.profile = profile

    @property
    def ready(self):
        return self.tmpl_des is not None and len(self.tmpl_kp) >= self.min_inliers

    def set_template(self, image_bgr):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        self.tmpl_kp, self.tmpl_des = self.orb.detectAndCompute(gray, None)
        self.tmpl_shape = gray.shape[:2]
        return 0 if self.tmpl_kp is None else len(self.tmpl_kp)

    def detect(self, frame, hint=None):
        if not self.ready:
            return None
        s = _scale_for(frame, self.proc_width)
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        self.debug_mask = cv2.drawKeypoints(gray, kp or [], None, color=(0, 255, 0))
        if des is None or len(kp) < self.min_inliers:
            return None
        pairs = self.matcher.knnMatch(self.tmpl_des, des, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
        if len(good) < self.min_inliers:
            return None
        src = np.float32([self.tmpl_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None or inl is None or int(inl.sum()) < self.min_inliers:
            return None
        h, w = self.tmpl_shape
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        quad = cv2.perspectiveTransform(corners, H)
        # reject degenerate homographies (twisted or tiny quadrilaterals)
        if not cv2.isContourConvex(quad.astype(np.int32)) or cv2.contourArea(quad) < 200:
            return None
        cx, cy = quad[:, 0, 0].mean(), quad[:, 0, 1].mean()
        size = 0.5 * math.sqrt(cv2.contourArea(quad))
        return Detection(cx / s, cy / s, size / s, float(inl.sum()), (quad / s).astype(np.int32))


def make_detector(profile, proc_width=640, template_loader=None):
    """Factory: build the right detector for a profile from objects.json."""
    if profile["type"] == "hsv":
        return HSVBlobDetector(profile, proc_width)
    if profile["type"] == "orb":
        tmpl = template_loader(profile) if template_loader else None
        return ORBDetector(profile, proc_width, tmpl)
    raise ValueError(f"Unknown detector type {profile['type']}")
