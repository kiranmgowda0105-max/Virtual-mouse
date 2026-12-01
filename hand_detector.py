"""Hand detection and finger counting using classic OpenCV image processing.

Pipeline (see detect()):
    ROI -> Gaussian blur -> HSV -> skin mask (inRange) -> erode/dilate
        -> largest contour -> convex hull -> convexity defects
        -> count valleys with the cosine rule -> finger count + fingertip

No machine learning is used, and this module never moves the mouse.
"""

import json
import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

import config


@dataclass
class HandResult:
    """Everything the detector found in one ROI image."""
    found: bool = False
    finger_count: int = 0
    fingertip: tuple = None          # (x, y) in ROI coordinates
    centroid: tuple = None           # (x, y) centre of the hand blob
    mask: np.ndarray = None          # binary skin mask of the ROI
    contour: np.ndarray = None       # hand outline
    hull: np.ndarray = None          # convex hull points
    defects: list = field(default_factory=list)  # [(start, end, far), ...]
    solidity: float = 0.0            # contour area / hull area


class HandDetector:
    def __init__(self, lower=config.HSV_LOWER, upper=config.HSV_UPPER):
        self.lower = np.array(lower, dtype=np.uint8)
        self.upper = np.array(upper, dtype=np.uint8)
        # Elliptical kernel = round "brush" for morphology, suits hand shapes.
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.MORPH_KERNEL, config.MORPH_KERNEL))

    def set_hsv_range(self, lower, upper):
        self.lower = np.array(lower, dtype=np.uint8)
        self.upper = np.array(upper, dtype=np.uint8)

    # ------------------------------------------------------------ full frame
    @staticmethod
    def prepare_frame(frame):
        """Mirror the camera image so moving your hand right moves it right
        on screen (like a mirror), and return (frame, roi view)."""
        frame = cv2.flip(frame, 1)  # 1 = flip around the vertical axis
        roi = frame[config.ROI_Y:config.ROI_Y + config.ROI_H,
                    config.ROI_X:config.ROI_X + config.ROI_W]
        return frame, roi  # roi is a numpy *view*: drawing on it draws on frame

    # ----------------------------------------------------------- the pipeline
    def detect(self, roi):
        """Run the whole pipeline on a BGR ROI image and return a HandResult."""
        mask = self.skin_mask(roi)
        result = HandResult(mask=mask)

        contour = self.largest_contour(mask)
        if contour is None:
            return result  # no hand in the box

        result.found = True
        result.contour = contour
        result.hull = cv2.convexHull(contour)
        result.fingertip = self.topmost_point(contour)
        result.centroid = self.centroid(contour)
        result.solidity = self.solidity(contour, result.hull)
        result.defects = self.finger_valleys(contour)
        result.finger_count = self.count_fingers(len(result.defects),
                                                 result.solidity)
        return result

    def skin_mask(self, roi):
        """Steps 1-4: blur, HSV, threshold, morphology -> clean binary mask."""
        # 1. Gaussian blur: averages each pixel with its neighbours (weighted
        #    by a bell curve) to remove camera noise before thresholding.
        blurred = cv2.GaussianBlur(roi, config.BLUR_KERNEL, 0)
        # 2. BGR -> HSV: Hue holds the colour itself, separate from brightness
        #    (Value), so skin is easier to isolate under changing light.
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        # 3. Thresholding: pixels inside [lower, upper] become 255 (white),
        #    everything else 0 (black).
        mask = cv2.inRange(hsv, self.lower, self.upper)
        # 4. Morphology: erosion shrinks white areas -> removes small specks;
        #    dilation grows them back -> restores the hand size. Closing then
        #    fills small black holes inside the hand.
        mask = cv2.erode(mask, self.kernel, iterations=config.ERODE_ITERATIONS)
        mask = cv2.dilate(mask, self.kernel, iterations=config.DILATE_ITERATIONS)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        return mask

    @staticmethod
    def largest_contour(mask):
        """Step 5: contours = outlines of white blobs. The hand is assumed to
        be the biggest one; too small means there is no hand."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < config.MIN_HAND_AREA:
            return None
        return contour

    @staticmethod
    def topmost_point(contour):
        """Fingertip = point of the contour with the smallest y (highest)."""
        x, y = contour[contour[:, :, 1].argmin()][0]
        return int(x), int(y)

    @staticmethod
    def centroid(contour):
        """Centre of mass from image moments: (m10/m00, m01/m00)."""
        m = cv2.moments(contour)
        if m["m00"] == 0:
            return None
        return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])

    @staticmethod
    def solidity(contour, hull):
        """Solidity = contour area / convex hull area. A fist is almost convex
        (close to 1); spread fingers leave gaps in the hull (lower value)."""
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            return 0.0
        return cv2.contourArea(contour) / hull_area

    @staticmethod
    def finger_valleys(contour):
        """Steps 6-7: convex hull + convexity defects + cosine rule.

        The convex hull is the tightest convex polygon around the hand (like a
        rubber band). A convexity defect is a region where the contour dips
        inside the hull; each gives a start point, end point (both on the
        hull, e.g. two fingertips) and the farthest point (the valley).
        A gap between two fingers is narrow and deep, so we keep a defect
        only if its angle at the valley is < 90 degrees and it is deep enough.
        """
        hull_idx = cv2.convexHull(contour, returnPoints=False)
        if hull_idx is None or len(hull_idx) < 3:
            return []
        try:
            defects = cv2.convexityDefects(contour, hull_idx)
        except cv2.error:
            return []  # rare: self-intersecting contour from a noisy mask
        if defects is None:
            return []

        valleys = []
        # Each row = (start index, end index, farthest index, depth*256).
        # reshape works for both the (N,1,4) and (N,4) layouts of OpenCV 4/5.
        for s, e, f, depth in defects.reshape(-1, 4):
            start, end, far = (tuple(int(v) for v in contour[i][0])
                               for i in (s, e, f))
            depth_px = depth / 256.0  # OpenCV stores depth as fixed-point * 256
            if depth_px < config.DEFECT_MIN_DEPTH:
                continue
            if valley_angle(start, end, far) < config.DEFECT_MAX_ANGLE:
                valleys.append((start, end, far))
        return valleys

    @staticmethod
    def count_fingers(valley_count, solidity):
        """n valleys between fingers -> n + 1 fingers. With no valleys it is
        either a fist (0) or one raised finger (1): decided by solidity."""
        if valley_count == 0:
            return 0 if solidity >= config.FIST_SOLIDITY else 1
        return max(0, min(5, valley_count + 1))


def valley_angle(start, end, far):
    """Angle (degrees) at `far` of the triangle start-far-end, using the law
    of cosines:  a^2 = b^2 + c^2 - 2bc*cos(A)  ->  A = acos((b^2+c^2-a^2)/2bc)
    where a = |start-end| (opposite side), b = |far-start|, c = |far-end|."""
    a = math.dist(start, end)
    b = math.dist(far, start)
    c = math.dist(far, end)
    if b == 0 or c == 0:
        return 180.0
    cos_a = (b * b + c * c - a * a) / (2 * b * c)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))


# ------------------------------------------------------------------ drawing --
def draw_result(frame, result):
    """Draw the ROI box and the detection on the (mirrored) frame."""
    x, y = config.ROI_X, config.ROI_Y
    cv2.rectangle(frame, (x, y), (x + config.ROI_W, y + config.ROI_H),
                  (255, 255, 255), 2)
    if not result.found:
        return
    roi = frame[y:y + config.ROI_H, x:x + config.ROI_W]
    cv2.drawContours(roi, [result.contour], -1, (0, 255, 0), 2)   # green
    cv2.drawContours(roi, [result.hull], -1, (255, 0, 0), 2)      # blue
    for _, _, far in result.defects:
        cv2.circle(roi, far, 6, (0, 0, 255), -1)                  # red
    cv2.circle(roi, result.fingertip, 9, (0, 255, 255), -1)       # yellow


# ---------------------------------------------------- live HSV trackbars ---
class HSVTrackbars:
    """A "Settings" window with six sliders for the skin colour range."""
    WINDOW = "Settings"
    NAMES = [("H min", 179), ("S min", 255), ("V min", 255),
             ("H max", 179), ("S max", 255), ("V max", 255)]

    def __init__(self, lower, upper):
        cv2.namedWindow(self.WINDOW)
        cv2.resizeWindow(self.WINDOW, 400, 300)
        for (name, maximum), value in zip(self.NAMES, list(lower) + list(upper)):
            cv2.createTrackbar(name, self.WINDOW, int(value), maximum,
                               lambda _v: None)

    def read(self):
        """Return (lower, upper) tuples from the current slider positions."""
        values = [cv2.getTrackbarPos(name, self.WINDOW) for name, _ in self.NAMES]
        return tuple(values[:3]), tuple(values[3:])


def load_hsv_settings(path=config.SETTINGS_FILE):
    """Load the saved HSV range, or the config defaults if none/invalid."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return tuple(data["lower"]), tuple(data["upper"])
    except (OSError, ValueError, KeyError, TypeError):
        return config.HSV_LOWER, config.HSV_UPPER


def save_hsv_settings(lower, upper, path=config.SETTINGS_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"lower": list(lower), "upper": list(upper)}, f, indent=2)
    return os.path.abspath(path)
