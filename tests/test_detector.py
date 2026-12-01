"""Automated tests: synthetic hand images + gesture logic. Plain unittest.

Run:  venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import math
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import gestures  # noqa: E402
from hand_detector import HandDetector, valley_angle  # noqa: E402

SKIN_BGR = (120, 160, 220)  # a typical skin colour (HSV ~ (12, 116, 220))


def draw_hand(fingers, spread_deg=30, palm_radius=50, finger_len=85,
              finger_width=20):
    """Draw a synthetic hand on a black ROI-sized image: a palm circle, a
    wrist going down out of the image and `fingers` rotated rectangles
    fanned out above the palm."""
    img = np.zeros((config.ROI_H, config.ROI_W, 3), np.uint8)
    cx, cy = config.ROI_W // 2, 190
    cv2.circle(img, (cx, cy), palm_radius, SKIN_BGR, -1)
    cv2.rectangle(img, (cx - 35, cy), (cx + 35, config.ROI_H), SKIN_BGR, -1)

    first = -spread_deg * (fingers - 1) / 2  # angles centred on vertical
    for i in range(fingers):
        angle = math.radians(first + i * spread_deg)
        # Finger centre: palm edge + half the finger length, along `angle`
        dist = palm_radius + finger_len / 2 - 10
        fx = cx + dist * math.sin(angle)
        fy = cy - dist * math.cos(angle)
        box = ((fx, fy), (finger_width, finger_len), math.degrees(angle))
        pts = cv2.boxPoints(box).astype(np.int32)
        cv2.fillPoly(img, [pts], SKIN_BGR)
    return img


class TestFingerCounting(unittest.TestCase):
    def setUp(self):
        self.detector = HandDetector()

    def test_counts_0_to_5_fingers(self):
        for n in range(6):
            with self.subTest(fingers=n):
                result = self.detector.detect(draw_hand(n))
                self.assertTrue(result.found)
                self.assertEqual(result.finger_count, n,
                                 f"solidity={result.solidity:.3f}, "
                                 f"valleys={len(result.defects)}")

    def test_counts_with_wider_spread(self):
        for n in range(2, 5):
            with self.subTest(fingers=n):
                result = self.detector.detect(draw_hand(n, spread_deg=40))
                self.assertEqual(result.finger_count, n)

    def test_empty_image_finds_nothing(self):
        empty = np.zeros((config.ROI_H, config.ROI_W, 3), np.uint8)
        result = self.detector.detect(empty)
        self.assertFalse(result.found)
        self.assertEqual(result.finger_count, 0)

    def test_tiny_blob_is_ignored(self):
        img = np.zeros((config.ROI_H, config.ROI_W, 3), np.uint8)
        cv2.circle(img, (100, 100), 10, SKIN_BGR, -1)
        self.assertFalse(self.detector.detect(img).found)

    def test_fingertip_is_topmost_point(self):
        result = self.detector.detect(draw_hand(1))
        x, y = result.fingertip
        self.assertEqual(y, result.contour[:, :, 1].min())
        self.assertLess(abs(x - config.ROI_W // 2), 15)  # finger is centred

    def test_non_skin_colour_is_not_a_hand(self):
        img = np.zeros((config.ROI_H, config.ROI_W, 3), np.uint8)
        cv2.circle(img, (140, 150), 70, (255, 0, 0), -1)  # pure blue
        self.assertFalse(self.detector.detect(img).found)

    def test_cosine_rule(self):
        self.assertAlmostEqual(valley_angle((0, 10), (10, 0), (0, 0)), 90.0)
        self.assertAlmostEqual(valley_angle((-10, 0), (10, 0), (0, 0)), 180.0)
        self.assertLess(valley_angle((-1, -10), (1, -10), (0, 0)), 20)


class TestGestures(unittest.TestCase):
    def feed(self, rec, count, frames, start=0.0, dt=1 / 30):
        """Feed `count` for `frames` frames; return the list of actions."""
        actions = []
        for i in range(frames):
            a = rec.update(count, (100, 100), (100, 150), now=start + i * dt)
            actions.append(a.kind)
        return actions

    def test_needs_five_stable_frames(self):
        rec = gestures.GestureRecognizer()
        self.feed(rec, 1, config.STABLE_FRAMES - 1)
        self.assertEqual(rec.gesture, gestures.NONE)
        self.feed(rec, 1, 1)
        self.assertEqual(rec.gesture, gestures.MOVE)

    def test_flicker_does_not_change_gesture(self):
        rec = gestures.GestureRecognizer()
        for _ in range(10):  # alternating counts never become stable
            self.feed(rec, 2, 2)
            self.feed(rec, 3, 2)
        self.assertEqual(rec.gesture, gestures.NONE)

    def test_left_click_fires_once_while_held(self):
        rec = gestures.GestureRecognizer()
        actions = self.feed(rec, 2, 90)  # hold two fingers for 3 seconds
        self.assertEqual(actions.count("left_click"), 1)

    def test_right_click_fires_once_while_held(self):
        rec = gestures.GestureRecognizer()
        actions = self.feed(rec, 3, 90)
        self.assertEqual(actions.count("right_click"), 1)

    def test_click_cooldown(self):
        rec = gestures.GestureRecognizer()
        a1 = self.feed(rec, 2, 6, start=0.0)
        self.feed(rec, 0, 6, start=0.2)
        a2 = self.feed(rec, 2, 6, start=0.4)   # within 0.6 s: blocked
        self.feed(rec, 0, 6, start=0.6)
        a3 = self.feed(rec, 2, 6, start=2.0)   # after cooldown: fires
        self.assertEqual(a1.count("left_click"), 1)
        self.assertEqual(a2.count("left_click"), 0)
        self.assertEqual(a3.count("left_click"), 1)

    def test_move_emits_move_every_frame(self):
        rec = gestures.GestureRecognizer()
        actions = self.feed(rec, 1, 10)
        self.assertEqual(actions.count("move"), 10 - config.STABLE_FRAMES + 1)

    def test_fist_is_idle(self):
        rec = gestures.GestureRecognizer()
        actions = self.feed(rec, 0, 20)
        self.assertEqual(rec.gesture, gestures.IDLE)
        self.assertTrue(all(a is None for a in actions))

    def test_screenshot_after_hold_once(self):
        rec = gestures.GestureRecognizer()
        early = self.feed(rec, 5, 20)  # ~0.66 s: not yet
        self.assertNotIn("screenshot", early)
        rest = self.feed(rec, 5, 120, start=20 / 30)  # hold 4 more seconds
        self.assertEqual(rest.count("screenshot"), 1)

    def test_scroll_direction(self):
        rec = gestures.GestureRecognizer()
        for i in range(config.STABLE_FRAMES):
            rec.update(4, (0, 0), (100, 150), now=i * 0.03)  # anchor at y=150
        up = rec.update(4, (0, 0), (100, 150 - 2 * config.SCROLL_STEP_PX), 1)
        down = rec.update(4, (0, 0), (100, 150 + 2 * config.SCROLL_STEP_PX), 2)
        self.assertEqual(up.kind, "scroll")
        self.assertGreater(up.amount, 0)
        self.assertEqual(down.kind, "scroll")
        self.assertLess(down.amount, 0)

    def test_no_hand_returns_to_none(self):
        rec = gestures.GestureRecognizer()
        self.feed(rec, 1, 10)
        for i in range(config.STABLE_FRAMES):
            rec.update(None, None, None, now=1 + i * 0.03)
        self.assertEqual(rec.gesture, gestures.NONE)


class TestCursorMapping(unittest.TestCase):
    def test_margin_reaches_corners(self):
        roi, screen, m = (280, 300), (1920, 1080), config.ROI_MARGIN
        self.assertEqual(gestures.map_to_screen((m, m), roi, screen), (0, 0))
        self.assertEqual(gestures.map_to_screen((280 - m, 300 - m), roi, screen),
                         (1919, 1079))
        self.assertEqual(gestures.map_to_screen((0, 0), roi, screen), (0, 0))

    def test_smoother(self):
        s = gestures.Smoother(alpha=0.5)
        self.assertEqual(s.update(0, 0), (0, 0))
        self.assertEqual(s.update(10, 10), (5, 5))


if __name__ == "__main__":
    unittest.main()
