"""Unit tests with fake MediaPipe landmark lists (plain unittest).

Run:  venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import virtual_mouse as vm  # noqa: E402

FPS = 30
DT = 1 / FPS


def make_hand(index=False, middle=False, ring=False, pinky=False,
              thumb_tip=None, shift_y=0.0):
    """Return 21 fake (x, y) landmarks (normalised, y grows downwards).

    Wrist at the bottom, knuckles above it. An "up" finger continues upward
    (tip far from the wrist); a "down" finger curls back toward the wrist."""
    wrist = (0.50, 0.90)
    lm = [wrist]
    lm += [(0.42, 0.85), (0.37, 0.80), (0.33, 0.75), (0.30, 0.70)]  # thumb
    for x, up in zip((0.40, 0.47, 0.54, 0.61), (index, middle, ring, pinky)):
        mcp, pip = (x, 0.70), (x, 0.60)
        if up:
            lm += [mcp, pip, (x, 0.55), (x, 0.50)]
        else:
            lm += [mcp, pip, (x, 0.66), (x, 0.74)]  # folded back down
    if thumb_tip is not None:
        lm[vm.THUMB_TIP] = thumb_tip
    return [(x, y + shift_y) for x, y in lm]


def pinch_index(**kw):
    """Thumb tip touching the (raised) index tip."""
    hand = make_hand(index=True, **kw)
    ix, iy = hand[vm.INDEX_TIP]
    hand[vm.THUMB_TIP] = (ix + 0.01, iy)
    return hand


def pinch_middle():
    hand = make_hand(index=True, middle=True)
    mx, my = hand[vm.MIDDLE_TIP]
    hand[vm.THUMB_TIP] = (mx + 0.01, my)
    return hand


def rotate(lm, degrees, centre=(0.5, 0.5)):
    """Rotate all landmarks (simulates a tilted hand)."""
    a = math.radians(degrees)
    cx, cy = centre
    return [(cx + (x - cx) * math.cos(a) - (y - cy) * math.sin(a),
             cy + (x - cx) * math.sin(a) + (y - cy) * math.cos(a))
            for x, y in lm]


class Runner:
    """Feeds frames into a GestureEngine with a fake clock."""

    def __init__(self):
        self.engine = vm.GestureEngine()
        self.t = 0.0

    def feed(self, lm, frames=1):
        kinds = []
        for _ in range(frames):
            kinds += [a.kind for a in self.engine.update(lm, self.t)]
            self.t += DT
        return kinds

    def wait(self, seconds, lm=None):
        return self.feed(lm, int(seconds * FPS))


class TestHandGeometry(unittest.TestCase):
    def test_fingers_up(self):
        self.assertEqual(vm.fingers_up(make_hand(index=True)),
                         (True, False, False, False))
        self.assertEqual(vm.fingers_up(make_hand(True, True, True, True)),
                         (True, True, True, True))
        self.assertEqual(vm.fingers_up(make_hand()),
                         (False, False, False, False))

    def test_fingers_up_when_hand_is_tilted(self):
        for angle in (-90, -45, 30, 90):
            with self.subTest(angle=angle):
                self.assertEqual(
                    vm.fingers_up(rotate(make_hand(index=True, middle=True), angle)),
                    (True, True, False, False))

    def test_pinch_is_relative_to_hand_size(self):
        small = [(0.5 + (x - 0.5) * 0.5, 0.5 + (y - 0.5) * 0.5)
                 for x, y in pinch_index()]  # same hand, half the size
        self.assertAlmostEqual(vm.pinch_ratios(pinch_index())[0],
                               vm.pinch_ratios(small)[0])


class TestGestures(unittest.TestCase):
    def test_move_follows_index_tip(self):
        r = Runner()
        hand = make_hand(index=True)
        actions = r.engine.update(hand, 0)
        self.assertEqual(actions, [])  # not stable yet
        r.feed(hand, vm.STABLE_FRAMES)
        actions = r.engine.update(hand, 1.0)
        self.assertEqual(r.engine.gesture, vm.MOVE)
        self.assertEqual(actions[0].kind, "move")
        self.assertEqual(actions[0].point, hand[vm.INDEX_TIP])

    def test_tilted_move(self):
        r = Runner()
        self.assertIn("move", r.feed(rotate(make_hand(index=True), 60), 10))

    def test_left_click_fires_once_while_held(self):
        r = Runner()
        r.feed(make_hand(index=True), 10)
        kinds = r.feed(pinch_index(), 90)   # pinch held for 3 seconds
        self.assertEqual(kinds.count("left_click"), 1)
        self.assertNotIn("move", kinds)      # cursor frozen during pinch

    def test_double_click(self):
        r = Runner()
        r.feed(make_hand(index=True), 10)
        kinds = r.feed(pinch_index(), 5)
        kinds += r.feed(make_hand(index=True), 4)
        kinds += r.feed(pinch_index(), 5)
        self.assertEqual([k for k in kinds if "click" in k],
                         ["left_click", "double_click"])

    def test_two_slow_pinches_are_two_single_clicks(self):
        r = Runner()
        kinds = r.feed(pinch_index(), 5)
        kinds += r.feed(make_hand(index=True), 45)  # 1.5 s pause
        kinds += r.feed(pinch_index(), 5)
        self.assertEqual([k for k in kinds if "click" in k],
                         ["left_click", "left_click"])

    def test_right_click_fires_once_while_held(self):
        r = Runner()
        r.feed(make_hand(index=True, middle=True), 10)
        kinds = r.feed(pinch_middle(), 90)
        self.assertEqual(kinds.count("right_click"), 1)
        self.assertNotIn("left_click", kinds)  # no clash with left pinch

    def test_pinch_hysteresis(self):
        r = Runner()
        size = vm.hand_size(make_hand(index=True))
        ix, iy = make_hand(index=True)[vm.INDEX_TIP]
        between = make_hand(index=True, thumb_tip=(ix + 0.30 * size, iy))
        # 0.30 from open: not a pinch
        self.assertNotIn("left_click", r.feed(between, 10))
        # pinch, then relax to 0.30: still pinched -> no second click
        kinds = r.feed(pinch_index(), 5) + r.feed(between, 30)
        self.assertEqual(kinds.count("left_click"), 1)
        self.assertEqual(r.engine.gesture, vm.LEFT_CLICK)

    def test_scroll_up_and_down(self):
        r = Runner()
        r.feed(make_hand(index=True, middle=True), 5)  # anchor set
        up = r.feed(make_hand(index=True, middle=True, shift_y=-0.05))
        down = r.feed(make_hand(index=True, middle=True, shift_y=0.05))
        self.assertEqual(r.engine.gesture, vm.SCROLL)
        self.assertEqual(up, ["scroll"])
        self.assertEqual(down, ["scroll"])
        engine = vm.GestureEngine()
        for i in range(5):
            engine.update(make_hand(index=True, middle=True), i * DT)
        a = engine.update(make_hand(index=True, middle=True, shift_y=-0.05), 1)
        self.assertGreater(a[0].amount, 0)  # hand up = scroll up
        a = engine.update(make_hand(index=True, middle=True, shift_y=0.05), 2)
        self.assertLess(a[0].amount, 0)     # hand down = scroll down

    def test_scroll_ignores_small_jitter(self):
        r = Runner()
        r.feed(make_hand(index=True, middle=True), 5)
        self.assertEqual(r.feed(make_hand(index=True, middle=True,
                                          shift_y=-0.01), 10), [])

    def test_screenshot_fist_held_one_second(self):
        r = Runner()
        fist = make_hand()
        self.assertNotIn("screenshot", r.feed(fist, 20))   # < 1 s
        self.assertEqual(r.feed(fist, 120).count("screenshot"), 1)  # held 4 s

    def test_screenshot_cooldown(self):
        r = Runner()
        fist, palm = make_hand(), make_hand(True, True, True, True)
        first = r.feed(fist, 40)                # 1.33 s -> screenshot
        r.feed(palm, 5)
        second = r.feed(fist, 35)               # within 2 s cooldown
        r.feed(palm, 5)
        r.wait(2.0, palm)
        third = r.feed(fist, 40)                # after cooldown
        self.assertEqual(first.count("screenshot"), 1)
        self.assertEqual(second.count("screenshot"), 0)
        self.assertEqual(third.count("screenshot"), 1)

    def test_no_hand_does_nothing(self):
        r = Runner()
        self.assertEqual(r.feed(None, 60), [])
        self.assertEqual(r.engine.gesture, vm.NO_HAND)

    def test_hand_lost_mid_gesture(self):
        r = Runner()
        r.feed(make_hand(index=True), 10)
        self.assertEqual(r.feed(None, 10), [])
        self.assertEqual(r.engine.gesture, vm.NO_HAND)

    def test_open_palm_is_idle(self):
        r = Runner()
        self.assertEqual(r.feed(make_hand(True, True, True, True), 30), [])
        self.assertEqual(r.engine.gesture, vm.IDLE)

    def test_single_noisy_frame_does_not_click(self):
        r = Runner()
        kinds = r.feed(make_hand(index=True), 10)
        kinds += r.feed(pinch_index(), 1)          # one glitchy frame
        kinds += r.feed(make_hand(index=True), 10)
        self.assertNotIn("left_click", kinds)


class TestCursor(unittest.TestCase):
    def test_control_box_maps_to_full_screen(self):
        x0, y0, x1, y1 = vm.CONTROL_BOX
        self.assertEqual(vm.map_to_screen((x0, y0), (1920, 1080)), (0, 0))
        self.assertEqual(vm.map_to_screen((x1, y1), (1920, 1080)), (1919, 1079))
        self.assertEqual(vm.map_to_screen((0, 0), (1920, 1080)), (0, 0))
        self.assertEqual(vm.map_to_screen((1, 1), (1920, 1080)), (1919, 1079))

    def test_smoother(self):
        s = vm.Smoother(alpha=0.5)
        self.assertEqual(s.update(0, 0), (0, 0))
        self.assertEqual(s.update(10, 10), (5, 5))


if __name__ == "__main__":
    unittest.main()
