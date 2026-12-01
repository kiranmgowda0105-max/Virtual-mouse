"""Virtual Mouse using Hand Gestures (OpenCV + MediaPipe Hands).

Usage:
    python virtual_mouse.py              # control the real mouse
    python virtual_mouse.py --dry-run    # only print actions
    python virtual_mouse.py --frames 100 # process 100 frames, then exit

Press 'q' in the video window to quit.

Gestures (index / middle / ring / pinky = the four fingers, thumb used for pinches):
    MOVE        only index finger up          -> cursor follows index tip
    LEFT CLICK  pinch thumb + index           -> one click (2 quick = double click)
    RIGHT CLICK pinch thumb + middle          -> one right click
    SCROLL      index + middle up (V sign)    -> move hand up/down to scroll
    SCREENSHOT  fist held 1 second            -> one screenshot (2 s cooldown)
"""

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass

# Quieten OpenCV / MediaPipe (TensorFlow Lite) start-up logs. Must be set
# before the libraries are imported.
os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_FFMPEG", "0")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import pyautogui  # noqa: E402

pyautogui.PAUSE = 0          # no delay after each pyautogui call
pyautogui.FAILSAFE = False   # reaching a screen corner must not raise

# ------------------------------------------------------------------ settings
FRAME_W, FRAME_H = 640, 480
# Control rectangle in normalised frame coordinates (0..1). Moving the index
# tip across this box moves the cursor across the WHOLE screen, so the screen
# edges are reachable without the hand leaving the camera view.
CONTROL_BOX = (0.20, 0.15, 0.80, 0.65)    # x0, y0, x1, y1
SMOOTHING = 0.3              # exponential smoothing factor (lower = smoother)

PINCH_ON = 0.25              # pinch starts below this (fraction of hand size)
PINCH_OFF = 0.35             # pinch ends above this  (hysteresis gap)
STABLE_FRAMES = 3            # a gesture must be seen this many frames in a row
DOUBLE_CLICK_WINDOW = 0.6    # 2nd pinch within this time = double click (s)
RIGHT_CLICK_COOLDOWN = 0.4   # seconds
SCROLL_STEP = 0.04           # hand movement (fraction of frame) per scroll step
SCROLL_AMOUNT = 120          # wheel units per step (120 = one notch)
SCREENSHOT_HOLD = 1.0        # hold fist this long (s)
SCREENSHOT_COOLDOWN = 2.0    # seconds between screenshots
SCREENSHOT_DIR = "screenshots"

# --------------------------------------------------------- landmark indices
# MediaPipe gives 21 landmarks per hand:
#   0 wrist | thumb 1-4 | index 5-8 | middle 9-12 | ring 13-16 | pinky 17-20
# For each finger: MCP (knuckle), PIP (middle joint), DIP, TIP.
WRIST, THUMB_TIP = 0, 4
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20
FINGERS = [(INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
           (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)]

# Gesture names (also shown on screen)
NO_HAND = "NO HAND"
IDLE = "IDLE"
MOVE = "MOVE"
LEFT_CLICK = "LEFT CLICK"
RIGHT_CLICK = "RIGHT CLICK"
SCROLL = "SCROLL"
FIST = "FIST (screenshot)"


# ------------------------------------------------------------- hand geometry
def dist(a, b):
    """Euclidean distance between two (x, y) points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_size(lm):
    """Wrist -> middle-finger knuckle. This length barely changes when fingers
    bend, so it is a good reference to make thresholds distance-independent."""
    return max(dist(lm[WRIST], lm[MIDDLE_MCP]), 1e-6)


def fingers_up(lm):
    """(index, middle, ring, pinky) -> True if the finger is extended.

    A straight finger's tip is farther from the wrist than its PIP joint; a
    bent finger's tip folds back toward the wrist. Comparing distances (not
    just y values) keeps this correct when the hand is tilted or sideways."""
    w = lm[WRIST]
    return tuple(dist(lm[tip], w) > dist(lm[pip], w) for tip, pip in FINGERS)


def pinch_ratios(lm):
    """Thumb-index and thumb-middle tip distances, divided by hand size, so the
    same threshold works whether the hand is near or far from the camera."""
    size = hand_size(lm)
    return (dist(lm[THUMB_TIP], lm[INDEX_TIP]) / size,
            dist(lm[THUMB_TIP], lm[MIDDLE_TIP]) / size)


# ------------------------------------------------------------ gesture engine
@dataclass
class Action:
    kind: str                # "move", "left_click", "double_click",
                             # "right_click", "scroll", "screenshot"
    point: tuple = None      # normalised (x, y) for "move"
    amount: int = 0          # wheel units for "scroll" (+ up, - down)


class GestureEngine:
    """Turns landmark lists into one-shot mouse actions.

    1. classify() gives a raw gesture for this frame (pinch has priority).
    2. The raw gesture must repeat STABLE_FRAMES times to become the active
       gesture, so a single noisy frame can't click.
    3. Clicks fire only when a gesture STARTS (edge-triggered), never while
       it is held. Time is passed in, which makes this easy to unit test.
    """

    def __init__(self):
        self.gesture = NO_HAND
        self._pinch = None             # raw pinch state: None / LEFT / RIGHT
        self._candidate, self._streak = None, 0
        self._last_left_click = -1e9
        self._last_right_click = -1e9
        self._freeze_until = 0.0       # keep cursor still after a click
        self._scroll_anchor = None
        self._fist_start = 0.0
        self._fist_done = False
        self._last_screenshot = -1e9

    # ---------------------------------------------------------- classify
    def _update_pinch(self, lm):
        """Pinch with hysteresis: starts below PINCH_ON, ends above PINCH_OFF.
        The gap stops flicker when the fingers hover near the threshold."""
        left, right = pinch_ratios(lm)
        if self._pinch == LEFT_CLICK and left > PINCH_OFF:
            self._pinch = None
        elif self._pinch == RIGHT_CLICK and right > PINCH_OFF:
            self._pinch = None
        if self._pinch is None:
            # Only one pinch at a time: the closer finger wins (no clash).
            if left < PINCH_ON and left <= right:
                self._pinch = LEFT_CLICK
            elif right < PINCH_ON:
                self._pinch = RIGHT_CLICK
        return self._pinch

    def classify(self, lm):
        """Raw gesture for one frame. Exactly one gesture per frame."""
        pinch = self._update_pinch(lm)
        if pinch:
            return pinch
        up = fingers_up(lm)
        if up == (False, False, False, False):
            return FIST
        if up == (True, False, False, False):
            return MOVE
        if up == (True, True, False, False):
            return SCROLL
        return IDLE  # open palm or any other pose: do nothing

    # ------------------------------------------------------------ update
    def update(self, lm, now):
        """Feed one frame (lm = 21 (x, y) tuples, or None if no hand).
        Returns a list of Actions to perform this frame."""
        if lm is None:
            self._reset()
            return []

        raw = self.classify(lm)
        actions = []
        if self._is_stable(raw) and raw != self.gesture:
            self._leave(self.gesture, now)
            self.gesture = raw
            actions += self._enter(raw, lm, now)
        actions += self._hold(self.gesture, raw, lm, now)
        return actions

    def _is_stable(self, raw):
        if raw == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = raw, 1
        return self._streak >= STABLE_FRAMES

    def _reset(self):
        """No hand: do nothing and forget any half-finished gesture."""
        self.gesture = NO_HAND
        self._pinch = None
        self._candidate, self._streak = None, 0
        self._scroll_anchor = None

    def _enter(self, g, lm, now):
        """One-shot actions when gesture `g` starts."""
        if g == LEFT_CLICK:
            if now - self._last_left_click <= DOUBLE_CLICK_WINDOW:
                self._last_left_click = -1e9   # a 3rd pinch starts fresh
                return [Action("double_click")]
            self._last_left_click = now
            return [Action("left_click")]
        if g == RIGHT_CLICK:
            if now - self._last_right_click >= RIGHT_CLICK_COOLDOWN:
                self._last_right_click = now
                return [Action("right_click")]
        if g == SCROLL:
            self._scroll_anchor = scroll_y(lm)  # anchor resets every start
        if g == FIST:
            self._fist_start, self._fist_done = now, False
        return []

    def _leave(self, g, now):
        if g == LEFT_CLICK:
            # Keep the cursor still briefly so a 2nd pinch (double click)
            # lands on exactly the same spot.
            self._freeze_until = now + DOUBLE_CLICK_WINDOW

    def _hold(self, g, raw, lm, now):
        """Continuous actions while gesture `g` is active."""
        if g == MOVE:
            # Freeze while a pinch is forming or just after a click, so the
            # cursor doesn't drift away from the target.
            approaching_pinch = pinch_ratios(lm)[0] < PINCH_OFF
            if raw == MOVE and now >= self._freeze_until and not approaching_pinch:
                return [Action("move", point=lm[INDEX_TIP])]
        elif g == SCROLL and raw == SCROLL:
            return self._scroll(scroll_y(lm))
        elif g == FIST:
            return self._screenshot(now)
        return []

    def _scroll(self, y):
        """Scroll one step each time the hand moves SCROLL_STEP from the anchor.
        Up (smaller y) = scroll up = positive amount."""
        dy = self._scroll_anchor - y
        if abs(dy) < SCROLL_STEP:
            return []
        self._scroll_anchor = y
        return [Action("scroll", amount=SCROLL_AMOUNT if dy > 0 else -SCROLL_AMOUNT)]

    def _screenshot(self, now):
        if self._fist_done or now - self._fist_start < SCREENSHOT_HOLD:
            return []
        self._fist_done = True   # once per fist, however long it is held
        if now - self._last_screenshot < SCREENSHOT_COOLDOWN:
            return []
        self._last_screenshot = now
        return [Action("screenshot")]


def scroll_y(lm):
    """Height of the V sign: average y of index and middle tips."""
    return (lm[INDEX_TIP][1] + lm[MIDDLE_TIP][1]) / 2


# ------------------------------------------------------ cursor mapping
def map_to_screen(point, screen_size, box=CONTROL_BOX):
    """Linear mapping of the control box (normalised) onto the full screen."""
    x0, y0, x1, y1 = box
    fx = min(1.0, max(0.0, (point[0] - x0) / (x1 - x0)))
    fy = min(1.0, max(0.0, (point[1] - y0) / (y1 - y0)))
    return fx * (screen_size[0] - 1), fy * (screen_size[1] - 1)


class Smoother:
    """Exponential smoothing: pos = pos + alpha * (target - pos).
    Hand tracking jitters by a few pixels; this averages it out."""

    def __init__(self, alpha=SMOOTHING):
        self.alpha, self.pos = alpha, None

    def update(self, x, y):
        if self.pos is None:
            self.pos = (x, y)
        else:
            px, py = self.pos
            self.pos = (px + self.alpha * (x - px), py + self.alpha * (y - py))
        return self.pos


# ------------------------------------------------------------ mouse output
class Mouse:
    """Performs Actions with pyautogui, or only prints them in dry-run mode."""

    def __init__(self, dry_run):
        self.dry_run = dry_run
        self.screen = pyautogui.size()
        self.smoother = Smoother()
        self._last_move_print = 0.0

    def perform(self, action):
        kind = action.kind
        if kind == "move":
            self._move(action.point)
        elif kind == "screenshot":
            self._screenshot()
        elif self.dry_run:
            extra = f" {action.amount}" if kind == "scroll" else ""
            print(f"[DRY RUN] {kind}{extra}")
        elif kind == "left_click":
            pyautogui.click()
        elif kind == "double_click":
            pyautogui.doubleClick()
        elif kind == "right_click":
            pyautogui.click(button="right")
        elif kind == "scroll":
            pyautogui.scroll(action.amount)

    def _move(self, point):
        x, y = self.smoother.update(*map_to_screen(point, self.screen))
        if not self.dry_run:
            pyautogui.moveTo(int(x), int(y))
        elif time.time() - self._last_move_print > 0.5:  # don't flood console
            print(f"[DRY RUN] move to ({x:.0f}, {y:.0f})")
            self._last_move_print = time.time()

    def _screenshot(self):
        os.makedirs(SCREENSHOT_DIR, exist_ok=True)
        path = os.path.join(SCREENSHOT_DIR,
                            time.strftime("screenshot_%Y%m%d_%H%M%S.png"))
        if self.dry_run:
            print(f"[DRY RUN] screenshot -> {path}")
        else:
            pyautogui.screenshot(path)
            print(f"Screenshot saved: {path}")


# ------------------------------------------------------- camera + display
def open_camera(index):
    """DirectShow first on Windows (opens fast), then the default backend.
    Returns a VideoCapture that really delivers frames, or None."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" \
        else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            if cap.read()[0]:
                return cap
        cap.release()
    return None


def draw_overlay(frame, hand_landmarks, gesture, fps, dry_run):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = CONTROL_BOX
    cv2.rectangle(frame, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)),
                  (255, 0, 255), 2)
    if hand_landmarks is not None:
        mp.solutions.drawing_utils.draw_landmarks(
            frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
    text = f"{gesture}   FPS: {fps:.0f}" + ("   [DRY RUN]" if dry_run else "")
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)
    cv2.putText(frame, "q: quit", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)


def run(cap, args):
    engine, mouse = GestureEngine(), Mouse(args.dry_run)
    fps, prev, frames = 0.0, time.time(), 0
    window = "Virtual Mouse"

    with mp.solutions.hands.Hands(max_num_hands=1,
                                  min_detection_confidence=0.7,
                                  min_tracking_confidence=0.7) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped delivering frames - exiting.")
                break

            # Mirror so moving your hand right moves the cursor right.
            frame = cv2.flip(frame, 1)
            # MediaPipe expects RGB; OpenCV delivers BGR.
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            hand = None
            lm = None
            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                lm = [(p.x, p.y) for p in hand.landmark]  # normalised 0..1

            now = time.time()
            for action in engine.update(lm, now):
                mouse.perform(action)

            dt, prev = now - prev, now
            if dt > 0:
                fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt

            draw_overlay(frame, hand, engine.gesture, fps, args.dry_run)
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break  # closed with the X button

            frames += 1
            if args.frames and frames >= args.frames:
                print(f"Processed {frames} frames - exiting.")
                break


def parse_args():
    p = argparse.ArgumentParser(description="Virtual mouse (OpenCV + MediaPipe)")
    p.add_argument("--dry-run", action="store_true",
                   help="print actions instead of moving/clicking the mouse")
    p.add_argument("--frames", type=int, default=0,
                   help="exit after N frames (0 = run until 'q')")
    p.add_argument("--camera", type=int, default=0, help="camera index")
    return p.parse_args()


def main():
    args = parse_args()
    cap = open_camera(args.camera)
    if cap is None:
        print(f"No webcam found (camera index {args.camera}). "
              "Connect a camera or try --camera 1, then run again.")
        return 0
    try:
        run(cap, args)
    except KeyboardInterrupt:
        print("Interrupted - exiting.")
    except Exception as exc:  # never end with a raw traceback
        print(f"Error: {exc}")
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
