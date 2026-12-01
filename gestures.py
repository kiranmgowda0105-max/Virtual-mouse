"""Turns a stream of finger counts into mouse actions.

Rules:
  * A gesture becomes active only after the same finger count is seen for
    STABLE_FRAMES consecutive frames (filters out flicker).
  * Clicks and screenshots are edge-triggered: they fire once when the gesture
    starts (or, for screenshots, once after the hold time), never every frame,
    and they respect cooldowns.

This module is pure logic (no OpenCV windows, no pyautogui) so it is easy to
unit test: time is passed in by the caller.
"""

from dataclasses import dataclass

import config

# Gesture names
NONE = "NO HAND"
IDLE = "IDLE (fist)"
MOVE = "MOVE"
LEFT_CLICK = "LEFT CLICK"
RIGHT_CLICK = "RIGHT CLICK"
SCROLL = "SCROLL"
SCREENSHOT = "SCREENSHOT"

GESTURE_FOR_COUNT = {0: IDLE, 1: MOVE, 2: LEFT_CLICK, 3: RIGHT_CLICK,
                     4: SCROLL, 5: SCREENSHOT}


@dataclass
class Action:
    """What the mouse controller should do this frame."""
    kind: str = None     # None, "move", "left_click", "right_click",
                         # "scroll", "screenshot"
    point: tuple = None  # ROI point for "move"
    amount: int = 0      # scroll amount for "scroll"


class GestureRecognizer:
    def __init__(self, stable_frames=config.STABLE_FRAMES):
        self.stable_frames = stable_frames
        self._candidate = None      # finger count currently being observed
        self._streak = 0            # how many frames in a row we saw it
        self.gesture = NONE         # the confirmed (stable) gesture
        self._gesture_start = 0.0   # when the current gesture became stable
        self._fired = False         # one-shot action already done for it?
        self._last_click = -1e9
        self._last_screenshot = -1e9
        self._scroll_anchor_y = None

    # ------------------------------------------------------------ stability
    def _update_stable(self, finger_count, now):
        """Return True when the stable gesture changed this frame."""
        if finger_count == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = finger_count, 1

        if self._streak < self.stable_frames:
            return False
        new_gesture = GESTURE_FOR_COUNT.get(finger_count, NONE)
        if new_gesture == self.gesture:
            return False
        self.gesture = new_gesture
        self._gesture_start = now
        self._fired = False
        return True

    # --------------------------------------------------------------- update
    def update(self, finger_count, fingertip=None, centroid=None, now=0.0):
        """Feed one frame. finger_count=None means no hand was found.
        Returns an Action (kind=None if nothing should happen)."""
        started = self._update_stable(finger_count, now)
        g = self.gesture

        if g == MOVE and fingertip is not None:
            return Action("move", point=fingertip)

        if g in (LEFT_CLICK, RIGHT_CLICK):
            return self._click(g, now)

        if g == SCROLL and centroid is not None:
            return self._scroll(centroid[1], reset=started)

        if g == SCREENSHOT:
            return self._screenshot(now)

        return Action()  # IDLE / NO HAND: do nothing

    def _click(self, gesture, now):
        if self._fired or now - self._last_click < config.CLICK_COOLDOWN:
            return Action()
        self._fired = True  # once per gesture, even if the cooldown blocked it
        self._last_click = now
        return Action("left_click" if gesture == LEFT_CLICK else "right_click")

    def _scroll(self, y, reset):
        """Scroll when the hand moved SCROLL_STEP_PX away from the anchor.
        Hand up (smaller y) -> scroll up (positive amount)."""
        if reset or self._scroll_anchor_y is None:
            self._scroll_anchor_y = y
            return Action()
        dy = self._scroll_anchor_y - y
        if abs(dy) < config.SCROLL_STEP_PX:
            return Action()
        self._scroll_anchor_y = y  # move the anchor so scrolling is stepwise
        direction = 1 if dy > 0 else -1
        return Action("scroll", amount=direction * config.SCROLL_AMOUNT)

    def _screenshot(self, now):
        if self._fired or now - self._gesture_start < config.SCREENSHOT_HOLD:
            return Action()
        self._fired = True
        if now - self._last_screenshot < config.SCREENSHOT_COOLDOWN:
            return Action()
        self._last_screenshot = now
        return Action("screenshot")

    def reset_scroll(self):
        self._scroll_anchor_y = None


# ------------------------------------------------------- cursor mapping ---
def map_to_screen(point, roi_size, screen_size, margin=config.ROI_MARGIN):
    """Map an ROI point to screen pixels. The inner rectangle (ROI minus
    `margin` on every side) is stretched to the full screen, so the screen
    corners are reachable without the hand leaving the ROI."""
    (x, y), (rw, rh), (sw, sh) = point, roi_size, screen_size
    fx = (x - margin) / max(1, rw - 2 * margin)
    fy = (y - margin) / max(1, rh - 2 * margin)
    fx, fy = min(1.0, max(0.0, fx)), min(1.0, max(0.0, fy))
    return fx * (sw - 1), fy * (sh - 1)


class Smoother:
    """Exponential moving average: new = old + alpha * (target - old).
    Small alpha = smoother but laggier cursor."""

    def __init__(self, alpha=config.SMOOTHING):
        self.alpha = alpha
        self.value = None

    def reset(self):
        self.value = None

    def update(self, x, y):
        if self.value is None:
            self.value = (x, y)
        else:
            px, py = self.value
            self.value = (px + self.alpha * (x - px), py + self.alpha * (y - py))
        return self.value
