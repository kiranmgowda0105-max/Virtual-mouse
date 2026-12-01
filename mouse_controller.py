"""Performs the real mouse/keyboard actions with pyautogui.

In DRY_RUN mode nothing is moved or clicked: every action is only printed,
which is useful for testing and for demos without losing control of the mouse.
"""

import os
import time

import pyautogui

import config
from gestures import Smoother, map_to_screen

pyautogui.PAUSE = 0          # no artificial delay after each call
pyautogui.FAILSAFE = False   # moving to a corner must not raise an exception


class MouseController:
    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.screen_size = pyautogui.size()
        self.smoother = Smoother()
        self._last_printed_move = 0.0

    def perform(self, action):
        """Dispatch a gestures.Action to the matching method."""
        if action.kind == "move":
            self.move(action.point)
        elif action.kind == "left_click":
            self.click("left")
        elif action.kind == "right_click":
            self.click("right")
        elif action.kind == "scroll":
            self.scroll(action.amount)
        elif action.kind == "screenshot":
            self.screenshot()

    def gesture_changed(self):
        """Called when the stable gesture changes: the next MOVE starts at the
        hand position instead of sliding from the old cursor position."""
        self.smoother.reset()

    def move(self, roi_point):
        target = map_to_screen(roi_point, (config.ROI_W, config.ROI_H),
                               self.screen_size)
        x, y = self.smoother.update(*target)
        if self.dry_run:
            now = time.time()
            if now - self._last_printed_move > 0.5:  # don't flood the console
                print(f"[DRY RUN] move to ({x:.0f}, {y:.0f})")
                self._last_printed_move = now
            return
        pyautogui.moveTo(int(x), int(y))

    def click(self, button):
        if self.dry_run:
            print(f"[DRY RUN] {button} click")
            return
        pyautogui.click(button=button)

    def scroll(self, amount):
        if self.dry_run:
            print(f"[DRY RUN] scroll {'up' if amount > 0 else 'down'} ({amount})")
            return
        pyautogui.scroll(amount)

    def screenshot(self):
        os.makedirs(config.SCREENSHOT_DIR, exist_ok=True)
        name = time.strftime("screenshot_%Y%m%d_%H%M%S.png")
        path = os.path.join(config.SCREENSHOT_DIR, name)
        if self.dry_run:
            print(f"[DRY RUN] screenshot -> {path}")
            return
        pyautogui.screenshot(path)
        print(f"Screenshot saved: {path}")
