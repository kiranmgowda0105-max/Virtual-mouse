"""Virtual Mouse using Hand Gestures (pure OpenCV, no ML).

Usage:
    python virtual_mouse.py              # control the real mouse
    python virtual_mouse.py --dry-run    # only print actions
    python virtual_mouse.py --frames 100 # process 100 frames then exit

Keys (in the video window):  q = quit,  s = save HSV settings
"""

import argparse
import os
import sys
import time

# Hide OpenCV's internal backend warnings (e.g. when probing a missing camera)
# so the user only sees our own clear messages. Must be set before importing cv2.
os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
# FFmpeg is for video files, not webcams; skipping it avoids noisy errors.
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_FFMPEG", "0")

import cv2  # noqa: E402

import config
import gestures
from hand_detector import (HandDetector, HSVTrackbars, draw_result,
                           load_hsv_settings, save_hsv_settings)
from mouse_controller import MouseController

MAIN_WINDOW = "Virtual Mouse"
MASK_WINDOW = "Mask"


def parse_args():
    p = argparse.ArgumentParser(description="Virtual mouse using hand gestures")
    p.add_argument("--dry-run", action="store_true",
                   help="print mouse actions instead of performing them")
    p.add_argument("--frames", type=int, default=0,
                   help="process N frames then exit (0 = run until 'q')")
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX,
                   help="camera index (default 0)")
    return p.parse_args()


def open_camera(index):
    """Try DirectShow first (fast to open on Windows), then the default
    backend. Returns an opened VideoCapture that delivers frames, or None."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" \
        else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


def draw_hud(frame, result, gesture, fps, dry_run):
    lines = [
        f"Fingers: {result.finger_count if result.found else '-'}",
        f"Gesture: {gesture}",
        f"FPS: {fps:.1f}",
    ]
    if dry_run:
        lines.append("DRY RUN")
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2)
    cv2.putText(frame, "q: quit   s: save HSV", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def run(cap, args):
    lower, upper = load_hsv_settings()
    detector = HandDetector(lower, upper)
    trackbars = HSVTrackbars(lower, upper)
    recognizer = gestures.GestureRecognizer()
    mouse = MouseController(dry_run=args.dry_run)

    fps, prev_time, frame_no = 0.0, time.time(), 0
    prev_gesture = recognizer.gesture

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera stopped delivering frames - exiting.")
            break

        # Image processing
        detector.set_hsv_range(*trackbars.read())
        frame, roi = HandDetector.prepare_frame(frame)
        result = detector.detect(roi)

        # Gesture -> mouse action
        now = time.time()
        count = result.finger_count if result.found else None
        action = recognizer.update(count, result.fingertip, result.centroid, now)
        if recognizer.gesture != prev_gesture:
            mouse.gesture_changed()
            prev_gesture = recognizer.gesture
        mouse.perform(action)

        # FPS (smoothed so the number is readable)
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

        # Display
        draw_result(frame, result)
        draw_hud(frame, result, recognizer.gesture, fps, args.dry_run)
        cv2.imshow(MAIN_WINDOW, frame)
        cv2.imshow(MASK_WINDOW, result.mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if cv2.getWindowProperty(MAIN_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break  # window closed with the X button
        if key == ord("s"):
            path = save_hsv_settings(*trackbars.read())
            print(f"HSV settings saved to {path}")

        frame_no += 1
        if args.frames and frame_no >= args.frames:
            print(f"Processed {frame_no} frames - exiting.")
            break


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
    except Exception as exc:  # never crash with a raw traceback
        print(f"Error: {exc}")
        return 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
