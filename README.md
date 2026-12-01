# Virtual Mouse using Hand Gestures

A CGIP (Computer Graphics & Image Processing) mini project that lets you control
the mouse with your hand in front of a webcam. It uses **only classic OpenCV
image processing**: skin-colour segmentation, morphology, contours, convex hull
and convexity defects. No MediaPipe and no machine-learning model.

## Features

- Real-time hand detection inside a fixed region of interest (ROI)
- Finger counting (0-5) using convexity defects and the cosine rule
- Cursor movement with full-screen mapping and exponential smoothing
- Left click, right click, scroll and screenshot gestures
- Stable gestures: a gesture needs 5 identical frames in a row before it is accepted
- Clicks and screenshots fire **once** per gesture, with cooldowns
- Live HSV trackbars to tune skin colour, saved to `settings.json`
- On-screen display: contour, hull, defects, fingertip, finger count, gesture, FPS
- `--dry-run` mode that prints actions instead of moving the mouse
- Automated tests with synthetic hand images

## Gestures

| Fingers | Gesture      | Action                                                        |
|:-------:|--------------|---------------------------------------------------------------|
| 0 (fist)| Idle         | Nothing happens (pause)                                       |
| 1       | Move         | Cursor follows your fingertip                                 |
| 2       | Left click   | One left click (0.6 s cooldown)                               |
| 3       | Right click  | One right click (0.6 s cooldown)                              |
| 4       | Scroll       | Move hand up = scroll up, down = scroll down                  |
| 5       | Screenshot   | Hold for 1 s and a screenshot goes to `screenshots/` (2 s cooldown) |

## Image-processing pipeline

1. **Capture and mirror**: the webcam frame is flipped horizontally (`cv2.flip`)
   so the screen acts like a mirror.
2. **Region of interest**: only a fixed box on the right side is processed. This
   is faster and ignores your face and the background.
3. **Gaussian blur**: `cv2.GaussianBlur` smooths the image with a bell-shaped
   (Gaussian) kernel, which removes sensor noise before thresholding.
4. **HSV conversion**: `cv2.cvtColor(..., COLOR_BGR2HSV)`. In HSV, *Hue* is the
   colour, *Saturation* is its purity and *Value* is its brightness. Skin has a
   narrow hue range, so HSV separates it better than RGB when the light changes.
5. **Thresholding**: `cv2.inRange(hsv, lower, upper)` makes a binary mask.
   Skin pixels become 255 (white) and everything else becomes 0 (black).
6. **Morphology**:
   - *Erosion* shrinks white regions and deletes small noise specks.
   - *Dilation* grows them back to restore the hand's size.
   - *Closing* (dilate, then erode) fills small holes inside the hand.
7. **Contours**: `cv2.findContours` traces the boundaries of the white blobs.
   The largest one is taken as the hand. If its area is below `MIN_HAND_AREA`,
   there is no hand.
8. **Convex hull**: `cv2.convexHull` gives the smallest convex polygon around the
   hand, like stretching a rubber band around it.
9. **Convexity defects**: `cv2.convexityDefects` finds the places where the
   contour dips inside the hull. Each defect has a *start* and *end* point (on
   the hull, e.g. two fingertips), a *far* point (the valley between fingers)
   and a *depth*.
10. **Cosine rule**: for the triangle start-far-end, with
    `a = |start-end|`, `b = |far-start|` and `c = |far-end|`:

    ```
    angle = acos((b² + c² - a²) / (2·b·c))
    ```

    The gap between two fingers is narrow, so it is counted only when
    **angle < 90°** and **depth > `DEFECT_MIN_DEPTH`**.
    Then **fingers = valleys + 1**, clamped to 0..5.
11. **Fist or one finger?** Both have zero valleys. **Solidity** = contour area /
    hull area tells them apart. A fist is almost convex (solidity ≥ 0.88 → 0
    fingers), while a raised finger leaves empty space inside the hull
    (→ 1 finger).
12. **Fingertip**: the topmost contour point (smallest y) drives the cursor.
13. **Gestures to mouse**: a finger count must stay the same for 5 frames. The
    ROI, minus an inner margin, is mapped to the full screen and then smoothed
    with an exponential moving average: `new = old + α·(target − old)`.

## Setup (Windows, PowerShell)

```powershell
git clone https://github.com/kiranmgowda0105-max/Virtual-mouse.git
cd Virtual-mouse
py -3.14 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -c "import cv2, numpy, pyautogui; print(cv2.__version__)"
```

You don't need to activate the venv. Calling `venv\Scripts\python.exe` directly
also avoids PowerShell's script-execution policy.

## How to run

```powershell
venv\Scripts\python.exe virtual_mouse.py              # real mouse control
venv\Scripts\python.exe virtual_mouse.py --dry-run    # only print actions (safe demo)
venv\Scripts\python.exe virtual_mouse.py --frames 100 # stop after 100 frames
venv\Scripts\python.exe virtual_mouse.py --camera 1   # use another webcam
```

Keys (with the video window focused): **q** quits, **s** saves the HSV settings.

Three windows open:
- **Virtual Mouse**: the mirrored video with the ROI box, contour (green),
  hull (blue), defects (red), fingertip (yellow), finger count, gesture and FPS
- **Mask**: the binary skin mask
- **Settings**: HSV trackbars

Run the tests:

```powershell
venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Tuning the skin colour

1. Run the app and put your hand inside the white ROI box.
2. Watch the **Mask** window. You want your hand solid white and the background black.
3. In **Settings**:
   - If the background shows up white, raise **S min** / **V min**, or lower **H max**.
   - If parts of your hand are black, lower **S min** / **V min**, or raise **H max** / **S max**.
4. Press **s** to save the values to `settings.json`. They load automatically next time.

Other numbers (ROI position, depth/angle thresholds, smoothing, cooldowns) are in `config.py`.

## Tips for good detection

- Use a **plain, non-skin-coloured background** (a dark or blue wall works best).
- Use **good, even lighting** from the front, and avoid strong backlight or windows behind you.
- Wear **full sleeves** so your arm doesn't merge with your hand.
- Keep only your hand in the ROI box, with fingers clearly spread apart.
- Hold each gesture steady for a moment. It needs 5 stable frames.
- Make a fist (idle) before you change gestures, to avoid accidental clicks.

## Project structure

```
Virtual-mouse/
├── virtual_mouse.py      # entry point: camera loop, windows, keys, CLI options
├── hand_detector.py      # all image processing + drawing + HSV trackbars
├── gestures.py           # finger count -> gesture (stability, cooldowns), cursor mapping
├── mouse_controller.py   # pyautogui actions, DRY_RUN mode
├── config.py             # all tunable numbers
├── tests/
│   └── test_detector.py  # synthetic-hand and gesture-logic tests (unittest)
├── requirements.txt
├── README.md
└── .gitignore
```
