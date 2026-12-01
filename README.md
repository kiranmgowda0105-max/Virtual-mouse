# Virtual Mouse using Hand Gestures (OpenCV + MediaPipe)

Control your computer's mouse with hand gestures in front of a webcam.
**OpenCV** captures and displays the video. **MediaPipe Hands** finds 21 hand
landmarks in each frame. Simple geometry on those landmarks recognises the
gestures, and **PyAutoGUI** moves and clicks the mouse.

## Gestures

| Gesture       | Hand pose                                 | Action                                     |
|---------------|-------------------------------------------|--------------------------------------------|
| Move          | Only the index finger up                  | Cursor follows your index fingertip        |
| Left click    | Pinch thumb tip + index tip               | One click; the cursor freezes during the pinch |
| Double click  | Two quick left pinches (within 0.6 s)     | Double click                               |
| Right click   | Pinch thumb tip + middle tip              | One right click                            |
| Scroll        | Index + middle up (V sign), move hand     | Hand up = scroll up, hand down = scroll down |
| Screenshot    | Fist held for 1 second                    | Saves `screenshots/screenshot_<time>.png` (2 s cooldown) |
| (nothing)     | Open palm, other poses, or no hand        | Does nothing                               |

Each click or screenshot fires **once** per gesture. Holding a pinch does not
repeat it. Only one gesture can be active at a time.

## Setup (Windows, PowerShell)

```powershell
# Python 3.11 is needed (MediaPipe 0.10.21 has no wheels for newer versions)
winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements

git clone https://github.com/kiranmgowda0105-max/Virtual-mouse.git
cd Virtual-mouse
py -3.11 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe -c "import cv2, mediapipe as mp; mp.solutions.hands.Hands(); print('OK')"
```

## How to run

```powershell
venv\Scripts\python.exe virtual_mouse.py              # real mouse control
venv\Scripts\python.exe virtual_mouse.py --dry-run    # only print actions (safe demo)
venv\Scripts\python.exe virtual_mouse.py --frames 100 # exit after 100 frames
venv\Scripts\python.exe virtual_mouse.py --camera 1   # use another webcam
```

Press **q** in the video window (or close it) to quit. The window shows:
- the mirrored webcam image
- the hand skeleton
- the purple **control rectangle**
- the current gesture and the FPS

Run the tests:

```powershell
venv\Scripts\python.exe -m unittest discover -s tests -v
```

## How it works

1. **Capture**: OpenCV reads a webcam frame, using DirectShow on Windows. The
   frame is mirrored with `cv2.flip` so the screen behaves like a mirror.
2. **Landmarks**: the frame is converted from BGR to RGB and passed to
   MediaPipe Hands. Its palm detector finds the hand, and its landmark model
   returns 21 points (wrist, plus 4 joints per finger) in normalised 0–1
   coordinates.
3. **Finger up/down**: a finger is "up" when its **tip is farther from the wrist
   than its PIP (middle) joint**. A bent finger folds back toward the wrist.
   This compares distances rather than y-coordinates, so it still works when
   the hand is tilted.
4. **Pinch**: `distance(thumb tip, index tip) / hand size`, where hand size is
   the wrist-to-middle-knuckle distance. Dividing by hand size makes the
   threshold work whether your hand is near or far from the camera.
   **Hysteresis**: a pinch starts below 0.25 and ends only above 0.35, so it
   doesn't flicker on and off near the threshold.
5. **Gesture choice**: exactly one gesture per frame. A pinch has priority, then
   fist, move (index only) and scroll (index + middle). Any other pose is idle.
   A gesture must be seen in **3 consecutive frames** before it activates, so
   one noisy frame can't click.
6. **Edge-triggered actions**: clicks fire only when a gesture *starts*. Scroll
   and move act on every frame while their gesture is held. The screenshot
   fires once after the fist has been held for 1 s.
7. **Cursor mapping**: the index tip's position inside the control rectangle is
   mapped linearly to the full screen. **Exponential smoothing**
   (`pos += 0.3 × (target − pos)`) removes jitter. The cursor freezes while a
   pinch is forming and for 0.6 s after a click, so clicks land where you
   pointed.

## Tips

- Good, even lighting. Keep your whole hand visible, about 40–70 cm from the camera.
- Keep the index fingertip inside the purple rectangle while moving.
- Make the pinch clearly, then open your fingers again.
- Try `--dry-run` first to practise the gestures without clicking anything.

## Project structure

```
Virtual-mouse/
├── virtual_mouse.py           # the whole app: camera, MediaPipe, gestures, mouse
├── tests/
│   └── test_virtual_mouse.py  # unit tests with fake landmark lists
├── requirements.txt
├── README.md
└── .gitignore
```
