"""All tunable numbers for the virtual mouse live here."""

# ---------------------------------------------------------------- camera ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ------------------------------------------------- region of interest (ROI) --
# Fixed box on the right side of the (mirrored) frame. Only this area is
# processed, so the face / background on the left are ignored.
ROI_X = 340          # left edge
ROI_Y = 60           # top edge
ROI_W = 280          # width
ROI_H = 300          # height

# ------------------------------------------------------ skin colour (HSV) --
# OpenCV HSV ranges: H 0-179, S 0-255, V 0-255.
# These defaults suit most skin tones under indoor light; tune them live with
# the "Settings" trackbars and press 's' to save them to settings.json.
HSV_LOWER = (0, 30, 60)
HSV_UPPER = (20, 150, 255)
SETTINGS_FILE = "settings.json"

# --------------------------------------------------------- preprocessing --
BLUR_KERNEL = (5, 5)       # Gaussian blur kernel (must be odd)
MORPH_KERNEL = 5           # elliptical structuring element size
ERODE_ITERATIONS = 1
DILATE_ITERATIONS = 1

# ------------------------------------------------------ finger counting --
MIN_HAND_AREA = 3000       # contours smaller than this (px^2) = no hand
DEFECT_MAX_ANGLE = 90      # valley between two fingers is sharper than this
DEFECT_MIN_DEPTH = 20      # valley must be at least this deep (px)
FIST_SOLIDITY = 0.88       # area/hull-area above this with no valleys = fist

# --------------------------------------------------------------- gestures --
STABLE_FRAMES = 5          # same finger count needed this many frames
CLICK_COOLDOWN = 0.6       # seconds between clicks
SCREENSHOT_HOLD = 1.0      # hold 5 fingers this long before a screenshot
SCREENSHOT_COOLDOWN = 2.0  # seconds between screenshots
SCREENSHOT_DIR = "screenshots"

# ----------------------------------------------------------- cursor move --
ROI_MARGIN = 40            # inner ROI margin; reaching it = screen edge
SMOOTHING = 0.25           # exponential smoothing factor (0..1, lower = smoother)

# ----------------------------------------------------------------- scroll --
SCROLL_STEP_PX = 15        # hand must move this many px to scroll one step
SCROLL_AMOUNT = 120        # pyautogui scroll units per step (+ up, - down)
