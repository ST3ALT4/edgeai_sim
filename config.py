# ─────────────────────────────────────────
#  config.py  —  All tunable constants
# ─────────────────────────────────────────

# ── Video ────────────────────────────────
WIDTH, HEIGHT = 640, 360
FPS = 30

# ── Hand tracking ───────────────────────
# For main.py only; ds_main.py always tracks hands on the GPU.
#   opencv -> ResNet-18 hand pose model run by OpenCV
#   mock   -> no hands (smoke testing)
HAND_BACKEND = "opencv"

# ── Physics ──────────────────────────────
# Units: pixels, simulated seconds, and an arbitrary mass unit.
# G is chosen so a 2000-unit star gives a ~4 s orbit at 100 px.
G = 1000.0
SOFTENING = 6.0          # px; keeps the force finite at zero separation
DT = 1.0 / 240.0         # fixed integration step (simulated seconds)
MAX_STEPS_PER_FRAME = 32 # beyond this the sim slows down instead of stalling

RADIUS_SCALE = 2.0       # radius = RADIUS_SCALE * mass^(1/3)  (equal density)
MAX_BODIES = 24          # massive bodies (cost grows as n^2)
TRACER_COUNT = 400       # massless test particles in the galaxy preset
CULL_DISTANCE = 1500.0   # px from screen centre; escaped bodies are removed

# ── Time scale ───────────────────────────
TIME_SCALE_MIN = 0.1
TIME_SCALE_MAX = 3.0

# ── Gestures ─────────────────────────────
# Thumb-tip to index-tip gap, as a fraction of palm length. Release is looser
# than engage (hysteresis) so tracking jitter does not drop a held body.
PINCH_THRESHOLD = 0.25
PINCH_RELEASE   = 0.38
RELEASE_GRACE_FRAMES = 3   # frames of lost pinch/tracking before letting go

NEW_BODY_MASS     = 5.0
NEW_BODY_MASS_MAX = 500.0
MASS_GROWTH_RATE  = 1.5    # held new bodies grow as exp(rate * seconds)
GRAB_MARGIN       = 25.0   # px of slack when picking up an existing body
THROW_SMOOTHING   = 0.5    # 0 = very smooth, 1 = raw hand velocity
MAX_THROW_SPEED   = 500.0  # px/s

WELL_MASS = 1500.0         # mass of the fist gravity well

# Two open palms: normalised hand separation mapped onto the time scale
TIME_HANDS_NEAR = 0.15
TIME_HANDS_FAR  = 0.70
TIME_GESTURE_HOLD = 0.6   # seconds both palms must stay open before time changes

# ── Appearance ───────────────────────────
TRAIL_FADE = 3             # brightness lost per frame (0-255); lower = longer
BODY_COLORS = [            # BGR
    (255, 190, 90), (120, 220, 120), (90, 140, 255), (230, 130, 220),
    (220, 220, 110), (120, 200, 255), (200, 160, 255),
]
STAR_COLOR   = (110, 215, 255)
TRACER_COLOR = (200, 170, 150)
