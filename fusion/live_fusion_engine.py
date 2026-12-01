import cv2
import os
import math
import time
import json
from pathlib import Path
from collections import deque
from pathlib import Path
from fusion.risk_engine import RiskEngine, RiskFeatures
from alert.sound_alert import SoundAlert
from storage.session_recorder import SessionRecorder


import mediapipe as mp
from ultralytics import YOLO


# =========================================================
# LIVE DRIVER INTELLIGENCE PIPELINE
# =========================================================
#
# ONE CAMERA
#      ↓
# FACE + HAND + PHONE
#      ↓
# EAR / MAR / PERCLOS
# HEAD POSE / GAZE
# PHONE INTERACTION
#      ↓
# DROWSINESS EVIDENCE
# DISTRACTION EVIDENCE
#      ↓
# FEATURE FUSION
#      ↓
# UNIFIED DRIVER STATE
#
# This is an integration layer.
# Risk Engine converts fused evidence into an explainable safety risk score.
# =========================================================


# =========================================================
# PATHS
# =========================================================

FACE_MODEL_PATH = "models/face_landmarker.task"

HAND_MODEL_PATH = "models/hand_landmarker.task"

GAZE_CONFIG_PATH = (
    "eyes/gaze_calibration_config.json"
)

MAR_CONFIG_PATH = (
    "mouth/mar_calibration_config.json"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

STOP_FLAG = (
    PROJECT_ROOT /
    "storage" /
    "ai_engine_stop.flag"
)


# =========================================================
# PERFORMANCE
# =========================================================

# YOLO phone detection every N frames.
# Previous phone result is reused between detections.

PHONE_DETECTION_INTERVAL = 3

YOLO_IMAGE_SIZE = 416

PHONE_CONFIDENCE = 0.35


# =========================================================
# EAR / DROWSINESS
# =========================================================

try:

    from eyes.calibration_config import (
        BASELINE_EAR,
        ADAPTIVE_EAR_THRESHOLD
    )

except Exception:

    BASELINE_EAR = 0.299

    ADAPTIVE_EAR_THRESHOLD = 0.209


EAR_THRESHOLD = ADAPTIVE_EAR_THRESHOLD


PERCLOS_WINDOW = 60.0

PERCLOS_WARMUP = 30.0

LONG_CLOSURE_THRESHOLD = 1.5

MIN_BLINK_DURATION = 0.08

MAX_BLINK_DURATION = 0.8

RECENT_CLOSURE_WINDOW = 60.0

BLINK_WINDOW = 60.0


# =========================================================
# MAR / YAWN
# =========================================================

try:

    with open(
        MAR_CONFIG_PATH,
        "r"
    ) as file:

        mar_config = json.load(file)


    MOUTH_OPEN_THRESHOLD = (
        mar_config.get(
            "mouth_open_threshold",
            0.251
        )
    )


    YAWN_THRESHOLD = (
        mar_config.get(
            "yawn_threshold",
            0.307
        )
    )

except Exception:

    MOUTH_OPEN_THRESHOLD = 0.251

    YAWN_THRESHOLD = 0.307


YAWN_MIN_DURATION = 1.5

YAWN_WINDOW = 300.0


# =========================================================
# DROWSINESS THRESHOLDS
# =========================================================

PERCLOS_POSSIBLE = 15.0

PERCLOS_DROWSY = 25.0

PERCLOS_STRONG = 35.0

# A single short long-closure is only a candidate.
# It must be sustained much longer before it can become
# actual drowsiness by itself.
SINGLE_CLOSURE_DROWSY_TIME = 4.0

SINGLE_CLOSURE_STRONG_TIME = 6.0

# Repeated evidence is required for pattern-based drowsiness.
MIN_REPEATED_CLOSURES = 2

STRONG_REPEATED_CLOSURES = 3

MIN_REPEATED_YAWNS = 2

DROWSINESS_TIME = 2.0

STRONG_DROWSINESS_TIME = 3.0


# =========================================================
# ALERT GATING
# =========================================================

# Risk 0-44 = monitoring only.
# WARNING starts only at 45.
ALERT_WARNING_THRESHOLD = 45

ALERT_HIGH_RISK_THRESHOLD = 65

ALERT_CRITICAL_THRESHOLD = 85

# Risk must remain above a threshold before the alert changes.
ALERT_WARNING_DELAY = 1.5

ALERT_HIGH_RISK_DELAY = 1.0

ALERT_CRITICAL_DELAY = 0.5

# Risk must stay below 45 before recovery.
ALERT_RECOVERY_DELAY = 2.0


# =========================================================
# HEAD POSE
# =========================================================

HEAD_YAW_THRESHOLD = 15.0

HEAD_PITCH_THRESHOLD = 15.0


# =========================================================
# GAZE
# =========================================================

GAZE_STABLE_FRAMES = 5


# =========================================================
# PHONE / HAND
# =========================================================

PHONE_NEAR_THRESHOLD = 0.35

PHONE_CONTACT_THRESHOLD = 0.8


# =========================================================
# DISTRACTION
# =========================================================

DISTRACTION_THRESHOLD = 1.5


# =========================================================
# MEDIAPIPE
# =========================================================

BaseOptions = mp.tasks.BaseOptions

RunningMode = mp.tasks.vision.RunningMode


FaceLandmarker = (
    mp.tasks.vision.FaceLandmarker
)

FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)


HandLandmarker = (
    mp.tasks.vision.HandLandmarker
)

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)


# =========================================================
# FACE LANDMARKER
# =========================================================

face_options = FaceLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=FACE_MODEL_PATH
    ),

    running_mode=RunningMode.IMAGE,

    num_faces=1,

    min_face_detection_confidence=0.5,

    min_face_presence_confidence=0.5,

    min_tracking_confidence=0.5,

    output_facial_transformation_matrixes=True

)


face_detector = (
    FaceLandmarker.create_from_options(
        face_options
    )
)


# =========================================================
# HAND LANDMARKER
# =========================================================

hand_options = HandLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=HAND_MODEL_PATH
    ),

    running_mode=RunningMode.IMAGE,

    num_hands=2,

    min_hand_detection_confidence=0.5,

    min_hand_presence_confidence=0.5,

    min_tracking_confidence=0.5

)


hand_detector = (
    HandLandmarker.create_from_options(
        hand_options
    )
)


# =========================================================
# YOLO
# =========================================================

print("Loading YOLO phone model...")

phone_model = YOLO(
    "yolo26n.pt"
)


# =========================================================
# LOAD GAZE CALIBRATION
# =========================================================

try:

    with open(
        GAZE_CONFIG_PATH,
        "r"
    ) as file:

        gaze_config = json.load(file)

except Exception:

    print(
        "WARNING: Gaze calibration file not found."
    )

    gaze_config = {}


CENTER_H = gaze_config.get(
    "center_horizontal",
    0.547
)

CENTER_V = gaze_config.get(
    "center_vertical",
    0.423
)


LEFT_THRESHOLD = gaze_config.get(
    "left_threshold",
    0.598
)

RIGHT_THRESHOLD = gaze_config.get(
    "right_threshold",
    0.480
)

UP_THRESHOLD = gaze_config.get(
    "up_threshold",
    0.411
)

DOWN_THRESHOLD = gaze_config.get(
    "down_threshold",
    0.346
)


HORIZONTAL_MODE = gaze_config.get(
    "horizontal_mode",
    "REVERSED"
)

VERTICAL_MODE = gaze_config.get(
    "vertical_mode",
    "REVERSED"
)


# =========================================================
# LANDMARKS
# =========================================================

RIGHT_EYE = [
    33,
    160,
    158,
    133,
    153,
    144
]

LEFT_EYE = [
    362,
    385,
    387,
    263,
    373,
    380
]


RIGHT_IRIS = [
    468,
    469,
    470,
    471,
    472
]

LEFT_IRIS = [
    473,
    474,
    475,
    476,
    477
]


# =========================================================
# HELPERS
# =========================================================

def distance(
    p1,
    p2
):

    return math.sqrt(

        (p2[0] - p1[0]) ** 2
        +
        (p2[1] - p1[1]) ** 2

    )


def get_point(
    landmark,
    width,
    height
):

    return (

        landmark.x * width,

        landmark.y * height

    )


# =========================================================
# EAR
# =========================================================

def calculate_ear(
    landmarks,
    indexes,
    width,
    height
):

    points = [

        get_point(
            landmarks[index],
            width,
            height
        )

        for index in indexes

    ]


    vertical_1 = distance(
        points[1],
        points[5]
    )


    vertical_2 = distance(
        points[2],
        points[4]
    )


    horizontal = distance(
        points[0],
        points[3]
    )


    if horizontal <= 0:

        return 0.0


    return (

        vertical_1
        +
        vertical_2

    ) / (

        2.0
        *
        horizontal

    )


# =========================================================
# MAR
# =========================================================

def calculate_mar(
    landmarks,
    width,
    height
):

    p13 = get_point(
        landmarks[13],
        width,
        height
    )

    p14 = get_point(
        landmarks[14],
        width,
        height
    )


    p82 = get_point(
        landmarks[82],
        width,
        height
    )

    p87 = get_point(
        landmarks[87],
        width,
        height
    )


    p312 = get_point(
        landmarks[312],
        width,
        height
    )

    p317 = get_point(
        landmarks[317],
        width,
        height
    )


    p61 = get_point(
        landmarks[61],
        width,
        height
    )

    p291 = get_point(
        landmarks[291],
        width,
        height
    )


    vertical_1 = distance(
        p13,
        p14
    )

    vertical_2 = distance(
        p82,
        p87
    )

    vertical_3 = distance(
        p312,
        p317
    )


    horizontal = distance(
        p61,
        p291
    )


    if horizontal <= 0:

        return 0.0


    return (

        vertical_1
        +
        vertical_2
        +
        vertical_3

    ) / (

        3.0
        *
        horizontal

    )


# =========================================================
# IRIS CENTER
# =========================================================

def iris_center(
    landmarks,
    indexes,
    width,
    height
):

    x = 0.0

    y = 0.0


    for index in indexes:

        x += (
            landmarks[index].x
            *
            width
        )

        y += (
            landmarks[index].y
            *
            height
        )


    count = len(indexes)


    return (
        x / count,
        y / count
    )


# =========================================================
# GAZE
# =========================================================

def calculate_gaze(
    landmarks,
    width,
    height
):

    right_iris = iris_center(
        landmarks,
        RIGHT_IRIS,
        width,
        height
    )


    left_iris = iris_center(
        landmarks,
        LEFT_IRIS,
        width,
        height
    )


    right_left = get_point(
        landmarks[33],
        width,
        height
    )

    right_right = get_point(
        landmarks[133],
        width,
        height
    )


    right_top = get_point(
        landmarks[159],
        width,
        height
    )

    right_bottom = get_point(
        landmarks[145],
        width,
        height
    )


    left_left = get_point(
        landmarks[362],
        width,
        height
    )

    left_right = get_point(
        landmarks[263],
        width,
        height
    )


    left_top = get_point(
        landmarks[386],
        width,
        height
    )

    left_bottom = get_point(
        landmarks[374],
        width,
        height
    )


    right_width = distance(
        right_left,
        right_right
    )

    left_width = distance(
        left_left,
        left_right
    )


    if (
        right_width <= 0
        or
        left_width <= 0
    ):

        return (
            CENTER_H,
            CENTER_V
        )


    right_h = (

        right_iris[0]
        -
        right_left[0]

    ) / right_width


    left_h = (

        left_iris[0]
        -
        left_left[0]

    ) / left_width


    h_ratio = (

        right_h
        +
        left_h

    ) / 2.0


    right_height = distance(
        right_top,
        right_bottom
    )

    left_height = distance(
        left_top,
        left_bottom
    )


    if (
        right_height <= 0
        or
        left_height <= 0
    ):

        return (
            h_ratio,
            CENTER_V
        )


    right_v = (

        right_iris[1]
        -
        right_top[1]

    ) / right_height


    left_v = (

        left_iris[1]
        -
        left_top[1]

    ) / left_height


    v_ratio = (

        right_v
        +
        left_v

    ) / 2.0


    return (
        h_ratio,
        v_ratio
    )


# =========================================================
# GAZE CLASSIFICATION
# =========================================================

def classify_gaze(
    h_ratio,
    v_ratio
):

    if HORIZONTAL_MODE == "REVERSED":

        if h_ratio <= RIGHT_THRESHOLD:

            horizontal = "RIGHT"

        elif h_ratio >= LEFT_THRESHOLD:

            horizontal = "LEFT"

        else:

            horizontal = "CENTER"

    else:

        if h_ratio <= RIGHT_THRESHOLD:

            horizontal = "LEFT"

        elif h_ratio >= LEFT_THRESHOLD:

            horizontal = "RIGHT"

        else:

            horizontal = "CENTER"


    # Corrected calibrated vertical logic

    if VERTICAL_MODE == "REVERSED":

        if v_ratio <= DOWN_THRESHOLD:

            vertical = "DOWN"

        elif v_ratio < UP_THRESHOLD:

            vertical = "UP"

        else:

            vertical = "CENTER"

    else:

        if v_ratio <= DOWN_THRESHOLD:

            vertical = "UP"

        elif v_ratio < UP_THRESHOLD:

            vertical = "DOWN"

        else:

            vertical = "CENTER"


    return (
        horizontal,
        vertical
    )


# =========================================================
# HEAD POSE
# =========================================================

def calculate_head_pose(
    matrix
):

    try:

        r00 = matrix[0][0]

        r10 = matrix[1][0]

        r20 = matrix[2][0]

        r21 = matrix[2][1]

        r22 = matrix[2][2]


        yaw = math.degrees(

            math.atan2(

                -r20,

                math.sqrt(
                    r00 * r00
                    +
                    r10 * r10
                )

            )

        )


        pitch = math.degrees(

            math.atan2(
                r21,
                r22
            )

        )


        roll = math.degrees(

            math.atan2(
                r10,
                r00
            )

        )


        return (
            yaw,
            pitch,
            roll
        )


    except Exception:

        return (
            0.0,
            0.0,
            0.0
        )


# =========================================================
# PHONE BOX DISTANCE
# =========================================================

def point_to_rectangle_distance(
    px,
    py,
    x1,
    y1,
    x2,
    y2
):

    closest_x = max(
        x1,
        min(px, x2)
    )

    closest_y = max(
        y1,
        min(py, y2)
    )


    return math.sqrt(

        (px - closest_x) ** 2
        +
        (py - closest_y) ** 2

    )


def rectangle_diagonal(
    x1,
    y1,
    x2,
    y2
):

    return math.sqrt(

        (x2 - x1) ** 2
        +
        (y2 - y1) ** 2

    )


# =========================================================
# INTELLIGENT ALERT CONTROLLER
# =========================================================

class LiveAlertController:
    """
    Final alert gate for the live system.

    The risk engine may produce a numeric score continuously,
    but an audible/visual warning is allowed only after the
    score crosses the configured threshold and remains there
    for the required persistence time.
    """

    SEVERITY = {
        "NORMAL": 0,
        "WARNING": 1,
        "HIGH RISK": 2,
        "CRITICAL": 3,
    }

    def __init__(self):
        self.state = "NORMAL"
        self.candidate_state = None
        self.candidate_since = None
        self.recovery_since = None

    @staticmethod
    def classify(score):
        if score >= ALERT_CRITICAL_THRESHOLD:
            return "CRITICAL"

        if score >= ALERT_HIGH_RISK_THRESHOLD:
            return "HIGH RISK"

        if score >= ALERT_WARNING_THRESHOLD:
            return "WARNING"

        return "NORMAL"

    @staticmethod
    def required_delay(state):
        if state == "CRITICAL":
            return ALERT_CRITICAL_DELAY

        if state == "HIGH RISK":
            return ALERT_HIGH_RISK_DELAY

        if state == "WARNING":
            return ALERT_WARNING_DELAY

        return 0.0

    def update(self, score, now):
        target = self.classify(score)

        new_alert = False
        recovered = False
        message = "MONITORING"

        # -----------------------------------------------------
        # Already NORMAL and risk is below warning threshold.
        # -----------------------------------------------------
        if target == "NORMAL":
            self.candidate_state = None
            self.candidate_since = None

            if self.state != "NORMAL":
                if self.recovery_since is None:
                    self.recovery_since = now

                if (
                    now - self.recovery_since
                    >= ALERT_RECOVERY_DELAY
                ):
                    self.state = "NORMAL"
                    self.recovery_since = None
                    recovered = True
                    message = "RISK RECOVERED"
            else:
                self.recovery_since = None

            return self.state, new_alert, recovered, message

        # Risk is currently in an alert band, so cancel recovery.
        self.recovery_since = None

        # -----------------------------------------------------
        # First establish a persistent candidate.
        # -----------------------------------------------------
        if target != self.candidate_state:
            self.candidate_state = target
            self.candidate_since = now

            return self.state, new_alert, recovered, message

        # -----------------------------------------------------
        # Candidate has stayed long enough.
        # -----------------------------------------------------
        if self.candidate_since is None:
            self.candidate_since = now

        delay = self.required_delay(target)

        if now - self.candidate_since >= delay:
            previous = self.state

            if self.SEVERITY[target] > self.SEVERITY[previous]:
                new_alert = True
                message = f"{target} ALERT"

            elif self.SEVERITY[target] < self.SEVERITY[previous]:
                message = f"RISK REDUCED TO {target}"

            self.state = target
            self.candidate_state = None
            self.candidate_since = None

        return self.state, new_alert, recovered, message


# =========================================================
# RISK LEVEL DISPLAY
# =========================================================

def display_risk_level(score):
    if score >= ALERT_CRITICAL_THRESHOLD:
        return "CRITICAL"

    if score >= ALERT_HIGH_RISK_THRESHOLD:
        return "HIGH RISK"

    if score >= ALERT_WARNING_THRESHOLD:
        return "WARNING"

    if score >= 25:
        return "MONITORING"

    return "LOW"


# =========================================================
# DASHBOARD INTEGRATION
# (face overlay, live frame for dashboard, live status, user id)
# =========================================================

DG_USER_ID = os.environ.get("DG_USER_ID")          # set by Django
DG_HEADLESS = os.environ.get("DG_HEADLESS") == "1"  # True when started from dashboard

LIVE_FRAME_PATH = PROJECT_ROOT / "storage" / "live_frame.jpg"
LIVE_FRAME_TMP = PROJECT_ROOT / "storage" / "live_frame.tmp.jpg"
LIVE_STATUS_PATH = PROJECT_ROOT / "storage" / "live_status.json"
LIVE_STATUS_TMP = PROJECT_ROOT / "storage" / "live_status.tmp.json"

# MediaPipe face-mesh point numbers that are drawn as dots
FACE_OVAL_DOTS = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
EYE_DOTS = [
    33, 160, 158, 133, 153, 144,
    362, 385, 387, 263, 373, 380,
]
LIP_DOTS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78,
]
NOSE_DOTS = [1, 4, 5, 195, 197]

FACE_DOTS = FACE_OVAL_DOTS + EYE_DOTS + LIP_DOTS + NOSE_DOTS

last_status_time = 0.0


def _risk_color(score):
    # BGR colours: green / amber / red
    if score >= 70:
        return (104, 83, 255)
    if score >= 40:
        return (71, 194, 255)
    return (160, 214, 54)


def draw_face_overlay(frame, landmarks, width, height, risk):
    color = _risk_color(risk)

    xs = [lm.x * width for lm in landmarks]
    ys = [lm.y * height for lm in landmarks]

    pad = 18
    x1 = max(0, int(min(xs)) - pad)
    y1 = max(0, int(min(ys)) - pad)
    x2 = min(width - 1, int(max(xs)) + pad)
    y2 = min(height - 1, int(max(ys)) + pad)

    # corner brackets around the face
    arm = max(18, (x2 - x1) // 5)

    for cx, cy, dx, dy in (
        (x1, y1, 1, 1), (x2, y1, -1, 1),
        (x1, y2, 1, -1), (x2, y2, -1, -1),
    ):
        cv2.line(frame, (cx, cy), (cx + dx * arm, cy), color, 3, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * arm), color, 3, cv2.LINE_AA)


    # label above the face
    label = "FACE DETECTED"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    ty = max(th + 10, y1 - 8)

    cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 14, ty + 4), color, -1)
    cv2.putText(
        frame, label, (x1 + 7, ty - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 2, cv2.LINE_AA
    )


def draw_no_face(frame, width, height):
    cv2.putText(
        frame, "NO FACE DETECTED", (max(10, width // 2 - 130), height // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (104, 83, 255), 2, cv2.LINE_AA
    )


def publish_frame(frame):
    """Save the annotated frame so Django can stream it to the dashboard."""
    try:
        ok, buffer = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75]
        )

        if ok:
            LIVE_FRAME_TMP.write_bytes(buffer.tobytes())
            os.replace(LIVE_FRAME_TMP, LIVE_FRAME_PATH)

    except OSError:
        pass


def write_status(**data):
    """Live numbers for the dashboard (also works as a heartbeat)."""
    data["running"] = data.get("running", True)
    data["updated_at"] = time.time()
    data["pid"] = os.getpid()
    data["user_id"] = int(DG_USER_ID) if DG_USER_ID else None

    try:
        LIVE_STATUS_TMP.write_text(
            json.dumps(data, default=str), encoding="utf-8"
        )
        os.replace(LIVE_STATUS_TMP, LIVE_STATUS_PATH)

    except OSError:
        pass


# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print(
        "ERROR: Camera open nahi ho raha."
    )

    face_detector.close()

    hand_detector.close()

    exit()


# =========================================================
# RISK ENGINE
# =========================================================

risk_engine = RiskEngine()
alert_controller = LiveAlertController()
sound_alert = SoundAlert(enabled=True)

# =========================================================
# SESSION RECORDER
# =========================================================

session_recorder = SessionRecorder(
    db_path="storage/driver_sessions.db",
    sample_interval=1.0
)

session_id = session_recorder.start_session(
    user_id=int(DG_USER_ID) if DG_USER_ID else None
)

session_recorder.record_event(
    event_type="SESSION_STARTED",
    severity="INFO",
    message="Live driver monitoring session started.",
    risk_score=0
)

print(f"Session ID: {session_id}")

# =========================================================
# TEMPORAL VARIABLES
# =========================================================

# ---------------- EYES ----------------

eyes_closed = False

closure_start = None

current_closure = 0.0


# ---------------- PERCLOS ----------------

perclos_samples = deque()


# ---------------- BLINK ----------------

recent_blinks = deque()

blink_total = 0


# ---------------- LONG CLOSURES ----------------

recent_long_closures = deque()

long_closure_total = 0


# ---------------- YAWN ----------------

mouth_open = False

yawn_start = None

yawn_peak_mar = 0.0

recent_yawns = deque()

yawn_total = 0


# ---------------- DROWSINESS ----------------

drowsiness_start = None

drowsiness_active = False

drowsiness_events = 0


# ---------------- GAZE ----------------

previous_gaze = None

gaze_stable_count = 0

stable_gaze = "CENTER"


# ---------------- PHONE ----------------

phone_boxes = []

phone_detection_counter = 0

phone_last_seen = 0.0


# ---------------- PHONE HAND ----------------

phone_near_start = None

phone_contact_start = None


# ---------------- DISTRACTION ----------------

distraction_start = None

distraction_active = False
distraction_events = 0

# ---------------- EVENT TRANSITIONS ----------------

new_drowsiness_event = False
new_distraction_event = False
previous_phone_interaction = False


# ---------------- FPS ----------------

fps_timer = time.time()

fps_frames = 0

fps = 0.0


# =========================================================
# START
# =========================================================

print()

print("=" * 80)

print(
    "LIVE DRIVER INTELLIGENCE PIPELINE"
)

print("=" * 80)

print(
    "ONE CAMERA -> DROWSINESS + ATTENTION + PHONE + FUSION"
)

print()

print(
    "Press Q to quit | M = mute/unmute sound."
)

print(
    f"Session ID: {session_id}"
)

print("=" * 80)


# =========================================================
# MAIN LOOP
# =========================================================
while True:

    # =================================================
    # DJANGO STOP REQUEST
    # =================================================

    if STOP_FLAG.exists():

        print(
            "STOP REQUEST RECEIVED FROM DJANGO"
        )

        break


    ret, frame = cap.read()


    if not ret:

        break


    now = time.time()


    height, width = frame.shape[:2]


    fps_frames += 1


    # =====================================================
    # 1. RGB FRAME
    # =====================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    # =====================================================
    # 2. FACE
    # =====================================================

    face_result = face_detector.detect(
        mp_image
    )


    face_detected = False

    ear = 0.0

    mar = 0.0

    yaw = 0.0

    pitch = 0.0

    roll = 0.0

    gaze_horizontal = "UNKNOWN"

    gaze_vertical = "UNKNOWN"

    gaze_direction = "UNKNOWN"


    if face_result.face_landmarks:

        face_detected = True

        landmarks = (
            face_result.face_landmarks[0]
        )


        # -------------------------------------------------
        # EAR
        # -------------------------------------------------

        right_ear = calculate_ear(

            landmarks,

            RIGHT_EYE,

            width,

            height

        )


        left_ear = calculate_ear(

            landmarks,

            LEFT_EYE,

            width,

            height

        )


        ear = (

            right_ear
            +
            left_ear

        ) / 2.0


        # -------------------------------------------------
        # MAR
        # -------------------------------------------------

        mar = calculate_mar(

            landmarks,

            width,

            height

        )


        # -------------------------------------------------
        # HEAD POSE
        # -------------------------------------------------

        if (
            face_result
            .facial_transformation_matrixes
        ):

            matrix = (

                face_result
                .facial_transformation_matrixes[0]

            )


            yaw, pitch, roll = (
                calculate_head_pose(
                    matrix
                )
            )


        # -------------------------------------------------
        # GAZE
        # -------------------------------------------------

        h_ratio, v_ratio = calculate_gaze(

            landmarks,

            width,

            height

        )


        raw_horizontal, raw_vertical = (
            classify_gaze(
                h_ratio,
                v_ratio
            )
        )


        current_gaze = (
            raw_horizontal,
            raw_vertical
        )


        if current_gaze == previous_gaze:

            gaze_stable_count += 1

        else:

            gaze_stable_count = 0

            previous_gaze = current_gaze


        if (
            gaze_stable_count
            >=
            GAZE_STABLE_FRAMES
        ):

            gaze_horizontal = raw_horizontal

            gaze_vertical = raw_vertical


            if (
                gaze_horizontal == "CENTER"
                and
                gaze_vertical == "CENTER"
            ):

                gaze_direction = "CENTER"

            elif gaze_vertical != "CENTER":

                gaze_direction = gaze_vertical

            else:

                gaze_direction = gaze_horizontal


            stable_gaze = gaze_direction


    # =====================================================
    # 3. EYE TEMPORAL ANALYSIS
    # =====================================================

    eyes_closed_now = (

        face_detected

        and

        ear < EAR_THRESHOLD

    )


    if eyes_closed_now:

        if not eyes_closed:

            eyes_closed = True

            closure_start = now


        current_closure = (
            now -
            closure_start
        )


    else:

        if eyes_closed:

            closure_duration = (
                now -
                closure_start
            )


            if (
                MIN_BLINK_DURATION
                <=
                closure_duration
                <=
                MAX_BLINK_DURATION
            ):

                blink_total += 1

                recent_blinks.append(
                    (
                        now,
                        closure_duration
                    )
                )


            if (
                closure_duration
                >=
                LONG_CLOSURE_THRESHOLD
            ):

                long_closure_total += 1

                recent_long_closures.append(
                    now
                )


        eyes_closed = False

        closure_start = None

        current_closure = 0.0


    # =====================================================
    # 4. PERCLOS
    # =====================================================

    perclos_samples.append(

        (
            now,
            eyes_closed_now
        )

    )


    perclos_cutoff = (
        now -
        PERCLOS_WINDOW
    )


    while (
        perclos_samples
        and
        perclos_samples[0][0]
        <
        perclos_cutoff
    ):

        perclos_samples.popleft()


    if perclos_samples:

        observed_time = (

            perclos_samples[-1][0]
            -
            perclos_samples[0][0]

        )

    else:

        observed_time = 0.0


    if observed_time >= PERCLOS_WARMUP:

        closed_samples = sum(

            1

            for _, closed
            in perclos_samples

            if closed

        )


        total_samples = len(
            perclos_samples
        )


        perclos = (

            closed_samples
            /
            total_samples

        ) * 100.0


        perclos_ready = True

    else:

        perclos = 0.0

        perclos_ready = False


    # =====================================================
    # 5. BLINK WINDOW
    # =====================================================

    blink_cutoff = (
        now -
        BLINK_WINDOW
    )


    while (
        recent_blinks
        and
        recent_blinks[0][0]
        <
        blink_cutoff
    ):

        recent_blinks.popleft()


    blink_rate = (

        len(recent_blinks)
        /
        1.0

    )


    # =====================================================
    # 6. RECENT LONG CLOSURES
    # =====================================================

    closure_cutoff = (
        now -
        RECENT_CLOSURE_WINDOW
    )


    while (
        recent_long_closures
        and
        recent_long_closures[0]
        <
        closure_cutoff
    ):

        recent_long_closures.popleft()


    recent_closure_count = len(
        recent_long_closures
    )


    # =====================================================
    # 7. YAWN TEMPORAL
    # =====================================================

    mouth_open_now = (
        mar >= MOUTH_OPEN_THRESHOLD
    )


    if mouth_open_now:

        if not mouth_open:

            mouth_open = True

            yawn_start = now

            yawn_peak_mar = mar

        else:

            yawn_peak_mar = max(
                yawn_peak_mar,
                mar
            )


    else:

        if mouth_open:

            duration = (
                now -
                yawn_start
            )


            if (
                duration >= YAWN_MIN_DURATION
                and
                yawn_peak_mar >= YAWN_THRESHOLD
            ):

                yawn_total += 1

                recent_yawns.append(

                    (
                        now,
                        duration,
                        yawn_peak_mar
                    )

                )


        mouth_open = False

        yawn_start = None

        yawn_peak_mar = 0.0


    yawn_cutoff = (
        now -
        YAWN_WINDOW
    )


    while (
        recent_yawns
        and
        recent_yawns[0][0]
        <
        yawn_cutoff
    ):

        recent_yawns.popleft()


    recent_yawn_count = len(
        recent_yawns
    )


    yawn_rate = (
        recent_yawn_count
        /
        5.0
    )


    # =====================================================
    # 8. DROWSINESS EVIDENCE
    # =====================================================

    # -----------------------------------------------------
    # IMPORTANT: one ~2 second eye closure is NOT enough.
    # It is treated as a single closure candidate only.
    # -----------------------------------------------------

    prolonged_closure = (
        current_closure >= LONG_CLOSURE_THRESHOLD
    )

    single_closure_drowsy = (
        current_closure >= SINGLE_CLOSURE_DROWSY_TIME
    )

    single_closure_strong = (
        current_closure >= SINGLE_CLOSURE_STRONG_TIME
    )

    perclos_possible = (
        perclos_ready
        and
        perclos >= PERCLOS_POSSIBLE
    )

    perclos_drowsy = (
        perclos_ready
        and
        perclos >= PERCLOS_DROWSY
    )

    perclos_strong = (
        perclos_ready
        and
        perclos >= PERCLOS_STRONG
    )

    closure_pattern = (
        recent_closure_count >= MIN_REPEATED_CLOSURES
    )

    strong_closure_pattern = (
        recent_closure_count >= STRONG_REPEATED_CLOSURES
    )

    yawn_pattern = (
        recent_yawn_count >= MIN_REPEATED_YAWNS
    )

    # -----------------------------------------------------
    # Strong evidence
    # -----------------------------------------------------

    strong_drowsiness = (
        single_closure_strong
        or
        perclos_strong
        or
        strong_closure_pattern
        or
        (
            perclos_drowsy
            and
            closure_pattern
        )
        or
        (
            perclos_drowsy
            and
            yawn_pattern
        )
    )

    # -----------------------------------------------------
    # Moderate evidence
    # -----------------------------------------------------

    moderate_drowsiness = (
        single_closure_drowsy
        or
        perclos_drowsy
        or
        (
            perclos_possible
            and
            closure_pattern
        )
        or
        (
            perclos_possible
            and
            yawn_pattern
        )
        or
        closure_pattern
    )

    # -----------------------------------------------------
    # Weak evidence
    # -----------------------------------------------------
    # One closure or one yawn alone does not produce even
    # possible drowsiness. We want repeated evidence.

    weak_drowsiness = (
        perclos_possible
        or
        closure_pattern
        or
        yawn_pattern
    )

    if (
        strong_drowsiness
        or
        moderate_drowsiness
    ):

        if drowsiness_start is None:
            drowsiness_start = now

        drowsiness_duration = (
            now - drowsiness_start
        )

    else:

        drowsiness_start = None
        drowsiness_duration = 0.0

    if (
        strong_drowsiness
        and
        drowsiness_duration >= STRONG_DROWSINESS_TIME
    ):

        drowsiness_state = "STRONG DROWSINESS"

    elif (
        moderate_drowsiness
        and
        drowsiness_duration >= DROWSINESS_TIME
    ):

        drowsiness_state = "DROWSINESS"

    elif weak_drowsiness:

        drowsiness_state = "POSSIBLE DROWSINESS"

    else:

        drowsiness_state = "NORMAL"


    # =====================================================
    # 9. HAND DETECTION
    # =====================================================

    hand_result = hand_detector.detect(
        mp_image
    )


    hand_points = []


    for hand_landmarks in (
        hand_result.hand_landmarks
    ):

        # Index finger tip
        index_tip = get_point(

            hand_landmarks[8],

            width,

            height

        )


        # Thumb tip
        thumb_tip = get_point(

            hand_landmarks[4],

            width,

            height

        )


        hand_points.append(
            index_tip
        )

        hand_points.append(
            thumb_tip
        )


    # =====================================================
    # 10. PHONE DETECTION
    # =====================================================

    phone_detection_counter += 1


    if (

        phone_detection_counter
        >=
        PHONE_DETECTION_INTERVAL

    ):

        phone_detection_counter = 0


        results = phone_model.predict(

            source=frame,

            conf=PHONE_CONFIDENCE,

            imgsz=YOLO_IMAGE_SIZE,

            verbose=False

        )


        new_phone_boxes = []


        for result in results:

            for box in result.boxes:

                class_id = int(
                    box.cls[0]
                )


                confidence = float(
                    box.conf[0]
                )


                class_name = (
                    result.names[
                        class_id
                    ]
                )


                if (
                    class_name.lower()
                    ==
                    "cell phone"
                ):

                    x1, y1, x2, y2 = map(

                        int,

                        box.xyxy[0]

                    )


                    new_phone_boxes.append(

                        (
                            x1,
                            y1,
                            x2,
                            y2,
                            confidence

                        )

                    )


        if new_phone_boxes:

            phone_boxes = (
                new_phone_boxes
            )

            phone_last_seen = now


    # -----------------------------------------------------
    # Don't keep stale phone forever
    # -----------------------------------------------------

    if (
        now -
        phone_last_seen
        >
        1.0
    ):

        phone_boxes = []


    phone_present = (
        len(phone_boxes) > 0
    )


    # =====================================================
    # 11. HAND-PHONE RELATION
    # =====================================================

    hand_near_phone = False

    hand_on_phone = False

    nearest_distance = None


    if (
        phone_boxes
        and
        hand_points
    ):

        for phone in phone_boxes:

            x1, y1, x2, y2, confidence = (
                phone
            )


            diagonal = rectangle_diagonal(

                x1,
                y1,
                x2,
                y2

            )


            if diagonal <= 0:

                continue


            for px, py in hand_points:

                distance_value = (
                    point_to_rectangle_distance(

                        px,
                        py,

                        x1,
                        y1,
                        x2,
                        y2

                    )
                )


                normalized = (

                    distance_value
                    /
                    diagonal

                )


                if (
                    nearest_distance is None
                    or
                    normalized
                    <
                    nearest_distance
                ):

                    nearest_distance = normalized


                if (

                    x1 <= px <= x2

                    and

                    y1 <= py <= y2

                ):

                    hand_on_phone = True


    if (

        nearest_distance is not None

        and

        nearest_distance
        <=
        PHONE_NEAR_THRESHOLD

    ):

        hand_near_phone = True


    # =====================================================
    # 12. PHONE TEMPORAL
    # =====================================================

    if hand_on_phone:

        if phone_contact_start is None:

            phone_contact_start = now


        phone_contact_duration = (

            now -
            phone_contact_start

        )

    else:

        phone_contact_start = None

        phone_contact_duration = 0.0


    phone_interaction = (

        hand_on_phone

        and

        phone_contact_duration
        >=
        PHONE_CONTACT_THRESHOLD

    )


    # =====================================================
    # 13. ATTENTION
    # =====================================================

    head_away = (

        abs(yaw)
        >=
        HEAD_YAW_THRESHOLD

        or

        abs(pitch)
        >=
        HEAD_PITCH_THRESHOLD

    )


    gaze_away = (

        gaze_direction
        not in
        [
            "CENTER",
            "UNKNOWN"
        ]

    )


    # =====================================================
    # 14. DISTRACTION EVIDENCE
    # =====================================================

    # Phone alone is NOT distraction.

    phone_attention_evidence = (

        phone_interaction

        and

        (
            head_away
            or
            gaze_away
        )

    )


    general_attention_evidence = (

        head_away

        and

        gaze_away

    )


    strong_distraction = (

        phone_attention_evidence

        or

        general_attention_evidence

    )


    weak_distraction = (

        head_away

        or

        gaze_away

    )


    # =====================================================
    # 15. DISTRACTION TEMPORAL
    # =====================================================

    if strong_distraction:

        if distraction_start is None:

            distraction_start = now


        distraction_duration = (

            now -
            distraction_start

        )

    else:

        distraction_start = None

        distraction_duration = 0.0


    if (

        strong_distraction

        and

        distraction_duration
        >=
        DISTRACTION_THRESHOLD

    ):

        distraction_state = (
            "SUSTAINED DISTRACTION"
        )

    elif (

        weak_distraction

        and

        distraction_duration
        >=
        0.5

    ):

        distraction_state = (
            "POSSIBLE DISTRACTION"
        )

    elif phone_interaction:

        distraction_state = (
            "PHONE INTERACTION"
        )

    elif hand_near_phone:

        distraction_state = (
            "HAND NEAR PHONE"
        )

    elif phone_present:

        distraction_state = (
            "PHONE PRESENT"
        )

    else:

        distraction_state = "NORMAL"


    # =====================================================
    # 16. EVENT COUNTERS
    # =====================================================

    new_drowsiness_event = False

    if (

        drowsiness_state
        in
        [
            "DROWSINESS",
            "STRONG DROWSINESS"
        ]

        and

        not drowsiness_active

    ):

        drowsiness_active = True

        drowsiness_events += 1
        new_drowsiness_event = True

    elif drowsiness_state == "NORMAL":

        drowsiness_active = False


    if (

        distraction_state
        ==
        "SUSTAINED DISTRACTION"

        and

        not distraction_active

    ):

        distraction_active = True

        distraction_events += 1


    elif distraction_state == "NORMAL":

        distraction_active = False


    # =====================================================
    # 17. FEATURE FUSION
    # =====================================================

    drowsy_active = (

        drowsiness_state
        in
        [
            "DROWSINESS",
            "STRONG DROWSINESS"
        ]

    )


    distracted_active = (

        distraction_state
        ==
        "SUSTAINED DISTRACTION"

    )


    attention_away = (

        head_away
        or
        gaze_away

    )


    # -----------------------------------------------------
    # Unified driver state
    # -----------------------------------------------------

    if (
        drowsy_active
        and
        distracted_active
    ):

        driver_state = (
            "DROWSY + DISTRACTED"
        )


    elif drowsy_active:

        driver_state = "DROWSY"


    elif distracted_active:

        driver_state = "DISTRACTED"


    elif phone_interaction:

        driver_state = (
            "PHONE INTERACTION"
        )


    elif (
        drowsiness_state
        ==
        "POSSIBLE DROWSINESS"
    ):

        driver_state = (
            "POSSIBLE DROWSINESS"
        )


    elif (
        distraction_state
        ==
        "POSSIBLE DISTRACTION"
    ):

        driver_state = (
            "POSSIBLE DISTRACTION"
        )


    elif attention_away:

        driver_state = (
            "ATTENTION AWAY"
        )


    elif phone_present:

        driver_state = (
            "PHONE PRESENT"
        )


    else:

        driver_state = "NORMAL"


    # =====================================================
    # 18. RISK ENGINE
    # =====================================================

    risk_features = RiskFeatures(
        drowsiness_state=drowsiness_state,
        perclos=perclos if perclos_ready else 0.0,
        recent_long_closures=recent_closure_count,
        recent_yawns=recent_yawn_count,

        head_away=head_away,
        gaze_away=gaze_away,

        phone_present=phone_present,
        phone_interaction=phone_interaction,
        phone_contact_duration=phone_contact_duration,

        distraction_state=distraction_state,
        distraction_duration=distraction_duration,
    )

    risk_result = risk_engine.calculate(
        risk_features
    )

    risk_score = risk_result.score
    risk_level = risk_result.level
    risk_reasons = risk_result.reasons



          # =====================================================
    # 18.5 INTELLIGENT ALERT GATE
    # =====================================================

    # The numeric risk engine can report small fluctuations.
    # The final alert gate intentionally ignores scores below 45.
    # This prevents a single short closure from causing a warning.

    risk_level = display_risk_level(risk_score)

    (
        alert_state,
        new_alert,
        alert_recovered,
        alert_message
    ) = alert_controller.update(
        risk_score,
        now
    )

    # =====================================================
    # 18.6 SOUND ALERT
    # =====================================================

    sound_event = sound_alert.update(
        alert_state=alert_state,
        new_alert=new_alert,
        alert_recovered=alert_recovered,
        now=now,
    )

    # =====================================================
    # 18.7 SESSION RECORDING
    # =====================================================

    session_recorder.record_sample(
        risk_score=risk_score,
        risk_level=risk_level,
        driver_state=driver_state,
        drowsiness_state=drowsiness_state,
        distraction_state=distraction_state,
        ear=ear,
        perclos=perclos if perclos_ready else 0.0,
        mar=mar,
        blink_rate=blink_rate,
        yawns_5min=recent_yawn_count,
        head_yaw=yaw,
        head_pitch=pitch,
        gaze_direction=gaze_direction,
        phone_present=phone_present,
        phone_interaction=phone_interaction,
    )

    if new_drowsiness_event:
        session_recorder.record_event(
            event_type="DROWSINESS",
            severity="HIGH",
            message=f"Drowsiness event detected: {drowsiness_state}",
            risk_score=risk_score
        )

    if new_distraction_event:
        session_recorder.record_event(
            event_type="DISTRACTION",
            severity="HIGH",
            message="Sustained distraction detected.",
            risk_score=risk_score
        )

    if phone_interaction and not previous_phone_interaction:
        session_recorder.record_event(
            event_type="PHONE_INTERACTION",
            severity="HIGH",
            message="Sustained hand-phone interaction detected.",
            risk_score=risk_score
        )

    if new_alert:
        session_recorder.record_event(
            event_type=alert_state,
            severity=alert_state,
            message=alert_message,
            risk_score=risk_score
        )

    if alert_recovered:
        session_recorder.record_event(
            event_type="RECOVERED",
            severity="INFO",
            message="Driver risk recovered below alert threshold.",
            risk_score=risk_score
        )

    previous_phone_interaction = phone_interaction

    # =====================================================
    # 19. FPS
    # =====================================================

    elapsed = (
        now -
        fps_timer
    )


    if elapsed >= 1.0:

        fps = (
            fps_frames
            /
            elapsed
        )

        fps_frames = 0

        fps_timer = now


    # =====================================================
    # 20. DRAW PHONE BOXES
    # =====================================================

    for phone in phone_boxes:

        x1, y1, x2, y2, confidence = (
            phone
        )


        cv2.rectangle(

            frame,

            (x1, y1),

            (x2, y2),

            (0, 0, 255),

            2

        )


        cv2.putText(

            frame,

            f"PHONE {confidence:.2f}",

            (
                x1,
                max(
                    y1 - 10,
                    20
                )
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (0, 0, 255),

            2

        )
    # clean copy for the dashboard (no text, phone boxes included)
    dashboard_frame = frame.copy()

    # =====================================================
    # 21. DISPLAY
    # =====================================================

    cv2.putText(

        frame,

        f"DRIVER: {driver_state}",

        (20, 30),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Drowsiness: {drowsiness_state}",

        (20, 60),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.52,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Distraction: {distraction_state}",

        (20, 88),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.52,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"EAR: {ear:.3f}",

        (20, 118),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"PERCLOS: "
        f"{perclos:.1f}%"
        if perclos_ready
        else
        "PERCLOS: WARMUP",

        (20, 145),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"MAR: {mar:.3f}",

        (20, 172),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Blink/min: {blink_rate:.1f}",

        (20, 199),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Yawns/5min: {len(recent_yawns)}",

        (20, 226),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Head: "
        f"Y {yaw:.1f} "
        f"P {pitch:.1f}",

        (20, 253),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Gaze: {gaze_direction}",

        (20, 280),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Phone: "
        f"{'YES' if phone_present else 'NO'}",

        (20, 307),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Hand Phone: "
        f"{'YES' if phone_interaction else 'NO'}",

        (20, 334),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"FPS: {fps:.1f}",

        (20, 361),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Drowsy Events: "
        f"{drowsiness_events}",

        (20, 388),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Distraction Events: "
        f"{distraction_events}",

        (20, 415),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    # -----------------------------------------------------
    # RISK SCORE
    # -----------------------------------------------------

    cv2.putText(

        frame,

        f"Safety Risk: {risk_score}/100",

        (20, 442),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Risk Level: {risk_level}",

        (20, 469),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.50,

        (0, 255, 255),

        2

    )


    # -----------------------------------------------------
    # ALERT STATUS + SOUND
    # -----------------------------------------------------

    if alert_state == "CRITICAL":
        alert_color = (0, 0, 255)

    elif alert_state == "HIGH RISK":
        alert_color = (0, 165, 255)

    elif alert_state == "WARNING":
        alert_color = (0, 255, 255)

    else:
        alert_color = (255, 255, 255)

    cv2.putText(
        frame,
        f"Alert State: {alert_state}",
        (width - 320, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        alert_color,
        2
    )

    # Sound status
    sound_status = (
        "MUTED"
        if sound_alert.muted
        else "ON"
    )

    cv2.putText(
        frame,
        f"Sound: {sound_status}",
        (width - 320, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        2
    )

    if new_alert:

        cv2.putText(
            frame,
            "NEW ALERT!",
            (width - 320, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2
        )

    elif alert_recovered:

        cv2.putText(
            frame,
            "RECOVERED",
            (width - 320, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "MONITORING",
            (width - 320, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            2
        )

    cv2.putText(
        frame,
        f"Sound Event: {sound_event}",
        (width - 320, 124),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "Alert >=45 | High >=65 | Critical >=85",
        (width - 320, 148),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (180, 180, 180),
        1
    )

    # -----------------------------------------------------
    # MOST IMPORTANT RISK REASON
    # -----------------------------------------------------

    if risk_reasons:

        cv2.putText(
            frame,
            f"Reason: {risk_reasons[0]}",
            (20, 496),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            2
        )


    # -----------------------------------------------------
    # PHONE SAFETY NOTE
    # -----------------------------------------------------

    cv2.putText(
        frame,
        "PHONE PRESENT != DISTRACTION",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        2
    )

    # =====================================================
    # 22. FACE OVERLAY + SEND TO DASHBOARD
    # =====================================================

    if face_detected:
        draw_face_overlay(dashboard_frame, landmarks, width, height, risk_score)
    else:
        draw_no_face(dashboard_frame, width, height)

    publish_frame(dashboard_frame)

    if now - last_status_time >= 0.25:

        last_status_time = now

        write_status(
            session_id=session_id,
            face_detected=face_detected,
            fps=round(float(fps), 1),
            risk_score=int(risk_score),
            risk_level=str(risk_level),
            driver_state=str(driver_state),
            drowsiness_state=str(drowsiness_state),
            distraction_state=str(distraction_state),
            alert_state=str(alert_state),
            ear=round(float(ear), 3),
            perclos=round(float(perclos if perclos_ready else 0.0), 1),
            mar=round(float(mar), 3),
            blink_rate=round(float(blink_rate), 1),
            yawns_5min=int(recent_yawn_count),
            head_yaw=round(float(yaw), 1),
            head_pitch=round(float(pitch), 1),
            gaze_direction=str(gaze_direction),
            phone_present=bool(phone_present),
            phone_interaction=bool(phone_interaction),
        )

    # =====================================================
    # 23. LOCAL WINDOW (only when run from VS Code)
    # =====================================================

    if not DG_HEADLESS:
        if face_detected:
            draw_face_overlay(frame, landmarks, width, height, risk_score)
        else:
            draw_no_face(frame, width, height)
            
        cv2.imshow(
            "Driver Drowsiness - Live Fusion Engine",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        # Q = quit
        if key == ord("q"):
            break

        # M = mute / unmute sound
        if key == ord("m"):
            sound_alert.toggle_mute()


# =========================================================
# CLEANUP
# =========================================================

session_recorder.end_session(
    final_risk=risk_score,
    final_state=driver_state
)

session_recorder.close()

write_status(running=False, session_id=session_id)

cap.release()

face_detector.close()

hand_detector.close()

cv2.destroyAllWindows()


print()

print("=" * 80)

print(
    "LIVE FUSION ENGINE STOPPED"
)

print(
    f"Drowsiness Events : "
    f"{drowsiness_events}"
)

print(
    f"Distraction Events: "
    f"{distraction_events}"
)

print(
    f"Total Blinks      : "
    f"{blink_total}"
)

print(
    f"Total Yawns       : "
    f"{yawn_total}"
)

print("=" * 80)
