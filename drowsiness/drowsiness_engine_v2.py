import cv2
import math
import time
import json
from collections import deque
import mediapipe as mp


# =========================================================
# DROWSINESS INTELLIGENCE ENGINE V2
# =========================================================
#
# Improvements:
# 1. Recent-event windows
# 2. PERCLOS warm-up
# 3. Recent long-closure evidence
# 4. Recent yawn evidence
# 5. Blink rate
# 6. Evidence recovery
# 7. Old events don't permanently cause drowsiness
# =========================================================


# =========================================================
# CONFIG
# =========================================================

FACE_MODEL_PATH = "models/face_landmarker.task"
MAR_CONFIG_PATH = "mouth/mar_calibration_config.json"

PERCLOS_WINDOW = 60.0
PERCLOS_WARMUP = 30.0

RECENT_CLOSURE_WINDOW = 60.0
YAWN_WINDOW = 300.0
BLINK_WINDOW = 60.0

LONG_CLOSURE_THRESHOLD = 1.5

MIN_BLINK_DURATION = 0.08
MAX_BLINK_DURATION = 0.8

YAWN_MIN_DURATION = 1.5

POSSIBLE_TIME = 1.0
DROWSINESS_TIME = 2.0
STRONG_TIME = 3.0

PERCLOS_POSSIBLE = 15.0
PERCLOS_DROWSY = 25.0
PERCLOS_STRONG = 35.0


# =========================================================
# EAR CALIBRATION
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


# =========================================================
# MAR CALIBRATION
# =========================================================

try:

    with open(MAR_CONFIG_PATH, "r") as file:
        mar_config = json.load(file)

    MOUTH_OPEN_THRESHOLD = mar_config.get(
        "mouth_open_threshold",
        0.251
    )

    YAWN_THRESHOLD = mar_config.get(
        "yawn_threshold",
        0.307
    )

except Exception:

    MOUTH_OPEN_THRESHOLD = 0.251
    YAWN_THRESHOLD = 0.307


# =========================================================
# MEDIAPIPE
# =========================================================

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode

FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions


face_options = FaceLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=FACE_MODEL_PATH
    ),

    running_mode=RunningMode.IMAGE,

    num_faces=1,

    min_face_detection_confidence=0.5,

    min_face_presence_confidence=0.5,

    min_tracking_confidence=0.5
)


face_detector = FaceLandmarker.create_from_options(
    face_options
)


# =========================================================
# LANDMARKS
# =========================================================

RIGHT_EYE = [
    33, 160, 158, 133, 153, 144
]

LEFT_EYE = [
    362, 385, 387, 263, 373, 380
]


# =========================================================
# FUNCTIONS
# =========================================================

def distance(p1, p2):

    return math.sqrt(
        (p2[0] - p1[0]) ** 2 +
        (p2[1] - p1[1]) ** 2
    )


def point(landmark, width, height):

    return (
        landmark.x * width,
        landmark.y * height
    )


def calculate_ear(
    landmarks,
    indexes,
    width,
    height
):

    points = [
        point(
            landmarks[i],
            width,
            height
        )
        for i in indexes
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
        vertical_1 + vertical_2
    ) / (
        2.0 * horizontal
    )


def calculate_mar(
    landmarks,
    width,
    height
):

    p13 = point(landmarks[13], width, height)
    p14 = point(landmarks[14], width, height)

    p82 = point(landmarks[82], width, height)
    p87 = point(landmarks[87], width, height)

    p312 = point(landmarks[312], width, height)
    p317 = point(landmarks[317], width, height)

    p61 = point(landmarks[61], width, height)
    p291 = point(landmarks[291], width, height)

    v1 = distance(p13, p14)
    v2 = distance(p82, p87)
    v3 = distance(p312, p317)

    horizontal = distance(p61, p291)

    if horizontal <= 0:
        return 0.0

    return (
        v1 + v2 + v3
    ) / (
        3.0 * horizontal
    )


# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Camera open nahi ho raha.")
    face_detector.close()
    exit()


# =========================================================
# TEMPORAL STORAGE
# =========================================================

# PERCLOS:
# (timestamp, closed)
perclos_samples = deque()


# Recent long closures:
# timestamp
recent_long_closures = deque()


# Recent yawn events:
# (timestamp, duration, peak_mar)
recent_yawns = deque()


# Recent blink events:
# (timestamp, duration)
recent_blinks = deque()


# =========================================================
# CURRENT STATES
# =========================================================

eyes_closed = False
closure_start = None
current_closure = 0.0

mouth_open = False
yawn_start = None
yawn_peak_mar = 0.0

blink_count_total = 0
long_closure_total = 0
yawn_count_total = 0

drowsiness_start = None
drowsiness_active = False
drowsiness_events = 0


# =========================================================
# START
# =========================================================

print()
print("=" * 70)
print("DROWSINESS INTELLIGENCE ENGINE V2")
print("=" * 70)
print(f"Baseline EAR      : {BASELINE_EAR:.3f}")
print(f"EAR Threshold     : {EAR_THRESHOLD:.3f}")
print(f"Mouth Threshold   : {MOUTH_OPEN_THRESHOLD:.3f}")
print(f"Yawn Threshold    : {YAWN_THRESHOLD:.3f}")
print(f"PERCLOS Window    : {PERCLOS_WINDOW:.0f}s")
print()
print("Recent evidence based system.")
print("Press Q to quit.")
print("=" * 70)


# =========================================================
# MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    now = time.time()

    height, width = frame.shape[:2]

    # -----------------------------------------------------
    # FACE
    # -----------------------------------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = face_detector.detect(
        mp_image
    )


    # -----------------------------------------------------
    # DEFAULTS
    # -----------------------------------------------------

    face_detected = False

    ear = 0.0
    mar = 0.0


    # =====================================================
    # FACE PROCESSING
    # =====================================================

    if result.face_landmarks:

        face_detected = True

        landmarks = result.face_landmarks[0]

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
            right_ear +
            left_ear
        ) / 2.0


        mar = calculate_mar(
            landmarks,
            width,
            height
        )


    # =====================================================
    # EYE CLOSURE
    # =====================================================

    eye_closed_now = (
        face_detected
        and
        ear < EAR_THRESHOLD
    )


    if eye_closed_now:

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


            # ---------------------------------------------
            # Blink
            # ---------------------------------------------

            if (
                MIN_BLINK_DURATION
                <=
                closure_duration
                <=
                MAX_BLINK_DURATION
            ):

                blink_count_total += 1

                recent_blinks.append(
                    (
                        now,
                        closure_duration
                    )
                )


            # ---------------------------------------------
            # Long closure
            # ---------------------------------------------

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
    # PERCLOS
    # =====================================================

    perclos_samples.append(
        (
            now,
            eye_closed_now
        )
    )


    cutoff = (
        now -
        PERCLOS_WINDOW
    )


    while (
        perclos_samples
        and
        perclos_samples[0][0] < cutoff
    ):

        perclos_samples.popleft()


    # Observed time
    if perclos_samples:

        observed_time = (
            perclos_samples[-1][0]
            -
            perclos_samples[0][0]
        )

    else:

        observed_time = 0.0


    if (
        observed_time >= PERCLOS_WARMUP
    ):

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
            closed_samples /
            total_samples
        ) * 100.0

        perclos_ready = True

    else:

        perclos = 0.0
        perclos_ready = False


    # =====================================================
    # YAWN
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

                yawn_count_total += 1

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


    # =====================================================
    # REMOVE OLD EVENTS
    # =====================================================

    closure_cutoff = (
        now -
        RECENT_CLOSURE_WINDOW
    )

    while (
        recent_long_closures
        and
        recent_long_closures[0]
        < closure_cutoff
    ):

        recent_long_closures.popleft()


    yawn_cutoff = (
        now -
        YAWN_WINDOW
    )

    while (
        recent_yawns
        and
        recent_yawns[0][0]
        < yawn_cutoff
    ):

        recent_yawns.popleft()


    blink_cutoff = (
        now -
        BLINK_WINDOW
    )

    while (
        recent_blinks
        and
        recent_blinks[0][0]
        < blink_cutoff
    ):

        recent_blinks.popleft()


    # =====================================================
    # RECENT METRICS
    # =====================================================

    recent_long_closures_count = len(
        recent_long_closures
    )

    recent_yawn_count = len(
        recent_yawns
    )

    recent_blink_count = len(
        recent_blinks
    )


    blink_rate = (
        recent_blink_count
        /
        (BLINK_WINDOW / 60.0)
    )


    yawn_rate = (
        recent_yawn_count
        /
        (YAWN_WINDOW / 60.0)
    )


    # =====================================================
    # EVIDENCE
    # =====================================================

    # -----------------------------------------------------
    # Strong immediate evidence
    # -----------------------------------------------------

    prolonged_closure = (
        current_closure
        >=
        LONG_CLOSURE_THRESHOLD
    )


    # -----------------------------------------------------
    # PERCLOS evidence
    # -----------------------------------------------------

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


    # -----------------------------------------------------
    # Recent closure evidence
    # -----------------------------------------------------

    closure_pattern = (
        recent_long_closures_count >= 2
    )


    # -----------------------------------------------------
    # Recent yawn evidence
    #
    # One yawn alone is weak.
    # Multiple recent yawns are stronger.
    # -----------------------------------------------------

    yawn_pattern = (
        recent_yawn_count >= 2
    )


    # =====================================================
    # EVIDENCE LEVEL
    # =====================================================

    strong_evidence = (

        prolonged_closure

        or

        perclos_strong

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


    moderate_evidence = (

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


    weak_evidence = (

        perclos_possible

        or

        recent_long_closures_count >= 1

        or

        recent_yawn_count >= 1
    )


    # =====================================================
    # TEMPORAL EVIDENCE
    # =====================================================

    if (
        strong_evidence
        or
        moderate_evidence
    ):

        if drowsiness_start is None:

            drowsiness_start = now


        evidence_duration = (
            now -
            drowsiness_start
        )

    else:

        drowsiness_start = None

        evidence_duration = 0.0


    # =====================================================
    # FINAL STATE
    # =====================================================

    if (
        strong_evidence
        and
        evidence_duration >= STRONG_TIME
    ):

        state = "STRONG DROWSINESS"


    elif (
        moderate_evidence
        and
        evidence_duration >= DROWSINESS_TIME
    ):

        state = "DROWSINESS"


    elif (
        weak_evidence
        and
        evidence_duration >= POSSIBLE_TIME
    ):

        state = "POSSIBLE DROWSINESS"


    else:

        state = "NORMAL"


    # =====================================================
    # EVENT COUNT
    # =====================================================

    is_drowsy_event = (
        state in [
            "DROWSINESS",
            "STRONG DROWSINESS"
        ]
    )


    if (
        is_drowsy_event
        and
        not drowsiness_active
    ):

        drowsiness_active = True

        drowsiness_events += 1

        print()
        print(
            f"!!! DROWSINESS EVENT "
            f"#{drowsiness_events} !!!"
        )

        print(
            f"EAR: {ear:.3f}"
        )

        print(
            f"PERCLOS: {perclos:.2f}%"
        )

        print(
            f"Recent Closures: "
            f"{recent_long_closures_count}"
        )

        print(
            f"Recent Yawns: "
            f"{recent_yawn_count}"
        )


    elif not is_drowsy_event:

        drowsiness_active = False


    # =====================================================
    # DISPLAY
    # =====================================================

    cv2.putText(
        frame,
        f"STATE: {state}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"EAR: {ear:.3f}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Threshold: {EAR_THRESHOLD:.3f}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Eyes: "
        f"{'CLOSED' if eye_closed_now else 'OPEN'}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Closure: {current_closure:.2f}s",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Blink Rate: {blink_rate:.2f}/min",
        (20, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Recent Closures: "
        f"{recent_long_closures_count}",
        (20, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    if perclos_ready:

        perclos_text = (
            f"PERCLOS 60s: "
            f"{perclos:.2f}%"
        )

    else:

        perclos_text = (
            f"PERCLOS: WARMUP "
            f"{observed_time:.0f}s/"
            f"{PERCLOS_WARMUP:.0f}s"
        )


    cv2.putText(
        frame,
        perclos_text,
        (20, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"MAR: {mar:.3f}",
        (20, 270),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Recent Yawns: "
        f"{recent_yawn_count}",
        (20, 300),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Yawn Rate: "
        f"{yawn_rate:.2f}/min",
        (20, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Evidence: "
        f"{evidence_duration:.2f}s",
        (20, 360),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Events: {drowsiness_events}",
        (20, 390),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        "RECENT EVIDENCE BASED",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2
    )


    # =====================================================
    # SHOW
    # =====================================================

    cv2.imshow(
        "Driver Drowsiness - Intelligence Engine V2",
        frame
    )


    if (
        cv2.waitKey(1)
        &
        0xFF
    ) == ord("q"):

        break


# =========================================================
# CLEANUP
# =========================================================

cap.release()

face_detector.close()

cv2.destroyAllWindows()


print()
print("=" * 70)
print("Drowsiness Intelligence V2 stopped.")
print(
    f"Total Drowsiness Events: "
    f"{drowsiness_events}"
)
print("=" * 70)