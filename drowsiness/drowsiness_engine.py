import cv2
import math
import time
import json
from collections import deque

import mediapipe as mp


# =========================================================
# DROWSINESS INTELLIGENCE ENGINE
# =========================================================
#
# Combines:
#
#   EAR
#   Eye closure duration
#   Blink detection
#   PERCLOS (60 sec)
#   MAR
#   Yawn detection
#   Yawn frequency
#   Temporal evidence
#
# IMPORTANT:
#
# One signal alone does NOT mean drowsiness.
#
# Example:
# Yawn alone          != Drowsiness
# Low EAR for 1 frame != Drowsiness
# One blink           != Drowsiness
#
# Multiple + sustained evidence
# -> Drowsiness state
# =========================================================


# =========================================================
# 1. PATHS
# =========================================================

FACE_MODEL_PATH = "models/face_landmarker.task"

EAR_CONFIG_PATH = "eyes/calibration_config.py"

MAR_CONFIG_PATH = "mouth/mar_calibration_config.json"


# =========================================================
# 2. SETTINGS
# =========================================================

# ---------------------------------------------------------
# PERCLOS
# ---------------------------------------------------------

PERCLOS_WINDOW = 60.0


# ---------------------------------------------------------
# Eye closure
# ---------------------------------------------------------

LONG_CLOSURE_THRESHOLD = 1.5


# ---------------------------------------------------------
# Blink
# ---------------------------------------------------------

MIN_BLINK_DURATION = 0.08

MAX_BLINK_DURATION = 0.8


# ---------------------------------------------------------
# Yawn
# ---------------------------------------------------------

MIN_YAWN_DURATION = 1.5


# ---------------------------------------------------------
# Drowsiness temporal thresholds
# ---------------------------------------------------------

POSSIBLE_DROWSINESS_TIME = 1.0

DROWSINESS_TIME = 2.0

STRONG_DROWSINESS_TIME = 3.0


# ---------------------------------------------------------
# PERCLOS thresholds
#
# These are initial engineering thresholds.
# They will later be evaluated/tuned with test data.
# ---------------------------------------------------------

PERCLOS_POSSIBLE = 15.0

PERCLOS_DROWSY = 25.0

PERCLOS_STRONG = 35.0


# ---------------------------------------------------------
# Yawn frequency
# ---------------------------------------------------------

YAWN_WINDOW = 300.0

YAWN_RATE_POSSIBLE = 0.20

YAWN_RATE_DROWSY = 0.40


# =========================================================
# 3. LOAD EAR CALIBRATION
# =========================================================

try:

    from eyes.calibration_config import (
        BASELINE_EAR,
        ADAPTIVE_EAR_THRESHOLD
    )

except Exception:

    print(
        "WARNING: EAR calibration_config.py load nahi hua."
    )

    BASELINE_EAR = 0.299

    ADAPTIVE_EAR_THRESHOLD = 0.209


EAR_THRESHOLD = ADAPTIVE_EAR_THRESHOLD


# =========================================================
# 4. LOAD MAR CALIBRATION
# =========================================================

try:

    with open(
        MAR_CONFIG_PATH,
        "r"
    ) as file:

        mar_config = json.load(file)


    MOUTH_OPEN_THRESHOLD = mar_config.get(
        "mouth_open_threshold",
        0.251
    )


    YAWN_THRESHOLD = mar_config.get(
        "yawn_threshold",
        0.307
    )


    print(
        "MAR calibration loaded."
    )


except Exception as error:

    print(
        "WARNING: MAR calibration file load nahi hua."
    )

    print(error)

    MOUTH_OPEN_THRESHOLD = 0.251

    YAWN_THRESHOLD = 0.307


# =========================================================
# 5. MEDIAPIPE
# =========================================================

BaseOptions = mp.tasks.BaseOptions

RunningMode = mp.tasks.vision.RunningMode

FaceLandmarker = (
    mp.tasks.vision.FaceLandmarker
)

FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)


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


face_detector = (
    FaceLandmarker.create_from_options(
        face_options
    )
)


# =========================================================
# 6. LANDMARK INDEXES
# =========================================================

# ---------------------------------------------------------
# Right eye
# ---------------------------------------------------------

RIGHT_EYE = [
    33,
    160,
    158,
    133,
    153,
    144
]


# ---------------------------------------------------------
# Left eye
# ---------------------------------------------------------

LEFT_EYE = [
    362,
    385,
    387,
    263,
    373,
    380
]


# ---------------------------------------------------------
# Mouth
# ---------------------------------------------------------

MOUTH_TOP = 13

MOUTH_BOTTOM = 14

MOUTH_LEFT_TOP = 82

MOUTH_LEFT_BOTTOM = 87

MOUTH_RIGHT_TOP = 312

MOUTH_RIGHT_BOTTOM = 317

MOUTH_LEFT = 61

MOUTH_RIGHT = 291


# =========================================================
# 7. HELPER FUNCTIONS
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


def point_from_landmark(
    landmark,
    width,
    height
):

    return (

        landmark.x * width,

        landmark.y * height

    )


# =========================================================
# 8. EAR CALCULATION
# =========================================================

def calculate_ear(
    landmarks,
    eye_indexes,
    width,
    height
):

    points = []

    for index in eye_indexes:

        points.append(

            point_from_landmark(

                landmarks[index],

                width,

                height

            )

        )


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
# 9. MAR CALCULATION
# =========================================================

def calculate_mar(
    landmarks,
    width,
    height
):

    p13 = point_from_landmark(
        landmarks[13],
        width,
        height
    )

    p14 = point_from_landmark(
        landmarks[14],
        width,
        height
    )


    p82 = point_from_landmark(
        landmarks[82],
        width,
        height
    )

    p87 = point_from_landmark(
        landmarks[87],
        width,
        height
    )


    p312 = point_from_landmark(
        landmarks[312],
        width,
        height
    )

    p317 = point_from_landmark(
        landmarks[317],
        width,
        height
    )


    p61 = point_from_landmark(
        landmarks[61],
        width,
        height
    )

    p291 = point_from_landmark(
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
# 10. CAMERA
# =========================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print(
        "ERROR: Camera open nahi ho raha."
    )

    face_detector.close()

    exit()


# =========================================================
# 11. TEMPORAL VARIABLES
# =========================================================

# ---------------------------------------------------------
# Eye closure
# ---------------------------------------------------------

eyes_closed = False

closure_start_time = None

current_closure_duration = 0.0

long_closure_count = 0


# ---------------------------------------------------------
# Blink
# ---------------------------------------------------------

blink_count = 0

last_blink_time = None


# ---------------------------------------------------------
# PERCLOS
#
# Stores:
#
# (timestamp, closed_state)
# ---------------------------------------------------------

perclos_samples = deque()


# ---------------------------------------------------------
# Yawn
# ---------------------------------------------------------

mouth_open = False

yawn_start_time = None

yawn_peak_mar = 0.0

yawn_count = 0

yawn_events = deque()


# ---------------------------------------------------------
# Drowsiness state
# ---------------------------------------------------------

drowsiness_evidence_start = None

drowsiness_active = False

drowsiness_event_count = 0


# =========================================================
# 12. START
# =========================================================

print()

print("=" * 75)

print("DROWSINESS INTELLIGENCE ENGINE")

print("=" * 75)

print(
    f"Baseline EAR       : {BASELINE_EAR:.3f}"
)

print(
    f"Adaptive EAR       : {EAR_THRESHOLD:.3f}"
)

print(
    f"Mouth Open         : {MOUTH_OPEN_THRESHOLD:.3f}"
)

print(
    f"Yawn Threshold     : {YAWN_THRESHOLD:.3f}"
)

print(
    f"PERCLOS Window     : {PERCLOS_WINDOW:.0f}s"
)

print()

print(
    "Press Q to quit."
)

print("=" * 75)


# =========================================================
# 13. MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()


    if not ret:

        print(
            "ERROR: Frame read nahi hua."
        )

        break


    current_time = time.time()


    height, width = frame.shape[:2]


    # =====================================================
    # A. FACE LANDMARK DETECTION
    # =====================================================

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    result = face_detector.detect(
        mp_image
    )


    # =====================================================
    # DEFAULT VALUES
    # =====================================================

    average_ear = 0.0

    right_ear = 0.0

    left_ear = 0.0

    mar = 0.0

    face_detected = False


    # =====================================================
    # B. PROCESS FACE
    # =====================================================

    if result.face_landmarks:

        face_detected = True


        landmarks = (
            result.face_landmarks[0]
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


        average_ear = (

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


    # =====================================================
    # C. EYE CLOSURE
    # =====================================================

    if face_detected:

        eye_closed_now = (

            average_ear
            <
            EAR_THRESHOLD

        )

    else:

        eye_closed_now = False


    # -----------------------------------------------------
    # Start closure
    # -----------------------------------------------------

    if eye_closed_now:

        if not eyes_closed:

            eyes_closed = True

            closure_start_time = (
                current_time
            )


        current_closure_duration = (

            current_time
            -
            closure_start_time

        )


    # -----------------------------------------------------
    # Eye opened
    # -----------------------------------------------------

    else:

        if eyes_closed:

            closure_duration = (

                current_time
                -
                closure_start_time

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

                blink_count += 1

                last_blink_time = (
                    current_time
                )


            # ---------------------------------------------
            # Long closure
            # ---------------------------------------------

            if (

                closure_duration
                >=
                LONG_CLOSURE_THRESHOLD

            ):

                long_closure_count += 1


        eyes_closed = False

        closure_start_time = None

        current_closure_duration = 0.0


    # =====================================================
    # D. PERCLOS 60 SECOND WINDOW
    # =====================================================

    perclos_samples.append(

        (
            current_time,
            eye_closed_now
        )

    )


    # Remove samples older than 60 seconds

    cutoff_time = (

        current_time
        -
        PERCLOS_WINDOW

    )


    while (

        perclos_samples
        and
        perclos_samples[0][0]
        <
        cutoff_time

    ):

        perclos_samples.popleft()


    # -----------------------------------------------------
    # Calculate closed ratio
    # -----------------------------------------------------

    if perclos_samples:

        closed_count = sum(

            1

            for timestamp, closed
            in perclos_samples

            if closed

        )


        total_count = len(
            perclos_samples
        )


        perclos = (

            closed_count
            /
            total_count

        ) * 100.0

    else:

        perclos = 0.0


    # =====================================================
    # E. YAWN DETECTION
    # =====================================================

    mouth_open_now = (

        mar
        >=
        MOUTH_OPEN_THRESHOLD

    )


    if mouth_open_now:

        if not mouth_open:

            mouth_open = True

            yawn_start_time = (
                current_time
            )

            yawn_peak_mar = mar


        else:

            yawn_peak_mar = max(

                yawn_peak_mar,

                mar

            )


    else:

        if mouth_open:

            mouth_duration = (

                current_time
                -
                yawn_start_time

            )


            # ------------------------------------------------
            # Yawn event
            # ------------------------------------------------

            if (

                mouth_duration
                >=
                MIN_YAWN_DURATION

                and

                yawn_peak_mar
                >=
                YAWN_THRESHOLD

            ):

                yawn_count += 1


                yawn_events.append(

                    (
                        current_time,

                        mouth_duration,

                        yawn_peak_mar

                    )

                )


            mouth_open = False

            yawn_start_time = None

            yawn_peak_mar = 0.0


    # =====================================================
    # F. YAWN 5-MINUTE WINDOW
    # =====================================================

    yawn_cutoff = (

        current_time
        -
        YAWN_WINDOW

    )


    while (

        yawn_events
        and
        yawn_events[0][0]
        <
        yawn_cutoff

    ):

        yawn_events.popleft()


    yawn_window_count = len(
        yawn_events
    )


    yawn_rate = (

        yawn_window_count
        /
        (YAWN_WINDOW / 60.0)

    )


    # =====================================================
    # G. DROWSINESS EVIDENCE
    # =====================================================

    # -----------------------------------------------------
    # Strong eye closure
    # -----------------------------------------------------

    prolonged_eye_closure = (

        current_closure_duration
        >=
        LONG_CLOSURE_THRESHOLD

    )


    # -----------------------------------------------------
    # PERCLOS evidence
    # -----------------------------------------------------

    perclos_possible = (

        perclos
        >=
        PERCLOS_POSSIBLE

    )


    perclos_drowsy = (

        perclos
        >=
        PERCLOS_DROWSY

    )


    perclos_strong = (

        perclos
        >=
        PERCLOS_STRONG

    )


    # -----------------------------------------------------
    # Yawn evidence
    # -----------------------------------------------------

    yawn_possible = (

        yawn_window_count
        >=
        1

    )


    yawn_drowsy = (

        yawn_rate
        >=
        YAWN_RATE_DROWSY

    )


    # =====================================================
    # H. MULTI-EVIDENCE LOGIC
    # =====================================================

    # Strong evidence:
    #
    # 1. Prolonged eye closure
    #
    # OR
    #
    # 2. High PERCLOS
    #
    # OR
    #
    # 3. Combination of PERCLOS + yawn
    #

    strong_evidence = (

        prolonged_eye_closure

        or

        perclos_strong

        or

        (
            perclos_drowsy
            and
            yawn_drowsy
        )

    )


    # -----------------------------------------------------
    # Moderate evidence
    # -----------------------------------------------------

    moderate_evidence = (

        perclos_drowsy

        or

        (
            perclos_possible
            and
            yawn_possible
        )

        or

        (
            long_closure_count
            >=
            2
        )

    )


    # -----------------------------------------------------
    # Weak evidence
    # -----------------------------------------------------

    weak_evidence = (

        perclos_possible

        or

        yawn_possible

        or

        (
            long_closure_count
            >=
            1
        )

    )


    # =====================================================
    # I. TEMPORAL DROWSINESS ENGINE
    # =====================================================

    if strong_evidence:

        if drowsiness_evidence_start is None:

            drowsiness_evidence_start = (
                current_time
            )


        evidence_duration = (

            current_time
            -
            drowsiness_evidence_start

        )

    elif moderate_evidence:

        if drowsiness_evidence_start is None:

            drowsiness_evidence_start = (
                current_time
            )


        evidence_duration = (

            current_time
            -
            drowsiness_evidence_start

        )

    else:

        drowsiness_evidence_start = None

        evidence_duration = 0.0


    # =====================================================
    # J. FINAL DROWSINESS STATE
    # =====================================================

    if (

        strong_evidence

        and

        evidence_duration
        >=
        STRONG_DROWSINESS_TIME

    ):

        drowsiness_state = (
            "STRONG DROWSINESS"
        )


    elif (

        (
            strong_evidence
            or
            moderate_evidence
        )

        and

        evidence_duration
        >=
        DROWSINESS_TIME

    ):

        drowsiness_state = (
            "DROWSINESS"
        )


    elif (

        weak_evidence

        or

        (
            evidence_duration
            >=
            POSSIBLE_DROWSINESS_TIME
        )

    ):

        drowsiness_state = (
            "POSSIBLE DROWSINESS"
        )


    else:

        drowsiness_state = (
            "NORMAL"
        )


    # =====================================================
    # K. EVENT COUNT
    # =====================================================

    current_drowsiness_event = (

        drowsiness_state
        in
        [
            "DROWSINESS",
            "STRONG DROWSINESS"
        ]

    )


    if (

        current_drowsiness_event

        and

        not drowsiness_active

    ):

        drowsiness_active = True

        drowsiness_event_count += 1


        print()

        print(
            "!!! DROWSINESS EVENT "
            f"#{drowsiness_event_count} !!!"
        )


        print(
            f"EAR: {average_ear:.3f}"
        )

        print(
            f"PERCLOS: {perclos:.2f}%"
        )

        print(
            f"Yawns: {yawn_window_count}"
        )

        print(
            f"Yawn Rate: "
            f"{yawn_rate:.2f}/min"
        )


    elif not current_drowsiness_event:

        drowsiness_active = False


    # =====================================================
    # L. CURRENT EYE STATUS
    # =====================================================

    if eye_closed_now:

        eye_status = "CLOSED"

    else:

        eye_status = "OPEN"


    # =====================================================
    # M. CURRENT MOUTH STATUS
    # =====================================================

    if mouth_open_now:

        mouth_status = "OPEN"

    else:

        mouth_status = "CLOSED"


    # =====================================================
    # N. DISPLAY
    # =====================================================

    cv2.putText(

        frame,

        f"STATE: {drowsiness_state}",

        (20, 30),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"EAR: {average_ear:.3f}",

        (20, 60),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.58,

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

        f"Eyes: {eye_status}",

        (20, 120),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.58,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Closure: "
        f"{current_closure_duration:.2f}s",

        (20, 150),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Blinks: {blink_count}",

        (20, 180),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Long Closures: "
        f"{long_closure_count}",

        (20, 210),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"PERCLOS 60s: "
        f"{perclos:.2f}%",

        (20, 240),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.58,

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

        f"Mouth: {mouth_status}",

        (20, 300),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Yawns 5min: "
        f"{yawn_window_count}",

        (20, 330),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Yawn Rate: "
        f"{yawn_rate:.2f}/min",

        (20, 360),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Evidence Time: "
        f"{evidence_duration:.2f}s",

        (20, 390),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    cv2.putText(

        frame,

        f"Drowsiness Events: "
        f"{drowsiness_event_count}",

        (20, 420),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2

    )


    # -----------------------------------------------------
    # Bottom message
    # -----------------------------------------------------

    cv2.putText(

        frame,

        "ONE SIGNAL ALONE != DROWSINESS",

        (20, height - 20),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (0, 255, 255),

        2

    )


    # =====================================================
    # O. SHOW
    # =====================================================

    cv2.imshow(

        "Driver Drowsiness - Intelligence Engine",

        frame

    )


    # =====================================================
    # P. QUIT
    # =====================================================

    if (

        cv2.waitKey(1)
        &
        0xFF

    ) == ord("q"):

        break


# =========================================================
# 15. CLEANUP
# =========================================================

cap.release()

face_detector.close()

cv2.destroyAllWindows()


print()

print("=" * 75)

print(
    "Drowsiness Intelligence Engine stopped."
)

print(
    f"Total Drowsiness Events: "
    f"{drowsiness_event_count}"
)

print("=" * 75)