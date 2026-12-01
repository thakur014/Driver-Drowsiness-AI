import cv2
import math
import time
import statistics
import json
import os

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

CLOSED_DURATION = 5.0
SPEAKING_DURATION = 10.0
WIDE_OPEN_DURATION = 5.0

MODEL_PATH = "models/face_landmarker.task"

CONFIG_FILE = "mouth/mar_calibration_config.json"


# ============================================================
# DISTANCE
# ============================================================

def euclidean_distance(point1, point2):

    x1, y1 = point1
    x2, y2 = point2

    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


# ============================================================
# MAR
# ============================================================

def calculate_mar(landmarks):

    vertical_1 = euclidean_distance(
        landmarks[13],
        landmarks[14]
    )

    vertical_2 = euclidean_distance(
        landmarks[82],
        landmarks[87]
    )

    vertical_3 = euclidean_distance(
        landmarks[312],
        landmarks[317]
    )

    horizontal = euclidean_distance(
        landmarks[61],
        landmarks[291]
    )

    if horizontal <= 0:
        return 0.0

    mar = (
        vertical_1 +
        vertical_2 +
        vertical_3
    ) / (3.0 * horizontal)

    return mar


# ============================================================
# PERCENTILE
# ============================================================

def percentile(data, percentage):

    if not data:
        return 0.0

    sorted_data = sorted(data)

    index = (
        (len(sorted_data) - 1)
        * percentage
        / 100.0
    )

    lower = int(math.floor(index))
    upper = int(math.ceil(index))

    if lower == upper:
        return sorted_data[lower]

    weight = index - lower

    return (
        sorted_data[lower] * (1 - weight)
        +
        sorted_data[upper] * weight
    )


# ============================================================
# MEDIAPIPE
# ============================================================

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = vision.FaceLandmarker.create_from_options(
    options
)


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("Camera open nahi ho raha.")
    exit()


# ============================================================
# SAMPLE COLLECTION
# ============================================================

def collect_samples(duration, instruction):

    samples = []

    start_time = time.time()

    while True:

        success, frame = camera.read()

        if not success:

            print("Camera frame nahi mil raha.")
            break

        current_time = time.time()

        elapsed = current_time - start_time

        remaining = max(
            0.0,
            duration - elapsed
        )

        # ----------------------------------------------------
        # RGB
        # ----------------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = landmarker.detect(mp_image)

        mar = None

        # ----------------------------------------------------
        # FACE
        # ----------------------------------------------------

        if result.face_landmarks:

            face_landmarks = result.face_landmarks[0]

            h, w, _ = frame.shape

            points = []

            for landmark in face_landmarks:

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                points.append((x, y))

            mar = calculate_mar(points)

            if mar > 0:

                samples.append(mar)

            # ------------------------------------------------
            # DRAW MOUTH
            # ------------------------------------------------

            mouth_points = [
                13,
                14,
                61,
                291,
                82,
                312,
                87,
                317
            ]

            for index in mouth_points:

                x, y = points[index]

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        cv2.putText(
            frame,
            instruction,
            (25, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Time Remaining: {remaining:.1f}s",
            (25, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        if mar is not None:

            cv2.putText(
                frame,
                f"MAR: {mar:.3f}",
                (25, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

        cv2.imshow(
            "MAR Calibration",
            frame
        )

        # ----------------------------------------------------
        # EXIT PHASE
        # ----------------------------------------------------

        if elapsed >= duration:
            break

        if cv2.waitKey(1) & 0xFF == 27:
            break

    return samples


# ============================================================
# PHASE 1 — CLOSED
# ============================================================

print()
print("=" * 65)
print("PHASE 1 — NORMAL CLOSED MOUTH")
print("=" * 65)

print()
print("5 seconds ke liye mouth naturally CLOSED rakho.")
print("Camera ki taraf normally dekho.")
print()

time.sleep(2)

closed_samples = collect_samples(
    CLOSED_DURATION,
    "PHASE 1: Keep Mouth CLOSED"
)


# ============================================================
# PHASE 2 — SPEAKING
# ============================================================

print()
print("=" * 65)
print("PHASE 2 — NORMAL SPEAKING")
print("=" * 65)

print()
print("10 seconds normally bolo.")
print("Normal conversation jaisa mouth movement rakho.")
print()

time.sleep(2)

speaking_samples = collect_samples(
    SPEAKING_DURATION,
    "PHASE 2: Speak Normally"
)


# ============================================================
# PHASE 3 — WIDE OPEN
# ============================================================

print()
print("=" * 65)
print("PHASE 3 — WIDE MOUTH OPENING")
print("=" * 65)

print()
print("5 seconds ke liye mouth ko COMFORTABLY WIDE OPEN rakho.")
print("Force mat karo.")
print("Yawn jaisi wide opening simulate karo.")
print()

time.sleep(2)

wide_open_samples = collect_samples(
    WIDE_OPEN_DURATION,
    "PHASE 3: Keep Mouth WIDE OPEN"
)


# ============================================================
# DATA VALIDATION
# ============================================================

MIN_SAMPLES = 30

if len(closed_samples) < MIN_SAMPLES:

    print("ERROR: Closed-mouth samples insufficient.")

    camera.release()
    cv2.destroyAllWindows()
    landmarker.close()
    exit()


if len(speaking_samples) < MIN_SAMPLES:

    print("ERROR: Speaking samples insufficient.")

    camera.release()
    cv2.destroyAllWindows()
    landmarker.close()
    exit()


if len(wide_open_samples) < MIN_SAMPLES:

    print("ERROR: Wide-open samples insufficient.")

    camera.release()
    cv2.destroyAllWindows()
    landmarker.close()
    exit()


# ============================================================
# CLOSED STATISTICS
# ============================================================

closed_mean = statistics.mean(
    closed_samples
)

closed_std = statistics.pstdev(
    closed_samples
)

closed_p95 = percentile(
    closed_samples,
    95
)

closed_p99 = percentile(
    closed_samples,
    99
)


# ============================================================
# SPEAKING STATISTICS
# ============================================================

speaking_mean = statistics.mean(
    speaking_samples
)

speaking_std = statistics.pstdev(
    speaking_samples
)

speaking_p50 = percentile(
    speaking_samples,
    50
)

speaking_p90 = percentile(
    speaking_samples,
    90
)

speaking_p95 = percentile(
    speaking_samples,
    95
)

speaking_max = max(
    speaking_samples
)


# ============================================================
# WIDE OPEN STATISTICS
# ============================================================

wide_mean = statistics.mean(
    wide_open_samples
)

wide_std = statistics.pstdev(
    wide_open_samples
)

wide_p10 = percentile(
    wide_open_samples,
    10
)

wide_p25 = percentile(
    wide_open_samples,
    25
)

wide_p50 = percentile(
    wide_open_samples,
    50
)

wide_max = max(
    wide_open_samples
)


# ============================================================
# MOUTH OPEN THRESHOLD
# ============================================================

# Threshold must be above normal closed-mouth variation
# AND above most normal speaking movement.

closed_boundary = (
    closed_p99 + 0.01
)

speaking_boundary = (
    speaking_p95 + 0.01
)

mouth_open_threshold = max(
    closed_boundary,
    speaking_boundary
)


# ============================================================
# YAWN THRESHOLD
# ============================================================

# Yawn threshold should be:
# 1. Above mouth-open threshold
# 2. Supported by wide-open mouth calibration

yawn_threshold = max(
    mouth_open_threshold,
    wide_p10
)


# ============================================================
# SEPARATION CHECK
# ============================================================

# How much separation exists between
# normal speaking and wide opening?

separation_gap = (
    wide_p10 - speaking_p95
)


# ============================================================
# QUALITY CHECK
# ============================================================

if separation_gap >= 0.05:

    calibration_quality = "GOOD"

elif separation_gap >= 0.03:

    calibration_quality = "ACCEPTABLE"

else:

    calibration_quality = "REVIEW"


# ============================================================
# FINAL SANITY CHECK
# ============================================================

if yawn_threshold <= speaking_p95:

    calibration_quality = "REVIEW"


# ============================================================
# CONFIGURATION
# ============================================================

config = {

    "closed_mean": round(
        closed_mean,
        4
    ),

    "closed_std": round(
        closed_std,
        4
    ),

    "closed_p95": round(
        closed_p95,
        4
    ),

    "closed_p99": round(
        closed_p99,
        4
    ),

    "speaking_mean": round(
        speaking_mean,
        4
    ),

    "speaking_std": round(
        speaking_std,
        4
    ),

    "speaking_p50": round(
        speaking_p50,
        4
    ),

    "speaking_p90": round(
        speaking_p90,
        4
    ),

    "speaking_p95": round(
        speaking_p95,
        4
    ),

    "speaking_max": round(
        speaking_max,
        4
    ),

    "wide_open_mean": round(
        wide_mean,
        4
    ),

    "wide_open_std": round(
        wide_std,
        4
    ),

    "wide_open_p10": round(
        wide_p10,
        4
    ),

    "wide_open_p25": round(
        wide_p25,
        4
    ),

    "wide_open_p50": round(
        wide_p50,
        4
    ),

    "wide_open_max": round(
        wide_max,
        4
    ),

    "mouth_open_threshold": round(
        mouth_open_threshold,
        4
    ),

    "yawn_threshold": round(
        yawn_threshold,
        4
    ),

    "separation_gap": round(
        separation_gap,
        4
    ),

    "calibration_quality":
        calibration_quality,

    "closed_samples":
        len(closed_samples),

    "speaking_samples":
        len(speaking_samples),

    "wide_open_samples":
        len(wide_open_samples)
}


# ============================================================
# SAVE
# ============================================================

with open(
    CONFIG_FILE,
    "w"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )


# ============================================================
# CLEANUP
# ============================================================

camera.release()

cv2.destroyAllWindows()

landmarker.close()


# ============================================================
# FINAL REPORT
# ============================================================

print()
print("=" * 65)
print("MAR CALIBRATION COMPLETE")
print("=" * 65)

print()

print(f"Closed Mean MAR       : {closed_mean:.3f}")
print(f"Closed P95            : {closed_p95:.3f}")
print(f"Closed P99            : {closed_p99:.3f}")

print()

print(f"Speaking Mean MAR     : {speaking_mean:.3f}")
print(f"Speaking P50 MAR      : {speaking_p50:.3f}")
print(f"Speaking P95 MAR      : {speaking_p95:.3f}")
print(f"Speaking Max MAR      : {speaking_max:.3f}")

print()

print(f"Wide Open Mean MAR    : {wide_mean:.3f}")
print(f"Wide Open P10 MAR     : {wide_p10:.3f}")
print(f"Wide Open P25 MAR     : {wide_p25:.3f}")
print(f"Wide Open P50 MAR     : {wide_p50:.3f}")
print(f"Wide Open Max MAR     : {wide_max:.3f}")

print()

print(
    f"Mouth Open Threshold : "
    f"{mouth_open_threshold:.3f}"
)

print(
    f"Yawn Threshold       : "
    f"{yawn_threshold:.3f}"
)

print(
    f"Separation Gap       : "
    f"{separation_gap:.3f}"
)

print()

print(
    f"Calibration Quality  : "
    f"{calibration_quality}"
)

print()

print(
    f"Config saved to: "
    f"{CONFIG_FILE}"
)

print("=" * 65)