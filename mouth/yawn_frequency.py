import cv2
import math
import time
import json
import os

from collections import deque

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/face_landmarker.task"

CONFIG_FILE = "mouth/mar_calibration_config.json"

# Minimum continuous duration required for a yawn
MIN_YAWN_DURATION = 1.5

# Rolling window for yawn frequency
# 5 minutes = 300 seconds
YAWN_WINDOW = 300.0


# ============================================================
# LOAD MAR CALIBRATION
# ============================================================

if not os.path.exists(CONFIG_FILE):

    print()
    print("ERROR: MAR calibration file nahi mili.")
    print()
    print("Pehle ye command run karo:")
    print("python mouth\\mar_calibration.py")
    print()

    exit()


with open(CONFIG_FILE, "r") as file:

    mar_config = json.load(file)


MOUTH_OPEN_THRESHOLD = mar_config[
    "mouth_open_threshold"
]

YAWN_THRESHOLD = mar_config[
    "yawn_threshold"
]


print()
print("=" * 65)
print("YAWN FREQUENCY ANALYSIS")
print("=" * 65)

print(
    f"Mouth Open Threshold : "
    f"{MOUTH_OPEN_THRESHOLD:.3f}"
)

print(
    f"Yawn Threshold       : "
    f"{YAWN_THRESHOLD:.3f}"
)

print(
    f"Minimum Yawn Duration: "
    f"{MIN_YAWN_DURATION:.1f}s"
)

print(
    f"Rolling Window       : "
    f"{YAWN_WINDOW / 60:.1f} minutes"
)

print("=" * 65)
print()


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def euclidean_distance(point1, point2):

    x1, y1 = point1
    x2, y2 = point2

    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


# ============================================================
# CORRECTED MAR CALCULATION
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
    ) / (
        3.0 * horizontal
    )

    return mar


# ============================================================
# MEDIAPIPE FACE LANDMARKER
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


landmarker = (
    vision.FaceLandmarker
    .create_from_options(options)
)


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)


if not camera.isOpened():

    print("Camera open nahi ho raha.")

    landmarker.close()

    exit()


# ============================================================
# MOUTH EVENT STATE
# ============================================================

mouth_open = False

mouth_open_start_time = None

current_open_duration = 0.0

current_peak_mar = 0.0


# ============================================================
# YAWN EVENT STORAGE
# ============================================================

# Every event:
#
# {
#     "timestamp": ...,
#     "duration": ...,
#     "peak_mar": ...
# }

yawn_events = deque()


# ============================================================
# GLOBAL STATISTICS
# ============================================================

total_yawn_count = 0

last_yawn_time = None

last_yawn_duration = 0.0

last_yawn_peak_mar = 0.0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()


    if not success:

        print("Camera frame nahi mil raha.")

        break


    current_time = time.time()


    # ========================================================
    # BGR → RGB
    # ========================================================

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(

        image_format=mp.ImageFormat.SRGB,

        data=rgb_frame
    )


    # ========================================================
    # FACE LANDMARK DETECTION
    # ========================================================

    result = landmarker.detect(
        mp_image
    )


    # ========================================================
    # FACE FOUND
    # ========================================================

    if result.face_landmarks:

        face_landmarks = (
            result.face_landmarks[0]
        )


        h, w, _ = frame.shape


        # ----------------------------------------------------
        # LANDMARK CONVERSION
        # ----------------------------------------------------

        points = []


        for landmark in face_landmarks:

            x = int(
                landmark.x * w
            )

            y = int(
                landmark.y * h
            )

            points.append(
                (x, y)
            )


        # ----------------------------------------------------
        # MAR
        # ----------------------------------------------------

        mar = calculate_mar(
            points
        )


        # ====================================================
        # MOUTH OPEN
        # ====================================================

        if mar >= MOUTH_OPEN_THRESHOLD:

            # ------------------------------------------------
            # JUST OPENED
            # ------------------------------------------------

            if not mouth_open:

                mouth_open = True

                mouth_open_start_time = (
                    current_time
                )

                current_open_duration = 0.0

                current_peak_mar = mar


            # ------------------------------------------------
            # STILL OPEN
            # ------------------------------------------------

            else:

                current_open_duration = (
                    current_time
                    - mouth_open_start_time
                )


                # Update peak MAR

                if mar > current_peak_mar:

                    current_peak_mar = mar


        # ====================================================
        # MOUTH CLOSED
        # ====================================================

        else:

            if mouth_open:

                # --------------------------------------------
                # FINAL EVENT VALUES
                # --------------------------------------------

                final_duration = (
                    current_open_duration
                )

                final_peak_mar = (
                    current_peak_mar
                )


                # --------------------------------------------
                # YAWN DECISION
                # --------------------------------------------

                if (
                    final_duration
                    >= MIN_YAWN_DURATION

                    and

                    final_peak_mar
                    >= YAWN_THRESHOLD
                ):

                    # ----------------------------------------
                    # STORE EVENT
                    # ----------------------------------------

                    yawn_events.append({

                        "timestamp":
                            current_time,

                        "duration":
                            final_duration,

                        "peak_mar":
                            final_peak_mar

                    })


                    total_yawn_count += 1


                    last_yawn_time = (
                        current_time
                    )

                    last_yawn_duration = (
                        final_duration
                    )

                    last_yawn_peak_mar = (
                        final_peak_mar
                    )


            # ------------------------------------------------
            # RESET
            # ------------------------------------------------

            mouth_open = False

            mouth_open_start_time = None

            current_open_duration = 0.0

            current_peak_mar = 0.0


        # ====================================================
        # REMOVE OLD EVENTS
        # ====================================================

        while (

            yawn_events

            and

            current_time
            - yawn_events[0]["timestamp"]
            > YAWN_WINDOW

        ):

            yawn_events.popleft()


        # ====================================================
        # WINDOW YAWN COUNT
        # ====================================================

        window_yawn_count = len(
            yawn_events
        )


        # ====================================================
        # YAWNS PER MINUTE
        # ====================================================

        window_minutes = (
            YAWN_WINDOW / 60.0
        )


        yawn_rate = (
            window_yawn_count
            / window_minutes
        )


        # ====================================================
        # AVERAGE YAWN DURATION
        # ====================================================

        if window_yawn_count > 0:

            total_duration = sum(

                event["duration"]

                for event in yawn_events
            )


            average_yawn_duration = (

                total_duration
                / window_yawn_count

            )

        else:

            average_yawn_duration = 0.0


        # ====================================================
        # AVERAGE PEAK MAR
        # ====================================================

        if window_yawn_count > 0:

            average_peak_mar = (

                sum(
                    event["peak_mar"]
                    for event in yawn_events
                )
                / window_yawn_count

            )

        else:

            average_peak_mar = 0.0


        # ====================================================
        # TIME SINCE LAST YAWN
        # ====================================================

        if last_yawn_time is not None:

            time_since_last_yawn = (

                current_time
                - last_yawn_time

            )

        else:

            time_since_last_yawn = 0.0


        # ====================================================
        # CURRENT MOUTH STATUS
        # ====================================================

        if mouth_open:

            mouth_status = "OPEN"

        else:

            mouth_status = "CLOSED"


        # ====================================================
        # CURRENT YAWN STATUS
        # ====================================================

        if mouth_open:

            if (

                current_open_duration
                >= MIN_YAWN_DURATION

                and

                current_peak_mar
                >= YAWN_THRESHOLD

            ):

                yawn_status = (
                    "YAWN CANDIDATE"
                )

            elif (
                current_peak_mar
                >= YAWN_THRESHOLD
            ):

                yawn_status = (
                    "HIGH MOUTH OPENING"
                )

            else:

                yawn_status = (
                    "MOUTH OPEN"
                )

        else:

            yawn_status = "NORMAL"


        # ====================================================
        # DRAW LANDMARKS
        # ====================================================

        mouth_points = [

            13,
            14,

            82,
            87,

            312,
            317,

            61,
            291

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


        # ====================================================
        # DISPLAY
        # ====================================================

        cv2.putText(

            frame,

            f"MAR: {mar:.3f}",

            (25, 35),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Open Threshold: "
            f"{MOUTH_OPEN_THRESHOLD:.3f}",

            (25, 65),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (255, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Yawn Threshold: "
            f"{YAWN_THRESHOLD:.3f}",

            (25, 95),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (255, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Mouth: {mouth_status}",

            (25, 130),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Open Duration: "
            f"{current_open_duration:.2f}s",

            (25, 165),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Peak MAR: "
            f"{current_peak_mar:.3f}",

            (25, 200),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 255),

            2

        )


        cv2.putText(

            frame,

            f"Status: {yawn_status}",

            (25, 235),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 255),

            2

        )


        cv2.putText(

            frame,

            f"Window Yawns: "
            f"{window_yawn_count}",

            (25, 275),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (255, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Yawn Rate: "
            f"{yawn_rate:.2f}/min",

            (25, 310),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (255, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Avg Yawn: "
            f"{average_yawn_duration:.2f}s",

            (25, 345),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (255, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Avg Peak MAR: "
            f"{average_peak_mar:.3f}",

            (25, 380),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (255, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Total Yawns: "
            f"{total_yawn_count}",

            (25, 415),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (255, 255, 0),

            2

        )


        # ----------------------------------------------------
        # LAST YAWN
        # ----------------------------------------------------

        if last_yawn_time is not None:

            cv2.putText(

                frame,

                f"Last Yawn: "
                f"{time_since_last_yawn:.1f}s ago",

                (25, 450),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.55,

                (0, 255, 255),

                2

            )


    # ========================================================
    # FACE NOT DETECTED
    # ========================================================

    else:

        cv2.putText(

            frame,

            "FACE NOT DETECTED",

            (25, 45),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            (0, 0, 255),

            2

        )


    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(

        "Yawn Frequency Analysis",

        frame

    )


    # ========================================================
    # EXIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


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
print("YAWN FREQUENCY ANALYSIS STOPPED")
print("=" * 65)

print(
    f"Total Yawns Detected : "
    f"{total_yawn_count}"
)

print(
    f"Yawns in Last 5 Min : "
    f"{len(yawn_events)}"
)

print("=" * 65)