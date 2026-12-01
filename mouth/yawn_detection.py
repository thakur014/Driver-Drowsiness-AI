import cv2
import math
import time
import json
import os

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/face_landmarker.task"

CONFIG_FILE = "mouth/mar_calibration_config.json"

# Minimum time mouth must remain open
# before it can become a yawn event.
MIN_YAWN_DURATION = 1.5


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
print("=" * 60)
print("MAR CALIBRATION LOADED")
print("=" * 60)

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

print("=" * 60)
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

    # Vertical distance 1
    vertical_1 = euclidean_distance(
        landmarks[13],
        landmarks[14]
    )

    # Vertical distance 2
    vertical_2 = euclidean_distance(
        landmarks[82],
        landmarks[87]
    )

    # Vertical distance 3
    vertical_3 = euclidean_distance(
        landmarks[312],
        landmarks[317]
    )

    # Horizontal mouth width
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
# MOUTH STATE
# ============================================================

mouth_open = False

mouth_open_start_time = None

current_open_duration = 0.0

current_peak_mar = 0.0


# ============================================================
# YAWN STATE
# ============================================================

yawn_count = 0

last_yawn_time = None

yawn_detected = False


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()


    if not success:

        print("Camera frame nahi mil raha.")

        break


    # --------------------------------------------------------
    # CURRENT TIME
    # --------------------------------------------------------

    current_time = time.time()


    # --------------------------------------------------------
    # BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # MEDIAPIPE IMAGE
    # --------------------------------------------------------

    mp_image = mp.Image(

        image_format=mp.ImageFormat.SRGB,

        data=rgb_frame
    )


    # --------------------------------------------------------
    # FACE LANDMARK DETECTION
    # --------------------------------------------------------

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
        # NORMALIZED → PIXEL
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
        # CALCULATE MAR
        # ----------------------------------------------------

        mar = calculate_mar(
            points
        )


        # ====================================================
        # MOUTH OPEN LOGIC
        # ====================================================

        if mar >= MOUTH_OPEN_THRESHOLD:

            # ------------------------------------------------
            # MOUTH JUST OPENED
            # ------------------------------------------------

            if not mouth_open:

                mouth_open = True

                mouth_open_start_time = (
                    current_time
                )

                current_open_duration = 0.0

                current_peak_mar = mar

                yawn_detected = False


            # ------------------------------------------------
            # MOUTH ALREADY OPEN
            # ------------------------------------------------

            else:

                current_open_duration = (
                    current_time
                    - mouth_open_start_time
                )


                # Track highest MAR during
                # this mouth-open event.

                if mar > current_peak_mar:

                    current_peak_mar = mar


        # ====================================================
        # MOUTH CLOSED
        # ====================================================

        else:

            # ------------------------------------------------
            # MOUTH JUST CLOSED
            # ------------------------------------------------

            if mouth_open:

                final_duration = (
                    current_open_duration
                )

                final_peak_mar = (
                    current_peak_mar
                )


                # ============================================
                # YAWN DECISION
                # ============================================

                if (
                    final_duration
                    >= MIN_YAWN_DURATION

                    and

                    final_peak_mar
                    >= YAWN_THRESHOLD
                ):

                    yawn_count += 1

                    last_yawn_time = (
                        current_time
                    )

                    yawn_detected = True


            # ------------------------------------------------
            # RESET MOUTH EVENT
            # ------------------------------------------------

            mouth_open = False

            mouth_open_start_time = None

            current_open_duration = 0.0

            current_peak_mar = 0.0


        # ====================================================
        # CURRENT STATUS
        # ====================================================

        if mouth_open:

            mouth_status = "OPEN"

        else:

            mouth_status = "CLOSED"


        # ====================================================
        # YAWN STATUS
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

            if yawn_detected:

                yawn_status = (
                    "YAWN DETECTED"
                )

            else:

                yawn_status = "NORMAL"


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
        # DRAW MOUTH LANDMARKS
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
        # DISPLAY MAR
        # ====================================================

        cv2.putText(

            frame,

            f"MAR: {mar:.3f}",

            (25, 35),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (0, 255, 0),

            2
        )


        # ====================================================
        # DISPLAY MOUTH THRESHOLD
        # ====================================================

        cv2.putText(

            frame,

            f"Open Threshold: "
            f"{MOUTH_OPEN_THRESHOLD:.3f}",

            (25, 65),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (255, 255, 0),

            2
        )


        # ====================================================
        # DISPLAY YAWN THRESHOLD
        # ====================================================

        cv2.putText(

            frame,

            f"Yawn Threshold: "
            f"{YAWN_THRESHOLD:.3f}",

            (25, 95),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (255, 255, 0),

            2
        )


        # ====================================================
        # DISPLAY MOUTH STATUS
        # ====================================================

        cv2.putText(

            frame,

            f"Mouth: {mouth_status}",

            (25, 130),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (0, 255, 0),

            2
        )


        # ====================================================
        # DISPLAY OPEN DURATION
        # ====================================================

        cv2.putText(

            frame,

            f"Open Duration: "
            f"{current_open_duration:.2f}s",

            (25, 165),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (0, 255, 0),

            2
        )


        # ====================================================
        # DISPLAY PEAK MAR
        # ====================================================

        cv2.putText(

            frame,

            f"Peak MAR: "
            f"{current_peak_mar:.3f}",

            (25, 200),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (0, 255, 255),

            2
        )


        # ====================================================
        # DISPLAY YAWN STATUS
        # ====================================================

        cv2.putText(

            frame,

            f"Status: {yawn_status}",

            (25, 235),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (0, 255, 255),

            2
        )


        # ====================================================
        # DISPLAY YAWN COUNT
        # ====================================================

        cv2.putText(

            frame,

            f"Yawn Count: "
            f"{yawn_count}",

            (25, 270),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255, 255, 0),

            2
        )


        # ====================================================
        # DISPLAY LAST YAWN TIME
        # ====================================================

        if last_yawn_time is not None:

            cv2.putText(

                frame,

                f"Since Last Yawn: "
                f"{time_since_last_yawn:.1f}s",

                (25, 305),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.60,

                (255, 255, 0),

                2
            )


    # ========================================================
    # FACE NOT FOUND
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
    # SHOW WINDOW
    # ========================================================

    cv2.imshow(

        "Calibrated Yawn Detection",

        frame
    )


    # ========================================================
    # EXIT WITH Q
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

camera.release()

cv2.destroyAllWindows()

landmarker.close()


print()
print("=" * 60)
print("YAWN DETECTION STOPPED")
print(f"Total Yawns Detected: {yawn_count}")
print("=" * 60)