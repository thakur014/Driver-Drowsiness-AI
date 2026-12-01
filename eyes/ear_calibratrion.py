import cv2
import mediapipe as mp
import math
import time
import statistics

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =========================================================
# MEDIAPIPE FACE LANDMARKER
# =========================================================

model_path = "models/face_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = vision.FaceLandmarker.create_from_options(options)


# =========================================================
# CAMERA
# =========================================================

camera = cv2.VideoCapture(0)


# =========================================================
# EYE LANDMARKS
# =========================================================

RIGHT_EYE = [33, 160, 158, 133, 153, 144]

LEFT_EYE = [362, 385, 387, 263, 373, 380]


# =========================================================
# CALIBRATION SETTINGS
# =========================================================

CALIBRATION_TIME = 10.0

ear_samples = []

start_time = time.perf_counter()


# =========================================================
# DISTANCE FUNCTION
# =========================================================

def euclidean_distance(point1, point2):

    x1, y1 = point1
    x2, y2 = point2

    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


# =========================================================
# EAR FUNCTION
# =========================================================

def calculate_ear(eye_points):

    vertical_1 = euclidean_distance(
        eye_points[1],
        eye_points[5]
    )

    vertical_2 = euclidean_distance(
        eye_points[2],
        eye_points[4]
    )

    horizontal = euclidean_distance(
        eye_points[0],
        eye_points[3]
    )

    if horizontal == 0:
        return 0.0

    return (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)


# =========================================================
# CALIBRATION LOOP
# =========================================================

while True:

    success, frame = camera.read()

    if not success:

        print("Camera open nahi ho raha.")
        break


    # -----------------------------------------------------
    # RGB CONVERSION
    # -----------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # -----------------------------------------------------
    # MEDIAPIPE IMAGE
    # -----------------------------------------------------

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # -----------------------------------------------------
    # DETECT LANDMARKS
    # -----------------------------------------------------

    result = landmarker.detect(mp_image)


    # -----------------------------------------------------
    # TIME
    # -----------------------------------------------------

    current_time = time.perf_counter()

    elapsed_time = current_time - start_time

    remaining_time = CALIBRATION_TIME - elapsed_time


    # =====================================================
    # FACE DETECTED
    # =====================================================

    if result.face_landmarks:

        face_landmarks = result.face_landmarks[0]

        height, width, _ = frame.shape


        # =================================================
        # RIGHT EYE
        # =================================================

        right_eye_points = []

        for index in RIGHT_EYE:

            landmark = face_landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            right_eye_points.append((x, y))


        # =================================================
        # LEFT EYE
        # =================================================

        left_eye_points = []

        for index in LEFT_EYE:

            landmark = face_landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            left_eye_points.append((x, y))


        # =================================================
        # CALCULATE EAR
        # =================================================

        right_ear = calculate_ear(
            right_eye_points
        )

        left_ear = calculate_ear(
            left_eye_points
        )

        average_ear = (
            right_ear + left_ear
        ) / 2.0


        # =================================================
        # COLLECT SAMPLE
        # =================================================

        if remaining_time > 0:

            ear_samples.append(
                average_ear
            )


        # =================================================
        # DISPLAY
        # =================================================

        if remaining_time > 0:

            cv2.putText(
                frame,
                "CALIBRATION",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Keep your eyes OPEN and look at camera",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Time left: {remaining_time:.1f} sec",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Current EAR: {average_ear:.3f}",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Samples: {len(ear_samples)}",
                (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


        # =================================================
        # CALIBRATION COMPLETE
        # =================================================

        else:

            if len(ear_samples) > 10:

                # -----------------------------------------
                # Remove extreme values
                # -----------------------------------------

                sorted_samples = sorted(
                    ear_samples
                )

                lower_index = int(
                    len(sorted_samples) * 0.05
                )

                upper_index = int(
                    len(sorted_samples) * 0.95
                )

                filtered_samples = sorted_samples[
                    lower_index:upper_index
                ]


                # -----------------------------------------
                # BASELINE
                # -----------------------------------------

                baseline_ear = statistics.median(
                    filtered_samples
                )


                # -----------------------------------------
                # ADAPTIVE THRESHOLD
                # -----------------------------------------

                adaptive_threshold = (
                    baseline_ear * 0.70
                )


                # -----------------------------------------
                # DISPLAY RESULT
                # -----------------------------------------

                cv2.putText(
                    frame,
                    "CALIBRATION COMPLETE",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Baseline EAR: {baseline_ear:.3f}",
                    (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Adaptive Threshold: {adaptive_threshold:.3f}",
                    (20, 125),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "Press Q to exit",
                    (20, 165),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )


    # =====================================================
    # DISPLAY FRAME
    # =====================================================

    cv2.imshow(
        "Driver Drowsiness AI - EAR Calibration",
        frame
    )


    # =====================================================
    # EXIT
    # =====================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# =========================================================
# FINAL RESULT IN TERMINAL
# =========================================================

if len(ear_samples) > 10:

    sorted_samples = sorted(ear_samples)

    lower_index = int(
        len(sorted_samples) * 0.05
    )

    upper_index = int(
        len(sorted_samples) * 0.95
    )

    filtered_samples = sorted_samples[
        lower_index:upper_index
    ]

    baseline_ear = statistics.median(
        filtered_samples
    )

    adaptive_threshold = baseline_ear * 0.70


    print()
    print("=" * 50)
    print("EAR CALIBRATION RESULT")
    print("=" * 50)

    print(
        f"Samples collected     : {len(ear_samples)}"
    )

    print(
        f"Baseline EAR          : {baseline_ear:.3f}"
    )

    print(
        f"Adaptive Threshold    : {adaptive_threshold:.3f}"
    )

    print("=" * 50)


# =========================================================
# CLEANUP
# =========================================================

camera.release()

cv2.destroyAllWindows()

landmarker.close()