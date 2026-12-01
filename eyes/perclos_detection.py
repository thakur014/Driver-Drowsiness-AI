import cv2
import mediapipe as mp
import math
import time
from collections import deque

from calibration_config import ADAPTIVE_EAR_THRESHOLD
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
# SETTINGS
# =========================================================

# Temporary EAR threshold
EAR_THRESHOLD = ADAPTIVE_EAR_THRESHOLD

# PERCLOS observation window
PERCLOS_WINDOW = 60.0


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
# PERCLOS HISTORY
# =========================================================

# Each item:
#
# (timestamp, eye_closed)
#
# Example:
#
# (120.25, False)
# (120.28, False)
# (120.31, True)
#

eye_history = deque()


# =========================================================
# CALCULATE PERCLOS
# =========================================================

def calculate_perclos(current_time):

    cutoff_time = current_time - PERCLOS_WINDOW

    # -----------------------------------------------------
    # Remove old observations
    # -----------------------------------------------------

    while eye_history and eye_history[0][0] < cutoff_time:

        eye_history.popleft()


    # -----------------------------------------------------
    # Not enough data
    # -----------------------------------------------------

    if len(eye_history) < 2:

        return 0.0


    # -----------------------------------------------------
    # Calculate closed duration
    # -----------------------------------------------------

    closed_duration = 0.0

    observed_duration = 0.0


    for i in range(len(eye_history) - 1):

        current_timestamp, current_state = eye_history[i]

        next_timestamp, _ = eye_history[i + 1]

        duration = next_timestamp - current_timestamp

        # Prevent abnormal values
        if duration < 0:
            continue

        observed_duration += duration

        if current_state:

            closed_duration += duration


    # -----------------------------------------------------
    # Avoid division by zero
    # -----------------------------------------------------

    if observed_duration <= 0:

        return 0.0


    # -----------------------------------------------------
    # PERCLOS
    # -----------------------------------------------------

    perclos = (
        closed_duration /
        observed_duration
    ) * 100.0


    return perclos


# =========================================================
# MAIN LOOP
# =========================================================

while True:

    success, frame = camera.read()

    if not success:

        print("Camera open nahi ho raha.")

        break


    # -----------------------------------------------------
    # BGR → RGB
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
    # FACE LANDMARK DETECTION
    # -----------------------------------------------------

    result = landmarker.detect(mp_image)


    # Current time
    current_time = time.perf_counter()


    # =====================================================
    # FACE FOUND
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
        # EAR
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
        # EYE STATE
        # =================================================

        eyes_closed = average_ear < EAR_THRESHOLD


        if eyes_closed:

            eye_status = "CLOSED"

        else:

            eye_status = "OPEN"


        # =================================================
        # STORE OBSERVATION
        # =================================================

        eye_history.append(
            (
                current_time,
                eyes_closed
            )
        )


        # =================================================
        # CALCULATE PERCLOS
        # =================================================

        perclos = calculate_perclos(
            current_time
        )


        # =================================================
        # DISPLAY COLOR
        # =================================================

        if eyes_closed:

            status_color = (0, 0, 255)

        else:

            status_color = (0, 255, 0)


        # =================================================
        # DISPLAY EAR
        # =================================================

        cv2.putText(
            frame,
            f"EAR: {average_ear:.3f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )


        # =================================================
        # DISPLAY EYE STATUS
        # =================================================

        cv2.putText(
            frame,
            f"Eye Status: {eye_status}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            status_color,
            2
        )


        # =================================================
        # DISPLAY PERCLOS
        # =================================================

        cv2.putText(
            frame,
            f"PERCLOS ({int(PERCLOS_WINDOW)}s): {perclos:.2f}%",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        # =================================================
        # DISPLAY OBSERVATIONS
        # =================================================

        cv2.putText(
            frame,
            f"Samples: {len(eye_history)}",
            (20, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        # =================================================
        # DRAW EYE POINTS
        # =================================================

        for point in right_eye_points:

            cv2.circle(
                frame,
                point,
                3,
                (0, 255, 0),
                -1
            )


        for point in left_eye_points:

            cv2.circle(
                frame,
                point,
                3,
                (0, 255, 0),
                -1
            )


    # =====================================================
    # NO FACE FOUND
    # =====================================================

    else:

        cv2.putText(
            frame,
            "Face not detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # =====================================================
    # DISPLAY
    # =====================================================

    cv2.imshow(
        "Driver Drowsiness AI - PERCLOS",
        frame
    )


    # =====================================================
    # EXIT
    # =====================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# =========================================================
# CLEANUP
# =========================================================

camera.release()

cv2.destroyAllWindows()

landmarker.close()