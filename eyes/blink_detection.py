import cv2
import mediapipe as mp
import math
import time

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

# Temporary calibration threshold.
# Final threshold hum baad me data se decide karenge.

EAR_THRESHOLD = ADAPTIVE_EAR_THRESHOLD

# Itni duration se zyada eye closed rahe
# to usse normal blink se alag treat karenge.

LONG_CLOSURE_TIME = 0.80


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

    ear = (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)

    return ear


# =========================================================
# STATE VARIABLES
# =========================================================

eyes_closed = False

closure_start_time = None

blink_count = 0

long_closure_count = 0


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

        current_time = time.perf_counter()

        if average_ear < EAR_THRESHOLD:

            # ---------------------------------------------
            # EYES CLOSED
            # ---------------------------------------------

            if not eyes_closed:

                eyes_closed = True

                closure_start_time = current_time


            closure_duration = (
                current_time - closure_start_time
            )

            eye_status = "CLOSED"


        else:

            # ---------------------------------------------
            # EYES OPEN
            # ---------------------------------------------

            if eyes_closed:

                closure_duration = (
                    current_time - closure_start_time
                )

                # -----------------------------------------
                # NORMAL BLINK
                # -----------------------------------------

                if closure_duration < LONG_CLOSURE_TIME:

                    blink_count += 1


                # -----------------------------------------
                # LONG EYE CLOSURE
                # -----------------------------------------

                else:

                    long_closure_count += 1


            eyes_closed = False

            closure_start_time = None

            closure_duration = 0.0

            eye_status = "OPEN"


        # =================================================
        # EYE STATUS DISPLAY
        # =================================================

        if eye_status == "OPEN":

            status_color = (0, 255, 0)

        else:

            status_color = (0, 0, 255)


        cv2.putText(
            frame,
            f"EAR: {average_ear:.3f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )


        cv2.putText(
            frame,
            f"Eye Status: {eye_status}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            status_color,
            2
        )


        cv2.putText(
            frame,
            f"Closure: {closure_duration:.2f} sec",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        cv2.putText(
            frame,
            f"Blinks: {blink_count}",
            (20, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        cv2.putText(
            frame,
            f"Long Closures: {long_closure_count}",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 150, 0),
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
    # SHOW CAMERA
    # =====================================================

    cv2.imshow(
        "Driver Drowsiness AI - Blink Detection",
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