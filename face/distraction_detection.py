import cv2
import time
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/face_landmarker.task"

# Initial prototype thresholds
# In the final system these will be calibrated/evaluated.
YAW_THRESHOLD = 15.0
PITCH_THRESHOLD = 15.0

# Minimum continuous time away from forward direction
DISTRACTION_DURATION = 1.5

# Small grace period to avoid resetting because of
# tiny head-pose fluctuations.
GRACE_PERIOD = 0.25


# ============================================================
# FACE LANDMARKER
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

landmarker = vision.FaceLandmarker.create_from_options(options)


# ============================================================
# 3D FACE MODEL FOR HEAD POSE
# ============================================================

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),             # Nose
    (0.0, -330.0, -65.0),         # Chin
    (-225.0, 170.0, -135.0),      # Left eye
    (225.0, 170.0, -135.0),       # Right eye
    (-150.0, -150.0, -125.0),     # Left mouth
    (150.0, -150.0, -125.0)       # Right mouth
], dtype=np.float64)


# MediaPipe landmark indexes
NOSE = 1
CHIN = 152
LEFT_EYE = 33
RIGHT_EYE = 263
LEFT_MOUTH = 61
RIGHT_MOUTH = 291


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_direction(yaw, pitch):

    if yaw < -YAW_THRESHOLD:
        return "LOOKING LEFT"

    elif yaw > YAW_THRESHOLD:
        return "LOOKING RIGHT"

    elif pitch > PITCH_THRESHOLD:
        return "LOOKING UP"

    elif pitch < -PITCH_THRESHOLD:
        return "LOOKING DOWN"

    else:
        return "FORWARD"


def calculate_head_pose(landmarks, frame_width, frame_height):

    image_points = np.array([
        (
            landmarks[NOSE].x * frame_width,
            landmarks[NOSE].y * frame_height
        ),

        (
            landmarks[CHIN].x * frame_width,
            landmarks[CHIN].y * frame_height
        ),

        (
            landmarks[LEFT_EYE].x * frame_width,
            landmarks[LEFT_EYE].y * frame_height
        ),

        (
            landmarks[RIGHT_EYE].x * frame_width,
            landmarks[RIGHT_EYE].y * frame_height
        ),

        (
            landmarks[LEFT_MOUTH].x * frame_width,
            landmarks[LEFT_MOUTH].y * frame_height
        ),

        (
            landmarks[RIGHT_MOUTH].x * frame_width,
            landmarks[RIGHT_MOUTH].y * frame_height
        )
    ], dtype=np.float64)


    focal_length = frame_width

    camera_matrix = np.array([
        [focal_length, 0, frame_width / 2],
        [0, focal_length, frame_height / 2],
        [0, 0, 1]
    ], dtype=np.float64)


    dist_coeffs = np.zeros((4, 1))


    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )


    if not success:
        return None


    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)


    # Calculate Euler angles
    sy = np.sqrt(
        rotation_matrix[0, 0] ** 2 +
        rotation_matrix[1, 0] ** 2
    )

    singular = sy < 1e-6


    if not singular:

        pitch = np.arctan2(
            rotation_matrix[2, 1],
            rotation_matrix[2, 2]
        )

        yaw = np.arctan2(
            -rotation_matrix[2, 0],
            sy
        )

        roll = np.arctan2(
            rotation_matrix[1, 0],
            rotation_matrix[0, 0]
        )

    else:

        pitch = np.arctan2(
            -rotation_matrix[1, 2],
            rotation_matrix[1, 1]
        )

        yaw = np.arctan2(
            -rotation_matrix[2, 0],
            sy
        )

        roll = 0


    pitch = np.degrees(pitch)
    yaw = np.degrees(yaw)
    roll = np.degrees(roll)


    return yaw, pitch, roll


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)


# ============================================================
# DISTRACTION STATE
# ============================================================

distraction_start_time = None
last_non_forward_time = None

distraction_active = False

distraction_count = 0

current_distraction_duration = 0.0
last_distraction_duration = 0.0

last_direction = "FORWARD"


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()

    if not success:
        print("Camera open nahi ho raha.")
        break


    frame_height, frame_width = frame.shape[:2]


    # --------------------------------------------------------
    # MediaPipe
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = landmarker.detect(mp_image)


    current_time = time.time()


    if result.face_landmarks:

        landmarks = result.face_landmarks[0]


        pose = calculate_head_pose(
            landmarks,
            frame_width,
            frame_height
        )


        if pose is not None:

            yaw, pitch, roll = pose


            direction = get_direction(
                yaw,
                pitch
            )


            # =================================================
            # FORWARD
            # =================================================

            if direction == "FORWARD":

                last_non_forward_time = None


                if distraction_start_time is not None:

                    # If distraction was active,
                    # save its duration.
                    if distraction_active:

                        last_distraction_duration = (
                            current_time -
                            distraction_start_time
                        )


                    distraction_start_time = None
                    distraction_active = False


                current_distraction_duration = 0.0


            # =================================================
            # NON-FORWARD
            # =================================================

            else:

                # Start timer when driver first looks away
                if distraction_start_time is None:

                    distraction_start_time = current_time

                    last_non_forward_time = current_time


                else:

                    last_non_forward_time = current_time


                current_distraction_duration = (
                    current_time -
                    distraction_start_time
                )


                # ------------------------------------------------
                # DISTRACTION EVENT
                # ------------------------------------------------

                if (
                    current_distraction_duration
                    >= DISTRACTION_DURATION
                    and not distraction_active
                ):

                    distraction_active = True

                    distraction_count += 1


            last_direction = direction


            # =================================================
            # DISPLAY
            # =================================================

            cv2.putText(
                frame,
                f"Yaw: {yaw:.1f} deg",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Pitch: {pitch:.1f} deg",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Roll: {roll:.1f} deg",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )


            cv2.putText(
                frame,
                f"Direction: {direction}",
                (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )


            cv2.putText(
                frame,
                f"Distraction Time: "
                f"{current_distraction_duration:.2f}s",
                (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


            cv2.putText(
                frame,
                f"Threshold: "
                f"{DISTRACTION_DURATION:.1f}s",
                (20, 210),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (200, 200, 200),
                2
            )


            cv2.putText(
                frame,
                f"Distraction Count: "
                f"{distraction_count}",
                (20, 245),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


            # =================================================
            # STATUS
            # =================================================

            if distraction_active:

                status = "DISTRACTION DETECTED"

                cv2.putText(
                    frame,
                    status,
                    (20, 295),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    3
                )

            elif direction != "FORWARD":

                status = "ATTENTION AWAY"

                cv2.putText(
                    frame,
                    status,
                    (20, 295),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 165, 255),
                    3
                )

            else:

                status = "ATTENTION FORWARD"

                cv2.putText(
                    frame,
                    status,
                    (20, 295),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    3
                )


    else:

        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3
        )


    # =========================================================
    # EXIT
    # =========================================================

    cv2.imshow(
        "Driver Distraction Detection",
        frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

camera.release()
cv2.destroyAllWindows()
landmarker.close()