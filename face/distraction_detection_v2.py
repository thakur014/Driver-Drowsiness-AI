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

YAW_THRESHOLD = 15.0
PITCH_THRESHOLD = 15.0

# Continuous non-forward time required
# to classify as a real distraction.
DISTRACTION_DURATION = 1.5

# Number of stable frames required before
# accepting a new direction.
STABLE_FRAMES_REQUIRED = 5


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
    min_tracking_confidence=0.5,
    output_facial_transformation_matrixes=True
)

landmarker = vision.FaceLandmarker.create_from_options(
    options
)


# ============================================================
# DIRECTION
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


# ============================================================
# MATRIX → ANGLES
# ============================================================

def matrix_to_angles(matrix):

    matrix = np.asarray(matrix, dtype=np.float64)

    if matrix.shape == (4, 4):
        rotation = matrix[:3, :3]

    else:
        rotation = matrix.reshape(4, 4)[:3, :3]


    sy = np.sqrt(
        rotation[0, 0] ** 2 +
        rotation[1, 0] ** 2
    )

    singular = sy < 1e-6


    if not singular:

        pitch = np.arctan2(
            rotation[2, 1],
            rotation[2, 2]
        )

        yaw = np.arctan2(
            -rotation[2, 0],
            sy
        )

        roll = np.arctan2(
            rotation[1, 0],
            rotation[0, 0]
        )

    else:

        pitch = np.arctan2(
            -rotation[1, 2],
            rotation[1, 1]
        )

        yaw = np.arctan2(
            -rotation[2, 0],
            sy
        )

        roll = 0.0


    return (
        np.degrees(yaw),
        np.degrees(pitch),
        np.degrees(roll)
    )


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("Camera open nahi ho raha.")
    exit()


# ============================================================
# STATE VARIABLES
# ============================================================

candidate_direction = "FORWARD"
stable_direction = "FORWARD"

candidate_frame_count = 0

distraction_start_time = None

distraction_active = False

distraction_count = 0

current_distraction_duration = 0.0

last_distraction_duration = 0.0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()

    if not success:

        print("Camera frame nahi mil raha.")
        break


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


    # ========================================================
    # FACE DETECTED
    # ========================================================

    if result.face_landmarks:

        if result.facial_transformation_matrixes:

            transformation_matrix = (
                result.facial_transformation_matrixes[0]
            )


            yaw, pitch, roll = matrix_to_angles(
                transformation_matrix
            )


            raw_direction = get_direction(
                yaw,
                pitch
            )


            # =================================================
            # STABLE DIRECTION FILTER
            # =================================================

            if raw_direction == candidate_direction:

                candidate_frame_count += 1

            else:

                candidate_direction = raw_direction
                candidate_frame_count = 1


            if candidate_frame_count >= STABLE_FRAMES_REQUIRED:

                stable_direction = candidate_direction


            # =================================================
            # FORWARD
            # =================================================

            if stable_direction == "FORWARD":

                if distraction_start_time is not None:

                    last_distraction_duration = (
                        current_time -
                        distraction_start_time
                    )


                distraction_start_time = None

                current_distraction_duration = 0.0

                distraction_active = False


            # =================================================
            # NON-FORWARD
            # =================================================

            else:

                if distraction_start_time is None:

                    distraction_start_time = current_time


                current_distraction_duration = (
                    current_time -
                    distraction_start_time
                )


                # =============================================
                # REAL DISTRACTION EVENT
                # =============================================

                if (
                    current_distraction_duration
                    >= DISTRACTION_DURATION
                    and not distraction_active
                ):

                    distraction_active = True

                    distraction_count += 1


            # =================================================
            # DISPLAY ANGLES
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


            # =================================================
            # DIRECTION
            # =================================================

            cv2.putText(
                frame,
                f"Direction: {stable_direction}",
                (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )


            # =================================================
            # DIStraction TIME
            # =================================================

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


            # =================================================
            # THRESHOLD
            # =================================================

            cv2.putText(
                frame,
                f"Event Threshold: "
                f"{DISTRACTION_DURATION:.1f}s",
                (20, 210),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (180, 180, 180),
                2
            )


            # =================================================
            # COUNT
            # =================================================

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

                cv2.putText(
                    frame,
                    "DISTRACTION DETECTED",
                    (20, 295),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    3
                )

            elif stable_direction != "FORWARD":

                cv2.putText(
                    frame,
                    "ATTENTION AWAY",
                    (20, 295),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 165, 255),
                    3
                )

            else:

                cv2.putText(
                    frame,
                    "ATTENTION FORWARD",
                    (20, 295),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    3
                )


        else:

            cv2.putText(
                frame,
                "POSE DATA UNAVAILABLE",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )


    else:

        # =====================================================
        # NO FACE
        # =====================================================

        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3
        )


        # Reset temporary distraction state
        distraction_start_time = None
        current_distraction_duration = 0.0
        distraction_active = False

        candidate_direction = "FORWARD"
        stable_direction = "FORWARD"
        candidate_frame_count = 0


    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(
        "Driver Distraction Detection V2",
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