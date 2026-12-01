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

# Head movement thresholds
YAW_THRESHOLD = 15.0
PITCH_THRESHOLD = 15.0

# Smoothing
SMOOTHING_ALPHA = 0.20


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

landmarker = vision.FaceLandmarker.create_from_options(options)


# ============================================================
# DIRECTION FUNCTION
# ============================================================

def get_direction(yaw, pitch):

    if yaw < -YAW_THRESHOLD:
        return "LOOKING RIGHt"

    elif yaw > YAW_THRESHOLD:
        return "LOOKING LEFT"

    elif pitch > PITCH_THRESHOLD:
        return "LOOKING DOWN"

    elif pitch < -PITCH_THRESHOLD:
        return "LOOKING UP"

    else:
        return "FORWARD"


# ============================================================
# MATRIX → EULER ANGLES
# ============================================================

def matrix_to_angles(matrix):

    matrix = np.asarray(matrix, dtype=np.float64)

    # MediaPipe matrix may arrive as 4x4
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
# SMOOTHING VARIABLES
# ============================================================

smooth_yaw = None
smooth_pitch = None
smooth_roll = None


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()

    if not success:
        print("Camera frame nahi mil raha.")
        break


    # --------------------------------------------------------
    # Convert BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # --------------------------------------------------------
    # Face Landmarker
    # --------------------------------------------------------

    result = landmarker.detect(mp_image)


    # --------------------------------------------------------
    # FACE FOUND
    # --------------------------------------------------------

    if result.face_landmarks:

        # First face
        face = result.face_landmarks[0]


        # ----------------------------------------------------
        # Check transformation matrix
        # ----------------------------------------------------

        if result.facial_transformation_matrixes:

            transformation_matrix = (
                result.facial_transformation_matrixes[0]
            )


            # ------------------------------------------------
            # Calculate angles
            # ------------------------------------------------

            yaw, pitch, roll = matrix_to_angles(
                transformation_matrix
            )


            # ------------------------------------------------
            # Smoothing
            # ------------------------------------------------

            if smooth_yaw is None:

                smooth_yaw = yaw
                smooth_pitch = pitch
                smooth_roll = roll

            else:

                smooth_yaw = (
                    SMOOTHING_ALPHA * yaw
                    + (1 - SMOOTHING_ALPHA) * smooth_yaw
                )

                smooth_pitch = (
                    SMOOTHING_ALPHA * pitch
                    + (1 - SMOOTHING_ALPHA) * smooth_pitch
                )

                smooth_roll = (
                    SMOOTHING_ALPHA * roll
                    + (1 - SMOOTHING_ALPHA) * smooth_roll
                )


            # ------------------------------------------------
            # Direction
            # ------------------------------------------------

            direction = get_direction(
                smooth_yaw,
                smooth_pitch
            )


            # ------------------------------------------------
            # Display angles
            # ------------------------------------------------

            cv2.putText(
                frame,
                f"Yaw: {smooth_yaw:.1f} deg",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Pitch: {smooth_pitch:.1f} deg",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Roll: {smooth_roll:.1f} deg",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2
            )


            # ------------------------------------------------
            # Display direction
            # ------------------------------------------------

            cv2.putText(
                frame,
                f"Direction: {direction}",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2
            )


            # ------------------------------------------------
            # Threshold information
            # ------------------------------------------------

            cv2.putText(
                frame,
                f"Yaw Threshold: +/-{YAW_THRESHOLD:.0f} deg",
                (20, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (180, 180, 180),
                2
            )

            cv2.putText(
                frame,
                f"Pitch Threshold: +/-{PITCH_THRESHOLD:.0f} deg",
                (20, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (180, 180, 180),
                2
            )


        else:

            cv2.putText(
                frame,
                "Transformation matrix unavailable",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )


    else:

        # ----------------------------------------------------
        # No face
        # ----------------------------------------------------

        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3
        )

        smooth_yaw = None
        smooth_pitch = None
        smooth_roll = None


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "Head Pose V2",
        frame
    )


    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

camera.release()
cv2.destroyAllWindows()
landmarker.close()