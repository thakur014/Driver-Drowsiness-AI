import cv2
import math
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/face_landmarker.task"


# ============================================================
# MEDIAPIPE SETUP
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

    landmarker.close()

    exit()


# ============================================================
# 3D FACE MODEL POINTS
# ============================================================

# Generic 3D reference face model.
#
# Coordinates are approximate relative facial positions.
# They are used together with corresponding MediaPipe
# 2D landmarks for solvePnP.

MODEL_POINTS = np.array([
    
    # Nose tip
    (0.0, 0.0, 0.0),

    # Chin
    (0.0, -330.0, -65.0),

    # Left eye outer corner
    (-225.0, 170.0, -135.0),

    # Right eye outer corner
    (225.0, 170.0, -135.0),

    # Left mouth corner
    (-150.0, -150.0, -125.0),

    # Right mouth corner
    (150.0, -150.0, -125.0)

], dtype=np.float64)


# ============================================================
# MEDIAPIPE LANDMARK INDICES
# ============================================================

# Nose tip
NOSE = 1

# Chin
CHIN = 152

# Eye corners
LEFT_EYE = 33
RIGHT_EYE = 263

# Mouth corners
LEFT_MOUTH = 61
RIGHT_MOUTH = 291


LANDMARK_IDS = [
    NOSE,
    CHIN,
    LEFT_EYE,
    RIGHT_EYE,
    LEFT_MOUTH,
    RIGHT_MOUTH
]


# ============================================================
# HEAD POSE FUNCTION
# ============================================================

def calculate_head_pose(
    face_landmarks,
    frame_width,
    frame_height
):

    image_points = []

    for index in LANDMARK_IDS:

        landmark = face_landmarks[index]

        x = landmark.x * frame_width
        y = landmark.y * frame_height

        image_points.append(
            (x, y)
        )


    image_points = np.array(
        image_points,
        dtype=np.float64
    )


    # ========================================================
    # CAMERA MATRIX
    # ========================================================

    # Approximate camera intrinsics for webcam prototype.
    #
    # Later we can replace this with actual camera
    # calibration for higher accuracy.

    focal_length = frame_width

    center = (
        frame_width / 2,
        frame_height / 2
    )


    camera_matrix = np.array([

        [
            focal_length,
            0,
            center[0]
        ],

        [
            0,
            focal_length,
            center[1]
        ],

        [
            0,
            0,
            1
        ]

    ], dtype=np.float64)


    # ========================================================
    # DISTORTION
    # ========================================================

    dist_coeffs = np.zeros(
        (4, 1),
        dtype=np.float64
    )


    # ========================================================
    # SOLVE PNP
    # ========================================================

    success, rotation_vector, translation_vector = cv2.solvePnP(

        MODEL_POINTS,

        image_points,

        camera_matrix,

        dist_coeffs,

        flags=cv2.SOLVEPNP_ITERATIVE
    )


    if not success:

        return None


    # ========================================================
    # ROTATION VECTOR → ROTATION MATRIX
    # ========================================================

    rotation_matrix, _ = cv2.Rodrigues(
        rotation_vector
    )


    # ========================================================
    # EULER ANGLES
    # ========================================================

    sy = math.sqrt(
        rotation_matrix[0, 0] ** 2 +
        rotation_matrix[1, 0] ** 2
    )


    singular = sy < 1e-6


    if not singular:

        x_angle = math.atan2(
            rotation_matrix[2, 1],
            rotation_matrix[2, 2]
        )

        y_angle = math.atan2(
            -rotation_matrix[2, 0],
            sy
        )

        z_angle = math.atan2(
            rotation_matrix[1, 0],
            rotation_matrix[0, 0]
        )

    else:

        x_angle = math.atan2(
            rotation_matrix[2, 1],
            rotation_matrix[2, 2]
        )

        y_angle = math.atan2(
            -rotation_matrix[2, 0],
            sy
        )

        z_angle = 0


    pitch = math.degrees(
        x_angle
    )

    yaw = math.degrees(
        y_angle
    )

    roll = math.degrees(
        z_angle
    )


    return yaw, pitch, roll, image_points


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()


    if not success:

        print("Camera frame nahi mil raha.")

        break


    # --------------------------------------------------------
    # FRAME SIZE
    # --------------------------------------------------------

    height, width, _ = frame.shape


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
    # LANDMARK DETECTION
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


        pose = calculate_head_pose(

            face_landmarks,

            width,

            height

        )


        if pose is not None:

            yaw, pitch, roll, image_points = pose


            # =================================================
            # DISPLAY ANGLES
            # =================================================

            cv2.putText(

                frame,

                f"Yaw: {yaw:.1f} deg",

                (30, 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 0),

                2
            )


            cv2.putText(

                frame,

                f"Pitch: {pitch:.1f} deg",

                (30, 75),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 0),

                2
            )


            cv2.putText(

                frame,

                f"Roll: {roll:.1f} deg",

                (30, 110),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 0),

                2
            )


            # =================================================
            # DRAW POSE POINTS
            # =================================================

            for point in image_points:

                x = int(point[0])
                y = int(point[1])

                cv2.circle(

                    frame,

                    (x, y),

                    5,

                    (0, 255, 255),

                    -1

                )


            # =================================================
            # BASIC DIRECTION DISPLAY
            # =================================================

            if yaw < -15:

                direction = "LOOKING LEFT"

            elif yaw > 15:

                direction = "LOOKING RIGHT"

            elif pitch < 15:

                direction = "LOOKING DOWN"

            elif pitch > -15:

                direction = "LOOKING UP"

            else:

                direction = "FORWARD"


            cv2.putText(

                frame,

                f"Direction: {direction}",

                (30, 150),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 255),

                2
            )


    else:

        cv2.putText(

            frame,

            "FACE NOT DETECTED",

            (30, 40),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            (0, 0, 255),

            2
        )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(

        "Head Pose Detection",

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