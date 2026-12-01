import cv2
import json
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/face_landmarker.task"
CONFIG_PATH = "eyes/gaze_calibration_config.json"

SMOOTHING_ALPHA = 0.20

# Number of consecutive frames required
# before accepting a gaze direction.
STABLE_FRAMES_REQUIRED = 5

# Small center tolerance.
# Prevents tiny eye movements from being classified
# as left/right/up/down.
CENTER_MARGIN = 0.025


# ============================================================
# LOAD CALIBRATION
# ============================================================

try:

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

except FileNotFoundError:

    print("Gaze calibration config nahi mili.")
    print("Pehle run karo:")
    print("python eyes\\gaze_calibration.py")
    exit()


CENTER_H = config["center_horizontal"]
CENTER_V = config["center_vertical"]

LEFT_THRESHOLD = config["horizontal_left_threshold"]
RIGHT_THRESHOLD = config["horizontal_right_threshold"]

UP_THRESHOLD = config["vertical_up_threshold"]
DOWN_THRESHOLD = config["vertical_down_threshold"]

HORIZONTAL_MODE = config["horizontal_orientation"]
VERTICAL_MODE = config["vertical_orientation"]


print("=" * 60)
print("PERSONALIZED GAZE CONFIGURATION")
print("=" * 60)

print(f"Center H       : {CENTER_H:.3f}")
print(f"Center V       : {CENTER_V:.3f}")

print(f"Left Threshold : {LEFT_THRESHOLD:.3f}")
print(f"Right Threshold: {RIGHT_THRESHOLD:.3f}")

print(f"Up Threshold   : {UP_THRESHOLD:.3f}")
print(f"Down Threshold : {DOWN_THRESHOLD:.3f}")

print(f"Horizontal Mode: {HORIZONTAL_MODE}")
print(f"Vertical Mode  : {VERTICAL_MODE}")

print("=" * 60)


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
# LANDMARKS
# ============================================================

RIGHT_EYE_LEFT_CORNER = 33
RIGHT_EYE_RIGHT_CORNER = 133

RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145

LEFT_EYE_LEFT_CORNER = 362
LEFT_EYE_RIGHT_CORNER = 263

LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374

RIGHT_IRIS = [468, 469, 470, 471, 472]
LEFT_IRIS = [473, 474, 475, 476, 477]


# ============================================================
# POINT FUNCTION
# ============================================================

def get_point(
    landmark,
    width,
    height
):

    return np.array([
        landmark.x * width,
        landmark.y * height
    ])


# ============================================================
# IRIS CENTER
# ============================================================

def get_iris_center(
    landmarks,
    iris_indexes,
    width,
    height
):

    points = []

    for index in iris_indexes:

        points.append(
            get_point(
                landmarks[index],
                width,
                height
            )
        )

    return np.mean(
        np.array(points),
        axis=0
    )


# ============================================================
# RIGHT EYE
# ============================================================

def calculate_right_eye(
    landmarks,
    width,
    height
):

    left_corner = get_point(
        landmarks[RIGHT_EYE_LEFT_CORNER],
        width,
        height
    )

    right_corner = get_point(
        landmarks[RIGHT_EYE_RIGHT_CORNER],
        width,
        height
    )

    top = get_point(
        landmarks[RIGHT_EYE_TOP],
        width,
        height
    )

    bottom = get_point(
        landmarks[RIGHT_EYE_BOTTOM],
        width,
        height
    )

    iris = get_iris_center(
        landmarks,
        RIGHT_IRIS,
        width,
        height
    )

    eye_width = abs(
        right_corner[0] - left_corner[0]
    )

    eye_height = abs(
        bottom[1] - top[1]
    )

    if eye_width < 1:
        eye_width = 1

    if eye_height < 1:
        eye_height = 1

    horizontal = (
        iris[0]
        - min(
            left_corner[0],
            right_corner[0]
        )
    ) / eye_width

    vertical = (
        iris[1]
        - min(
            top[1],
            bottom[1]
        )
    ) / eye_height

    return horizontal, vertical, iris


# ============================================================
# LEFT EYE
# ============================================================

def calculate_left_eye(
    landmarks,
    width,
    height
):

    left_corner = get_point(
        landmarks[LEFT_EYE_LEFT_CORNER],
        width,
        height
    )

    right_corner = get_point(
        landmarks[LEFT_EYE_RIGHT_CORNER],
        width,
        height
    )

    top = get_point(
        landmarks[LEFT_EYE_TOP],
        width,
        height
    )

    bottom = get_point(
        landmarks[LEFT_EYE_BOTTOM],
        width,
        height
    )

    iris = get_iris_center(
        landmarks,
        LEFT_IRIS,
        width,
        height
    )

    eye_width = abs(
        right_corner[0] - left_corner[0]
    )

    eye_height = abs(
        bottom[1] - top[1]
    )

    if eye_width < 1:
        eye_width = 1

    if eye_height < 1:
        eye_height = 1

    horizontal = (
        iris[0]
        - min(
            left_corner[0],
            right_corner[0]
        )
    ) / eye_width

    vertical = (
        iris[1]
        - min(
            top[1],
            bottom[1]
        )
    ) / eye_height

    return horizontal, vertical, iris


# ============================================================
# GAZE CALCULATION
# ============================================================

def calculate_gaze(
    landmarks,
    width,
    height
):

    right_h, right_v, right_iris = (
        calculate_right_eye(
            landmarks,
            width,
            height
        )
    )

    left_h, left_v, left_iris = (
        calculate_left_eye(
            landmarks,
            width,
            height
        )
    )

    horizontal = (
        right_h + left_h
    ) / 2.0

    vertical = (
        right_v + left_v
    ) / 2.0

    return (
        horizontal,
        vertical,
        right_iris,
        left_iris
    )


# ============================================================
# HORIZONTAL GAZE
# ============================================================

def get_horizontal_gaze(ratio):

    # Calibration detected reversed orientation.
    if HORIZONTAL_MODE == "REVERSED":

        if ratio < RIGHT_THRESHOLD:
            return "GAZE RIGHT"

        elif ratio > LEFT_THRESHOLD:
            return "GAZE LEFT"

        else:
            return "GAZE CENTER"


    else:

        if ratio < LEFT_THRESHOLD:
            return "GAZE LEFT"

        elif ratio > RIGHT_THRESHOLD:
            return "GAZE RIGHT"

        else:
            return "GAZE CENTER"


# ============================================================
# VERTICAL GAZE
# ============================================================

def get_vertical_gaze(ratio):

    # Calibration detected reversed orientation.
    if VERTICAL_MODE == "REVERSED":

        if ratio < DOWN_THRESHOLD:
            return "GAZE DOWN"

        elif ratio > UP_THRESHOLD:
            return "GAZE UP"

        else:
            return "GAZE CENTER"


    else:

        if ratio < UP_THRESHOLD:
            return "GAZE UP"

        elif ratio > DOWN_THRESHOLD:
            return "GAZE DOWN"

        else:
            return "GAZE CENTER"


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("Camera open nahi ho raha.")
    exit()


# ============================================================
# SMOOTHING
# ============================================================

smooth_horizontal = None
smooth_vertical = None


# ============================================================
# STABILITY
# ============================================================

candidate_horizontal = "GAZE CENTER"
stable_horizontal = "GAZE CENTER"

candidate_vertical = "GAZE CENTER"
stable_vertical = "GAZE CENTER"

horizontal_frame_count = 0
vertical_frame_count = 0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()

    if not success:

        print("Camera frame nahi mil raha.")
        break


    height, width = frame.shape[:2]


    # --------------------------------------------------------
    # BGR → RGB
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
    # FACE LANDMARK
    # --------------------------------------------------------

    result = landmarker.detect(mp_image)


    if result.face_landmarks:

        landmarks = result.face_landmarks[0]


        horizontal, vertical, right_iris, left_iris = (
            calculate_gaze(
                landmarks,
                width,
                height
            )
        )


        # ====================================================
        # SMOOTHING
        # ====================================================

        if smooth_horizontal is None:

            smooth_horizontal = horizontal
            smooth_vertical = vertical

        else:

            smooth_horizontal = (
                SMOOTHING_ALPHA
                * horizontal
                +
                (1 - SMOOTHING_ALPHA)
                * smooth_horizontal
            )

            smooth_vertical = (
                SMOOTHING_ALPHA
                * vertical
                +
                (1 - SMOOTHING_ALPHA)
                * smooth_vertical
            )


        # ====================================================
        # RAW GAZE
        # ====================================================

        raw_horizontal = get_horizontal_gaze(
            smooth_horizontal
        )

        raw_vertical = get_vertical_gaze(
            smooth_vertical
        )


        # ====================================================
        # HORIZONTAL STABILITY
        # ====================================================

        if raw_horizontal == candidate_horizontal:

            horizontal_frame_count += 1

        else:

            candidate_horizontal = raw_horizontal
            horizontal_frame_count = 1


        if (
            horizontal_frame_count
            >= STABLE_FRAMES_REQUIRED
        ):

            stable_horizontal = candidate_horizontal


        # ====================================================
        # VERTICAL STABILITY
        # ====================================================

        if raw_vertical == candidate_vertical:

            vertical_frame_count += 1

        else:

            candidate_vertical = raw_vertical
            vertical_frame_count = 1


        if (
            vertical_frame_count
            >= STABLE_FRAMES_REQUIRED
        ):

            stable_vertical = candidate_vertical


        # ====================================================
        # DRAW IRIS
        # ====================================================

        cv2.circle(
            frame,
            (
                int(right_iris[0]),
                int(right_iris[1])
            ),
            4,
            (0, 255, 0),
            -1
        )

        cv2.circle(
            frame,
            (
                int(left_iris[0]),
                int(left_iris[1])
            ),
            4,
            (0, 255, 0),
            -1
        )


        # ====================================================
        # DISPLAY RATIOS
        # ====================================================

        cv2.putText(
            frame,
            f"H Ratio: {smooth_horizontal:.3f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"V Ratio: {smooth_vertical:.3f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )


        # ====================================================
        # DISPLAY HORIZONTAL
        # ====================================================

        cv2.putText(
            frame,
            f"Horizontal: {stable_horizontal}",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )


        # ====================================================
        # DISPLAY VERTICAL
        # ====================================================

        cv2.putText(
            frame,
            f"Vertical: {stable_vertical}",
            (20, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )


        # ====================================================
        # OVERALL GAZE
        # ====================================================

        if (
            stable_horizontal == "GAZE CENTER"
            and
            stable_vertical == "GAZE CENTER"
        ):

            overall_status = "EYE GAZE CENTER"

            status_color = (0, 255, 0)

        else:

            overall_status = "EYE GAZE AWAY"

            status_color = (0, 165, 255)


        cv2.putText(
            frame,
            overall_status,
            (20, 205),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            status_color,
            2
        )


        # ====================================================
        # CENTER BASELINE
        # ====================================================

        cv2.putText(
            frame,
            f"Center H: {CENTER_H:.3f}",
            (20, 245),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            2
        )

        cv2.putText(
            frame,
            f"Center V: {CENTER_V:.3f}",
            (20, 275),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            2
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

        smooth_horizontal = None
        smooth_vertical = None

        candidate_horizontal = "GAZE CENTER"
        stable_horizontal = "GAZE CENTER"

        candidate_vertical = "GAZE CENTER"
        stable_vertical = "GAZE CENTER"

        horizontal_frame_count = 0
        vertical_frame_count = 0


    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(
        "Personalized Eye Gaze Detection",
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