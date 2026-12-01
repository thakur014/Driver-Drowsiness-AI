import cv2
import json
import time
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/face_landmarker.task"

CONFIG_PATH = "eyes/gaze_calibration_config.json"

WARMUP_SECONDS = 2.0
COLLECTION_SECONDS = 4.0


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
# HELPER FUNCTIONS
# ============================================================

def get_point(landmark, width, height):

    return np.array([
        landmark.x * width,
        landmark.y * height
    ])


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
        iris[0] - min(
            left_corner[0],
            right_corner[0]
        )
    ) / eye_width

    vertical = (
        iris[1] - min(
            top[1],
            bottom[1]
        )
    ) / eye_height

    return horizontal, vertical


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
        iris[0] - min(
            left_corner[0],
            right_corner[0]
        )
    ) / eye_width

    vertical = (
        iris[1] - min(
            top[1],
            bottom[1]
        )
    ) / eye_height

    return horizontal, vertical


# ============================================================
# BOTH EYES
# ============================================================

def calculate_gaze(
    landmarks,
    width,
    height
):

    right_h, right_v = calculate_right_eye(
        landmarks,
        width,
        height
    )

    left_h, left_v = calculate_left_eye(
        landmarks,
        width,
        height
    )

    horizontal = (
        right_h + left_h
    ) / 2.0

    vertical = (
        right_v + left_v
    ) / 2.0

    return horizontal, vertical


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("Camera open nahi ho raha.")
    exit()


# ============================================================
# CALIBRATION PHASES
# ============================================================

phases = [
    (
        "CENTER",
        "Seedha camera me dekho"
    ),
    (
        "LEFT",
        "Sir seedha rakho, sirf aankhon se LEFT dekho"
    ),
    (
        "RIGHT",
        "Sir seedha rakho, sirf aankhon se RIGHT dekho"
    ),
    (
        "UP",
        "Sir seedha rakho, sirf aankhon se UP dekho"
    ),
    (
        "DOWN",
        "Sir seedha rakho, sirf aankhon se DOWN dekho"
    )
]


# ============================================================
# STORAGE
# ============================================================

data = {
    "CENTER": [],
    "LEFT": [],
    "RIGHT": [],
    "UP": [],
    "DOWN": []
}


# ============================================================
# CALIBRATION LOOP
# ============================================================

for phase_name, instruction in phases:

    print()
    print("=" * 60)
    print(f"CALIBRATION: {phase_name}")
    print(instruction)
    print("=" * 60)


    start_time = time.time()

    collecting = False

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera frame nahi mil raha.")
            break


        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = landmarker.detect(mp_image)

        elapsed = time.time() - start_time


        # ----------------------------------------------------
        # WARMUP
        # ----------------------------------------------------

        if elapsed < WARMUP_SECONDS:

            remaining = (
                WARMUP_SECONDS - elapsed
            )

            status_text = (
                f"Get Ready... "
                f"{remaining:.1f}s"
            )


        # ----------------------------------------------------
        # COLLECTION
        # ----------------------------------------------------

        elif elapsed < (
            WARMUP_SECONDS +
            COLLECTION_SECONDS
        ):

            collecting = True

            remaining = (
                WARMUP_SECONDS +
                COLLECTION_SECONDS -
                elapsed
            )

            status_text = (
                f"Collecting... "
                f"{remaining:.1f}s"
            )


            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                horizontal, vertical = (
                    calculate_gaze(
                        landmarks,
                        width,
                        height
                    )
                )

                data[phase_name].append(
                    (
                        horizontal,
                        vertical
                    )
                )

        else:

            break


        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"PHASE: {phase_name}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            instruction,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            status_text,
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Keep your HEAD straight",
            (20, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            2
        )

        cv2.imshow(
            "Gaze Calibration",
            frame
        )


        if cv2.waitKey(1) & 0xFF == ord("q"):

            camera.release()
            cv2.destroyAllWindows()
            landmarker.close()
            exit()


# ============================================================
# CAMERA CLOSE
# ============================================================

camera.release()
cv2.destroyAllWindows()


# ============================================================
# VALIDATE DATA
# ============================================================

print()
print("=" * 60)
print("CALIBRATION DATA")
print("=" * 60)

for phase in data:

    print(
        f"{phase}: "
        f"{len(data[phase])} samples"
    )


for phase in data:

    if len(data[phase]) < 20:

        print()
        print(
            f"Calibration failed for {phase}."
        )

        print(
            "Enough samples nahi mile."
        )

        landmarker.close()
        exit()


# ============================================================
# CONVERT TO NUMPY
# ============================================================

center = np.array(
    data["CENTER"],
    dtype=np.float64
)

left = np.array(
    data["LEFT"],
    dtype=np.float64
)

right = np.array(
    data["RIGHT"],
    dtype=np.float64
)

up = np.array(
    data["UP"],
    dtype=np.float64
)

down = np.array(
    data["DOWN"],
    dtype=np.float64
)


# ============================================================
# MEANS
# ============================================================

center_h = np.mean(center[:, 0])
center_v = np.mean(center[:, 1])

left_h = np.mean(left[:, 0])
right_h = np.mean(right[:, 0])

up_v = np.mean(up[:, 1])
down_v = np.mean(down[:, 1])


# ============================================================
# STANDARD DEVIATIONS
# ============================================================

center_h_std = np.std(center[:, 0])
center_v_std = np.std(center[:, 1])


# ============================================================
# DETERMINE HORIZONTAL ORIENTATION
# ============================================================

if left_h < right_h:

    horizontal_orientation = "NORMAL"

    left_threshold = (
        center_h + left_h
    ) / 2.0

    right_threshold = (
        center_h + right_h
    ) / 2.0

else:

    horizontal_orientation = "REVERSED"

    left_threshold = (
        center_h + left_h
    ) / 2.0

    right_threshold = (
        center_h + right_h
    ) / 2.0


# ============================================================
# VERTICAL THRESHOLDS
# ============================================================

if up_v < down_v:

    vertical_orientation = "NORMAL"

else:

    vertical_orientation = "REVERSED"


up_threshold = (
    center_v + up_v
) / 2.0

down_threshold = (
    center_v + down_v
) / 2.0


# ============================================================
# QUALITY CHECK
# ============================================================

horizontal_gap = abs(
    right_h - left_h
)

vertical_gap = abs(
    down_v - up_v
)


if (
    horizontal_gap >= 0.08
    and vertical_gap >= 0.05
    and center_h_std < 0.08
    and center_v_std < 0.08
):

    quality = "GOOD"

elif (
    horizontal_gap >= 0.05
    and vertical_gap >= 0.03
):

    quality = "REVIEW"

else:

    quality = "POOR"


# ============================================================
# CONFIG
# ============================================================

config = {

    "center_horizontal": round(
        float(center_h),
        4
    ),

    "center_vertical": round(
        float(center_v),
        4
    ),

    "left_horizontal": round(
        float(left_h),
        4
    ),

    "right_horizontal": round(
        float(right_h),
        4
    ),

    "up_vertical": round(
        float(up_v),
        4
    ),

    "down_vertical": round(
        float(down_v),
        4
    ),

    "horizontal_left_threshold": round(
        float(left_threshold),
        4
    ),

    "horizontal_right_threshold": round(
        float(right_threshold),
        4
    ),

    "vertical_up_threshold": round(
        float(up_threshold),
        4
    ),

    "vertical_down_threshold": round(
        float(down_threshold),
        4
    ),

    "horizontal_orientation":
        horizontal_orientation,

    "vertical_orientation":
        vertical_orientation,

    "center_horizontal_std": round(
        float(center_h_std),
        4
    ),

    "center_vertical_std": round(
        float(center_v_std),
        4
    ),

    "quality": quality
}


# ============================================================
# SAVE CONFIG
# ============================================================

with open(
    CONFIG_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 60)
print("GAZE CALIBRATION COMPLETE")
print("=" * 60)

print()

print(
    f"Center Horizontal : "
    f"{center_h:.3f}"
)

print(
    f"Center Vertical   : "
    f"{center_v:.3f}"
)

print()

print(
    f"Left Mean         : "
    f"{left_h:.3f}"
)

print(
    f"Right Mean        : "
    f"{right_h:.3f}"
)

print()

print(
    f"Up Mean           : "
    f"{up_v:.3f}"
)

print(
    f"Down Mean         : "
    f"{down_v:.3f}"
)

print()

print(
    f"Left Threshold    : "
    f"{left_threshold:.3f}"
)

print(
    f"Right Threshold   : "
    f"{right_threshold:.3f}"
)

print()

print(
    f"Up Threshold      : "
    f"{up_threshold:.3f}"
)

print(
    f"Down Threshold    : "
    f"{down_threshold:.3f}"
)

print()

print(
    f"Horizontal Mode   : "
    f"{horizontal_orientation}"
)

print(
    f"Vertical Mode     : "
    f"{vertical_orientation}"
)

print()

print(
    f"Calibration Quality: "
    f"{quality}"
)

print()

print(
    f"Config saved to: "
    f"{CONFIG_PATH}"
)

print("=" * 60)


landmarker.close()