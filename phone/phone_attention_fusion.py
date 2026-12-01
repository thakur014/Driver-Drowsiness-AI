import cv2
import math
import time
import json
import mediapipe as mp
from ultralytics import YOLO


# =========================================================
# PHONE + HEAD + GAZE ATTENTION FUSION
# Driver Drowsiness & Distraction Intelligence System
# =========================================================


# =========================================================
# 1. PATHS
# =========================================================

FACE_MODEL_PATH = "models/face_landmarker.task"
HAND_MODEL_PATH = "models/hand_landmarker.task"
GAZE_CONFIG_PATH = "eyes/gaze_calibration_config.json"


# =========================================================
# 2. SETTINGS
# =========================================================

PHONE_CONFIDENCE = 0.35

# Hand near phone
NEAR_DISTANCE_THRESHOLD = 0.35

# Hand contact duration
CONTACT_DURATION_THRESHOLD = 0.8

# Head distraction
HEAD_YAW_THRESHOLD = 15.0
HEAD_PITCH_THRESHOLD = 15.0

# Gaze stabilization
GAZE_STABLE_FRAMES = 5

# Final sustained attention condition
ATTENTION_DURATION_THRESHOLD = 1.5


# =========================================================
# 3. LOAD YOLO
# =========================================================

phone_model = YOLO("yolo26n.pt")


# =========================================================
# 4. MEDIAPIPE SETUP
# =========================================================

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode

FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions


# ---------------------------------------------------------
# Face Landmarker
# ---------------------------------------------------------

face_options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=FACE_MODEL_PATH
    ),
    running_mode=RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_facial_transformation_matrixes=True
)


face_detector = FaceLandmarker.create_from_options(
    face_options
)


# ---------------------------------------------------------
# Hand Landmarker
# ---------------------------------------------------------

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=HAND_MODEL_PATH
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


hand_detector = HandLandmarker.create_from_options(
    hand_options
)


# =========================================================
# 5. LOAD GAZE CALIBRATION
# =========================================================

try:

    with open(
        GAZE_CONFIG_PATH,
        "r"
    ) as file:

        gaze_config = json.load(file)

except Exception as error:

    print("WARNING: Gaze calibration config load nahi hua.")

    print(error)

    gaze_config = {}


CENTER_H = gaze_config.get(
    "center_horizontal",
    0.547
)

CENTER_V = gaze_config.get(
    "center_vertical",
    0.423
)

LEFT_THRESHOLD = gaze_config.get(
    "left_threshold",
    0.598
)

RIGHT_THRESHOLD = gaze_config.get(
    "right_threshold",
    0.480
)

UP_THRESHOLD = gaze_config.get(
    "up_threshold",
    0.411
)

DOWN_THRESHOLD = gaze_config.get(
    "down_threshold",
    0.346
)

HORIZONTAL_MODE = gaze_config.get(
    "horizontal_mode",
    "REVERSED"
)

VERTICAL_MODE = gaze_config.get(
    "vertical_mode",
    "REVERSED"
)


# =========================================================
# 6. LANDMARK INDEXES
# =========================================================

# Iris
RIGHT_IRIS = [468, 469, 470, 471, 472]
LEFT_IRIS = [473, 474, 475, 476, 477]

# Right eye
RIGHT_EYE_LEFT = 33
RIGHT_EYE_RIGHT = 133
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145

# Left eye
LEFT_EYE_LEFT = 362
LEFT_EYE_RIGHT = 263
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374


# =========================================================
# 7. HELPER FUNCTIONS
# =========================================================

def distance(
    p1,
    p2
):

    return math.sqrt(
        (p2[0] - p1[0]) ** 2
        +
        (p2[1] - p1[1]) ** 2
    )


def rectangle_diagonal(
    x1,
    y1,
    x2,
    y2
):

    return math.sqrt(
        (x2 - x1) ** 2
        +
        (y2 - y1) ** 2
    )


def point_to_rectangle_distance(
    px,
    py,
    x1,
    y1,
    x2,
    y2
):

    closest_x = max(
        x1,
        min(px, x2)
    )

    closest_y = max(
        y1,
        min(py, y2)
    )

    return math.sqrt(
        (px - closest_x) ** 2
        +
        (py - closest_y) ** 2
    )


def iris_center(
    landmarks,
    indexes,
    width,
    height
):

    x = 0
    y = 0

    for index in indexes:

        x += landmarks[index].x * width
        y += landmarks[index].y * height

    count = len(indexes)

    return (
        x / count,
        y / count
    )


def get_point(
    landmarks,
    index,
    width,
    height
):

    return (
        landmarks[index].x * width,
        landmarks[index].y * height
    )


# =========================================================
# 8. HEAD POSE
# =========================================================

def calculate_head_pose(
    matrix
):

    try:

        m = matrix

        # Rotation matrix elements

        r00 = m[0][0]
        r10 = m[1][0]
        r20 = m[2][0]

        r21 = m[2][1]
        r22 = m[2][2]


        # Yaw
        yaw = math.degrees(
            math.atan2(
                -r20,
                math.sqrt(
                    r00 * r00 +
                    r10 * r10
                )
            )
        )


        # Pitch
        pitch = math.degrees(
            math.atan2(
                r21,
                r22
            )
        )


        # Roll
        roll = math.degrees(
            math.atan2(
                r10,
                r00
            )
        )


        return yaw, pitch, roll

    except Exception:

        return 0.0, 0.0, 0.0


# =========================================================
# 9. GAZE CALCULATION
# =========================================================

def calculate_gaze(
    landmarks,
    width,
    height
):

    # -----------------------------------------------------
    # Iris centers
    # -----------------------------------------------------

    right_iris = iris_center(
        landmarks,
        RIGHT_IRIS,
        width,
        height
    )

    left_iris = iris_center(
        landmarks,
        LEFT_IRIS,
        width,
        height
    )


    # -----------------------------------------------------
    # Right eye
    # -----------------------------------------------------

    right_left = get_point(
        landmarks,
        RIGHT_EYE_LEFT,
        width,
        height
    )

    right_right = get_point(
        landmarks,
        RIGHT_EYE_RIGHT,
        width,
        height
    )

    right_top = get_point(
        landmarks,
        RIGHT_EYE_TOP,
        width,
        height
    )

    right_bottom = get_point(
        landmarks,
        RIGHT_EYE_BOTTOM,
        width,
        height
    )


    # -----------------------------------------------------
    # Left eye
    # -----------------------------------------------------

    left_left = get_point(
        landmarks,
        LEFT_EYE_LEFT,
        width,
        height
    )

    left_right = get_point(
        landmarks,
        LEFT_EYE_RIGHT,
        width,
        height
    )

    left_top = get_point(
        landmarks,
        LEFT_EYE_TOP,
        width,
        height
    )

    left_bottom = get_point(
        landmarks,
        LEFT_EYE_BOTTOM,
        width,
        height
    )


    # -----------------------------------------------------
    # Horizontal ratios
    # -----------------------------------------------------

    right_width = distance(
        right_left,
        right_right
    )

    left_width = distance(
        left_left,
        left_right
    )


    if right_width == 0 or left_width == 0:

        return 0.5, 0.5


    right_h = (
        right_iris[0] -
        right_left[0]
    ) / right_width


    left_h = (
        left_iris[0] -
        left_left[0]
    ) / left_width


    horizontal_ratio = (
        right_h +
        left_h
    ) / 2.0


    # -----------------------------------------------------
    # Vertical ratios
    # -----------------------------------------------------

    right_height = distance(
        right_top,
        right_bottom
    )

    left_height = distance(
        left_top,
        left_bottom
    )


    if right_height == 0 or left_height == 0:

        return horizontal_ratio, 0.5


    right_v = (
        right_iris[1] -
        right_top[1]
    ) / right_height


    left_v = (
        left_iris[1] -
        left_top[1]
    ) / left_height


    vertical_ratio = (
        right_v +
        left_v
    ) / 2.0


    return (
        horizontal_ratio,
        vertical_ratio
    )


# =========================================================
# 10. GAZE CLASSIFICATION
# =========================================================

def classify_gaze(
    h_ratio,
    v_ratio
):

    # -----------------------------------------------------
    # Horizontal
    # -----------------------------------------------------

    if HORIZONTAL_MODE == "REVERSED":

        if h_ratio <= RIGHT_THRESHOLD:

            horizontal = "RIGHT"

        elif h_ratio >= LEFT_THRESHOLD:

            horizontal = "LEFT"

        else:

            horizontal = "CENTER"

    else:

        if h_ratio <= RIGHT_THRESHOLD:

            horizontal = "LEFT"

        elif h_ratio >= LEFT_THRESHOLD:

            horizontal = "RIGHT"

        else:

            horizontal = "CENTER"


    # -----------------------------------------------------
    # Vertical
    # -----------------------------------------------------

    if VERTICAL_MODE == "REVERSED":

        if v_ratio <= DOWN_THRESHOLD:

            vertical = "DOWN"

        elif v_ratio < UP_THRESHOLD:

            vertical = "UP"

        else:

            vertical = "CENTER"

    else:

        if v_ratio <= DOWN_THRESHOLD:

            vertical = "UP"

        elif v_ratio >= UP_THRESHOLD:

            vertical = "DOWN"

        else:

            vertical = "CENTER"


    return horizontal, vertical


# =========================================================
# 11. CAMERA
# =========================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print("ERROR: Camera open nahi ho raha.")

    exit()


# =========================================================
# 12. TEMPORAL VARIABLES
# =========================================================

phone_near_start = None

phone_contact_start = None

attention_start = None

previous_gaze = None

gaze_stable_count = 0

phone_interaction_events = 0

attention_events = 0


# =========================================================
# 13. START
# =========================================================

print("=" * 70)

print("PHONE + HEAD + GAZE ATTENTION FUSION")

print("=" * 70)

print("Press Q to quit")

print("=" * 70)


# =========================================================
# 14. MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()


    if not ret:

        break


    height, width = frame.shape[:2]

    current_time = time.time()


    # =====================================================
    # A. PHONE DETECTION
    # =====================================================

    phone_results = phone_model.predict(
        source=frame,
        conf=PHONE_CONFIDENCE,
        verbose=False
    )


    phone_boxes = []


    for result in phone_results:

        for box in result.boxes:

            class_id = int(
                box.cls[0]
            )

            confidence = float(
                box.conf[0]
            )

            class_name = result.names[
                class_id
            ]


            if class_name.lower() == "cell phone":

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )


                phone_boxes.append(
                    (
                        x1,
                        y1,
                        x2,
                        y2,
                        confidence
                    )
                )


    # =====================================================
    # B. HAND DETECTION
    # =====================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    hand_result = hand_detector.detect(
        mp_image
    )


    hand_points = []


    for landmarks in hand_result.hand_landmarks:

        thumb = get_point(
            landmarks,
            4,
            width,
            height
        )

        index = get_point(
            landmarks,
            8,
            width,
            height
        )


        hand_points.append(
            thumb
        )

        hand_points.append(
            index
        )


    # =====================================================
    # C. HAND ↔ PHONE
    # =====================================================

    hand_near_phone = False

    hand_on_phone = False

    nearest_distance = None


    if (
        phone_boxes
        and hand_points
    ):

        for phone in phone_boxes:

            x1, y1, x2, y2, confidence = phone


            diagonal = rectangle_diagonal(
                x1,
                y1,
                x2,
                y2
            )


            if diagonal <= 0:

                continue


            for px, py in hand_points:

                d = point_to_rectangle_distance(
                    px,
                    py,
                    x1,
                    y1,
                    x2,
                    y2
                )


                normalized = (
                    d / diagonal
                )


                if (
                    nearest_distance is None
                    or normalized
                    < nearest_distance
                ):

                    nearest_distance = normalized


                # Direct contact / overlap
                if (
                    x1 <= px <= x2
                    and
                    y1 <= py <= y2
                ):

                    hand_on_phone = True


    if (
        nearest_distance is not None
        and
        nearest_distance
        <= NEAR_DISTANCE_THRESHOLD
    ):

        hand_near_phone = True


    # =====================================================
    # D. PHONE TEMPORAL
    # =====================================================

    if hand_near_phone:

        if phone_near_start is None:

            phone_near_start = current_time


        phone_near_duration = (
            current_time -
            phone_near_start
        )

    else:

        phone_near_start = None

        phone_near_duration = 0.0


    # -----------------------------------------------------
    # Contact duration
    # -----------------------------------------------------

    if hand_on_phone:

        if phone_contact_start is None:

            phone_contact_start = current_time


        phone_contact_duration = (
            current_time -
            phone_contact_start
        )

    else:

        phone_contact_start = None

        phone_contact_duration = 0.0


    # =====================================================
    # E. FACE DETECTION
    # =====================================================

    face_result = face_detector.detect(
        mp_image
    )


    yaw = 0.0

    pitch = 0.0

    roll = 0.0

    gaze_horizontal = "UNKNOWN"

    gaze_vertical = "UNKNOWN"

    gaze_direction = "UNKNOWN"


    if (
        face_result.face_landmarks
    ):

        face_landmarks = (
            face_result.face_landmarks[0]
        )


        # -------------------------------------------------
        # HEAD POSE
        # -------------------------------------------------

        if (
            face_result
            .facial_transformation_matrixes
        ):

            matrix = (
                face_result
                .facial_transformation_matrixes[0]
            )


            yaw, pitch, roll = (
                calculate_head_pose(
                    matrix
                )
            )


        # -------------------------------------------------
        # GAZE
        # -------------------------------------------------

        h_ratio, v_ratio = (
            calculate_gaze(
                face_landmarks,
                width,
                height
            )
        )


        raw_horizontal, raw_vertical = (
            classify_gaze(
                h_ratio,
                v_ratio
            )
        )


        current_gaze = (
            raw_horizontal,
            raw_vertical
        )


        # -------------------------------------------------
        # Stable gaze
        # -------------------------------------------------

        if current_gaze == previous_gaze:

            gaze_stable_count += 1

        else:

            gaze_stable_count = 0

            previous_gaze = current_gaze


        if (
            gaze_stable_count
            >= GAZE_STABLE_FRAMES
        ):

            gaze_horizontal = raw_horizontal

            gaze_vertical = raw_vertical

            if (
                gaze_horizontal == "CENTER"
                and
                gaze_vertical == "CENTER"
            ):

                gaze_direction = "CENTER"

            elif gaze_vertical != "CENTER":

                gaze_direction = gaze_vertical

            else:

                gaze_direction = gaze_horizontal


    # =====================================================
    # F. HEAD ATTENTION
    # =====================================================

    head_away = (
        abs(yaw) >= HEAD_YAW_THRESHOLD
        or
        abs(pitch) >= HEAD_PITCH_THRESHOLD
    )


    # =====================================================
    # G. GAZE ATTENTION
    # =====================================================

    gaze_away = (
        gaze_direction != "CENTER"
        and
        gaze_direction != "UNKNOWN"
    )


    # =====================================================
    # H. PHONE INTERACTION
    # =====================================================

    phone_interaction = (
        hand_on_phone
        and
        phone_contact_duration
        >= CONTACT_DURATION_THRESHOLD
    )


    # =====================================================
    # I. MULTI-EVIDENCE ATTENTION
    # =====================================================

    # Strong pattern:
    #
    # Phone interaction
    # +
    # head away OR gaze away
    #
    # We intentionally DON'T call it final
    # distraction yet.

    attention_evidence = (
        phone_interaction
        and
        (
            head_away
            or
            gaze_away
        )
    )


    # =====================================================
    # J. ATTENTION TEMPORAL
    # =====================================================

    if attention_evidence:

        if attention_start is None:

            attention_start = current_time


        attention_duration = (
            current_time -
            attention_start
        )

    else:

        attention_start = None

        attention_duration = 0.0


    # =====================================================
    # K. ATTENTION EVENT
    # =====================================================

    if (
        attention_duration
        >= ATTENTION_DURATION_THRESHOLD
    ):

        # Count only once
        # for continuous event

        if attention_events == 0:

            attention_events = 1


    # =====================================================
    # L. STATUS
    # =====================================================

    if not phone_boxes:

        phone_status = "NO PHONE"

    elif not hand_near_phone:

        phone_status = "PHONE PRESENT"

    elif not phone_interaction:

        phone_status = "HAND NEAR PHONE"

    else:

        phone_status = "HAND ON PHONE"


    if attention_evidence:

        fusion_status = "ATTENTION AWAY"

    else:

        fusion_status = "ATTENTION NORMAL"


    # =====================================================
    # M. DRAW PHONE
    # =====================================================

    for phone in phone_boxes:

        x1, y1, x2, y2, confidence = phone


        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )


        cv2.putText(
            frame,
            f"PHONE {confidence:.2f}",
            (
                x1,
                max(y1 - 10, 20)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )


    # =====================================================
    # N. DISPLAY
    # =====================================================

    cv2.putText(
        frame,
        f"Phone: {phone_status}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Head: Y {yaw:.1f} P {pitch:.1f}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Gaze: {gaze_direction}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Head Away: "
        f"{'YES' if head_away else 'NO'}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Gaze Away: "
        f"{'YES' if gaze_away else 'NO'}",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Contact: "
        f"{phone_contact_duration:.2f}s",
        (20, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Attention: "
        f"{fusion_status}",
        (20, 215),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Evidence Duration: "
        f"{attention_duration:.2f}s",
        (20, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        "PHONE != DISTRACTION",
        (20, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 255),
        2
    )


    # =====================================================
    # O. SHOW
    # =====================================================

    cv2.imshow(
        "Driver Drowsiness - Phone Attention Fusion",
        frame
    )


    # =====================================================
    # P. QUIT
    # =====================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# =========================================================
# 15. CLEANUP
# =========================================================

cap.release()

face_detector.close()

hand_detector.close()

cv2.destroyAllWindows()


print("=" * 70)

print("Phone Attention Fusion stopped.")

print("=" * 70)