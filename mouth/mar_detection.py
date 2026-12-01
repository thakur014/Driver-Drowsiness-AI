import cv2
import math
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# MOUTH LANDMARKS
# ============================================================

# Upper-lip / lower-lip points
UPPER_LOWER_POINTS = [13, 14]

# Left-right mouth corners
MOUTH_CORNERS = [61, 291]

# Additional vertical mouth points
VERTICAL_POINTS_1 = [82, 312]
VERTICAL_POINTS_2 = [87, 317]


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def euclidean_distance(point1, point2):
    x1, y1 = point1
    x2, y2 = point2

    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


# ============================================================
# MAR CALCULATION
# ============================================================

def calculate_mar(landmarks):

    vertical_1 = euclidean_distance(
        landmarks[13],
        landmarks[14]
    )

    vertical_2 = euclidean_distance(
        landmarks[82],
        landmarks[87]
    )

    vertical_3 = euclidean_distance(
        landmarks[312],
        landmarks[317]
    )

    horizontal = euclidean_distance(
        landmarks[61],
        landmarks[291]
    )

    if horizontal <= 0:
        return 0.0

    mar = (
        vertical_1 +
        vertical_2 +
        vertical_3
    ) / (3.0 * horizontal)

    return mar


# ============================================================
# MEDIAPIPE FACE LANDMARKER
# ============================================================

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

landmarker = vision.FaceLandmarker.create_from_options(
    options
)


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera open nahi ho raha.")
    exit()


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()

    if not success:
        print("Camera frame nahi mil raha.")
        break

    # BGR → RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect landmarks
    result = landmarker.detect(mp_image)

    # --------------------------------------------------------
    # FACE FOUND
    # --------------------------------------------------------

    if result.face_landmarks:

        face_landmarks = result.face_landmarks[0]

        h, w, _ = frame.shape

        # Convert normalized landmarks to pixel coordinates
        points = []

        for landmark in face_landmarks:

            x = int(landmark.x * w)
            y = int(landmark.y * h)

            points.append((x, y))

        # ----------------------------------------------------
        # CALCULATE MAR
        # ----------------------------------------------------

        mar = calculate_mar(points)

        # ----------------------------------------------------
        # TEMPORARY MOUTH STATUS
        # ----------------------------------------------------

        # IMPORTANT:
        # Ye temporary threshold hai.
        # Final threshold calibration ke baad decide karenge.

        MAR_THRESHOLD = 0.35

        if mar > MAR_THRESHOLD:
            mouth_status = "OPEN"
        else:
            mouth_status = "CLOSED"

        # ----------------------------------------------------
        # DRAW MOUTH LANDMARKS
        # ----------------------------------------------------

        mouth_points = [
            13,
            14,
            61,
            291,
            82,
            312,
            87,
            317
        ]

        for index in mouth_points:

            x, y = points[index]

            cv2.circle(
                frame,
                (x, y),
                4,
                (0, 255, 0),
                -1
            )

        # ----------------------------------------------------
        # DISPLAY MAR
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"MAR: {mar:.3f}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # DISPLAY STATUS
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"Mouth Status: {mouth_status}",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "Face not detected",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # --------------------------------------------------------
    # SHOW CAMERA
    # --------------------------------------------------------

    cv2.imshow(
        "MAR Detection",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

camera.release()
cv2.destroyAllWindows()
landmarker.close()