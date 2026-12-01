import cv2
import math
import mediapipe as mp
from ultralytics import YOLO


# =========================================================
# HAND ↔ PHONE RELATION
# Driver Drowsiness & Distraction Intelligence System
# =========================================================


# =========================================================
# MODELS
# =========================================================

# YOLO phone detector
phone_model = YOLO("yolo26n.pt")


# MediaPipe Hand Landmarker
BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions


HAND_MODEL_PATH = "models/hand_landmarker.task"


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
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera open nahi ho raha.")
    exit()


print("=" * 65)
print("HAND ↔ PHONE RELATION DETECTION")
print("Press Q to quit")
print("=" * 65)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def point_to_rectangle_distance(
    px,
    py,
    x1,
    y1,
    x2,
    y2
):
    """
    Point se rectangle ki minimum distance calculate karta hai.

    Agar point rectangle ke andar hai:
        distance = 0
    """

    closest_x = max(
        x1,
        min(px, x2)
    )

    closest_y = max(
        y1,
        min(py, y2)
    )

    dx = px - closest_x
    dy = py - closest_y

    return math.sqrt(
        dx * dx + dy * dy
    )


def rectangle_diagonal(
    x1,
    y1,
    x2,
    y2
):
    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


# =========================================================
# MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Frame read nahi hua.")
        break


    frame_height, frame_width = frame.shape[:2]


    # =====================================================
    # 1. PHONE DETECTION
    # =====================================================

    phone_results = phone_model.predict(
        source=frame,
        conf=0.35,
        verbose=False
    )


    phone_boxes = []


    for result in phone_results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            confidence = float(box.conf[0])

            class_name = result.names[class_id]


            if class_name.lower() == "cell phone":

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                phone_boxes.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "confidence": confidence
                    }
                )


    # =====================================================
    # 2. HAND DETECTION
    # =====================================================

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    hand_result = hand_detector.detect(
        mp_image
    )


    # =====================================================
    # 3. PROCESS HANDS
    # =====================================================

    hand_points = []


    for hand_index, landmarks in enumerate(
        hand_result.hand_landmarks
    ):

        # -------------------------------------------------
        # Important hand points
        # -------------------------------------------------

        important_indices = [
            0,   # Wrist
            4,   # Thumb tip
            8,   # Index tip
            12,  # Middle tip
            16,  # Ring tip
            20   # Pinky tip
        ]


        current_hand_points = []


        for index in important_indices:

            landmark = landmarks[index]

            x = int(
                landmark.x * frame_width
            )

            y = int(
                landmark.y * frame_height
            )


            current_hand_points.append(
                (x, y)
            )


        hand_points.append(
            current_hand_points
        )


        # -------------------------------------------------
        # Draw hand points
        # -------------------------------------------------

        for x, y in current_hand_points:

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )


    # =====================================================
    # 4. HAND ↔ PHONE RELATION
    # =====================================================

    relation_status = "NO PHONE"

    nearest_distance_normalized = None


    if len(phone_boxes) > 0:

        relation_status = "PHONE PRESENT"


        # Check every phone
        for phone in phone_boxes:

            x1, y1, x2, y2 = phone["bbox"]


            # Phone rectangle diagonal
            diagonal = rectangle_diagonal(
                x1,
                y1,
                x2,
                y2
            )


            if diagonal == 0:
                continue


            # Find nearest hand point
            for points in hand_points:

                for px, py in points:

                    distance = point_to_rectangle_distance(
                        px,
                        py,
                        x1,
                        y1,
                        x2,
                        y2
                    )


                    normalized_distance = (
                        distance / diagonal
                    )


                    if (
                        nearest_distance_normalized
                        is None
                        or normalized_distance
                        < nearest_distance_normalized
                    ):

                        nearest_distance_normalized = (
                            normalized_distance
                        )


            # -------------------------------------------------
            # Relation classification
            # -------------------------------------------------

            if nearest_distance_normalized is not None:

                if nearest_distance_normalized == 0:

                    relation_status = "HAND ON PHONE"

                elif nearest_distance_normalized <= 0.15:

                    relation_status = "HAND VERY NEAR PHONE"

                elif nearest_distance_normalized <= 0.35:

                    relation_status = "HAND NEAR PHONE"

                else:

                    relation_status = "HAND FAR FROM PHONE"


            # -------------------------------------------------
            # Draw phone box
            # -------------------------------------------------

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )


            cv2.putText(
                frame,
                f"PHONE {phone['confidence']:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )


    # =====================================================
    # DISPLAY
    # =====================================================

    cv2.putText(
        frame,
        f"Phone Count: {len(phone_boxes)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Relation: {relation_status}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )


    if nearest_distance_normalized is not None:

        cv2.putText(
            frame,
            f"Hand-Phone Distance: "
            f"{nearest_distance_normalized:.2f}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


    cv2.putText(
        frame,
        "IMPORTANT: Relation != Phone Use",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )


    # =====================================================
    # SHOW
    # =====================================================

    cv2.imshow(
        "Driver Drowsiness - Hand Phone Relation",
        frame
    )


    # =====================================================
    # QUIT
    # =====================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =========================================================
# CLEANUP
# =========================================================

cap.release()

hand_detector.close()

cv2.destroyAllWindows()

print("Hand-Phone Relation stopped.")