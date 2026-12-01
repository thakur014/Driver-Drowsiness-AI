import cv2
import math
import time
import mediapipe as mp
from ultralytics import YOLO


# =========================================================
# PHONE INTERACTION ANALYSIS
# Driver Drowsiness & Distraction Intelligence System
# =========================================================


# =========================================================
# 1. LOAD MODELS
# =========================================================

phone_model = YOLO("yolo26n.pt")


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
# 2. SETTINGS
# =========================================================

PHONE_CONFIDENCE = 0.35


# Hand phone ke paas kitni der rahe
NEAR_DURATION_THRESHOLD = 1.0


# Hand phone ke actual contact/overlap ke liye
CONTACT_DURATION_THRESHOLD = 0.8


# Phone box ko thoda expand karke
# detection jitter handle karenge
CONTACT_MARGIN_RATIO = 0.08


# Hand phone se itna normalized distance tak
# "near" maana jayega
NEAR_DISTANCE_THRESHOLD = 0.35


# Movement sirf additional evidence hai
MOVEMENT_SPEED_THRESHOLD = 80.0


# =========================================================
# 3. CAMERA
# =========================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print("ERROR: Camera open nahi ho raha.")

    exit()


# =========================================================
# 4. TEMPORAL VARIABLES
# =========================================================

near_start_time = None

contact_start_time = None

previous_tracking_point = None

movement_speed = 0.0

moving_frames = 0

interaction_active = False

interaction_event_count = 0

interaction_start_time = None

last_frame_time = time.time()


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def distance_between_points(
    point1,
    point2
):

    if point1 is None or point2 is None:

        return 0.0


    return math.sqrt(
        (point2[0] - point1[0]) ** 2
        +
        (point2[1] - point1[1]) ** 2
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


    dx = px - closest_x

    dy = py - closest_y


    return math.sqrt(
        dx * dx +
        dy * dy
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


def point_inside_expanded_rectangle(
    px,
    py,
    x1,
    y1,
    x2,
    y2,
    margin
):

    return (
        px >= x1 - margin
        and
        px <= x2 + margin
        and
        py >= y1 - margin
        and
        py <= y2 + margin
    )


# =========================================================
# 6. START
# =========================================================

print("=" * 70)

print("PHONE INTERACTION ANALYSIS STARTED")

print("=" * 70)

print("Phone present alone       = NO interaction")

print("Hand near phone alone     = NO interaction")

print("Hand touching phone       = interaction evidence")

print("Hand moving near phone    = additional evidence")

print("Press Q to quit")

print("=" * 70)


# =========================================================
# 7. MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()


    if not ret:

        print("ERROR: Frame read nahi hua.")

        break


    current_time = time.time()


    frame_height, frame_width = frame.shape[:2]


    # =====================================================
    # FRAME TIME
    # =====================================================

    delta_time = (
        current_time -
        last_frame_time
    )


    if delta_time <= 0:

        delta_time = 1 / 30


    last_frame_time = current_time


    # =====================================================
    # 8. PHONE DETECTION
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
                    {
                        "bbox": (
                            x1,
                            y1,
                            x2,
                            y2
                        ),

                        "confidence": confidence
                    }
                )


    # =====================================================
    # 9. HAND DETECTION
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
    # 10. HAND DATA
    # =====================================================

    hand_data = []


    for hand_index, landmarks in enumerate(
        hand_result.hand_landmarks
    ):

        wrist = landmarks[0]

        thumb_tip = landmarks[4]

        index_tip = landmarks[8]


        wrist_point = (
            int(wrist.x * frame_width),
            int(wrist.y * frame_height)
        )


        thumb_point = (
            int(thumb_tip.x * frame_width),
            int(thumb_tip.y * frame_height)
        )


        index_point = (
            int(index_tip.x * frame_width),
            int(index_tip.y * frame_height)
        )


        # Stable tracking point
        tracking_point = (
            int(
                (
                    thumb_point[0]
                    +
                    index_point[0]
                ) / 2
            ),

            int(
                (
                    thumb_point[1]
                    +
                    index_point[1]
                ) / 2
            )
        )


        if hand_index < len(
            hand_result.handedness
        ):

            hand_label = (
                hand_result
                .handedness[hand_index][0]
                .category_name
            )

        else:

            hand_label = "Unknown"


        hand_data.append(
            {
                "label": hand_label,

                "wrist": wrist_point,

                "thumb": thumb_point,

                "index": index_point,

                "tracking_point":
                    tracking_point
            }
        )


        # Draw points

        cv2.circle(
            frame,
            wrist_point,
            5,
            (255, 255, 0),
            -1
        )


        cv2.circle(
            frame,
            thumb_point,
            6,
            (0, 255, 0),
            -1
        )


        cv2.circle(
            frame,
            index_point,
            6,
            (0, 255, 0),
            -1
        )


        cv2.circle(
            frame,
            tracking_point,
            7,
            (255, 0, 255),
            -1
        )


        cv2.putText(
            frame,
            hand_label,
            (
                wrist_point[0],
                max(
                    wrist_point[1] - 15,
                    20
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )


    # =====================================================
    # 11. FIND NEAREST HAND TO PHONE
    # =====================================================

    nearest_distance_normalized = None

    nearest_hand = None

    nearest_phone = None

    nearest_contact_point = None


    if (
        len(phone_boxes) > 0
        and len(hand_data) > 0
    ):

        for phone in phone_boxes:

            x1, y1, x2, y2 = phone["bbox"]


            diagonal = rectangle_diagonal(
                x1,
                y1,
                x2,
                y2
            )


            if diagonal <= 0:

                continue


            for hand in hand_data:

                # Check thumb and index
                for point in [
                    hand["thumb"],
                    hand["index"]
                ]:

                    px, py = point


                    distance = (
                        point_to_rectangle_distance(
                            px,
                            py,
                            x1,
                            y1,
                            x2,
                            y2
                        )
                    )


                    normalized_distance = (
                        distance /
                        diagonal
                    )


                    if (
                        nearest_distance_normalized
                        is None
                        or
                        normalized_distance
                        <
                        nearest_distance_normalized
                    ):

                        nearest_distance_normalized = (
                            normalized_distance
                        )

                        nearest_hand = hand

                        nearest_phone = phone

                        nearest_contact_point = point


    # =====================================================
    # 12. HAND NEAR PHONE
    # =====================================================

    hand_near_phone = False


    if nearest_distance_normalized is not None:

        if (
            nearest_distance_normalized
            <= NEAR_DISTANCE_THRESHOLD
        ):

            hand_near_phone = True


    # =====================================================
    # 13. ACTUAL CONTACT / OVERLAP
    # =====================================================

    hand_contact_phone = False


    if (
        nearest_hand is not None
        and nearest_phone is not None
    ):

        x1, y1, x2, y2 = (
            nearest_phone["bbox"]
        )


        # Phone size ke according
        # adaptive margin
        phone_diagonal = rectangle_diagonal(
            x1,
            y1,
            x2,
            y2
        )


        contact_margin = (
            phone_diagonal
            * CONTACT_MARGIN_RATIO
        )


        # Thumb inside / touching phone
        thumb_contact = (
            point_inside_expanded_rectangle(
                nearest_hand["thumb"][0],
                nearest_hand["thumb"][1],
                x1,
                y1,
                x2,
                y2,
                contact_margin
            )
        )


        # Index inside / touching phone
        index_contact = (
            point_inside_expanded_rectangle(
                nearest_hand["index"][0],
                nearest_hand["index"][1],
                x1,
                y1,
                x2,
                y2,
                contact_margin
            )
        )


        if (
            thumb_contact
            or
            index_contact
        ):

            hand_contact_phone = True


    # =====================================================
    # 14. HAND MOVEMENT
    # =====================================================

    movement_distance = 0.0

    movement_speed = 0.0


    if nearest_hand is not None:

        current_tracking_point = (
            nearest_hand["tracking_point"]
        )


        if previous_tracking_point is not None:

            movement_distance = (
                distance_between_points(
                    previous_tracking_point,
                    current_tracking_point
                )
            )


            # Ignore tiny landmark jitter
            if movement_distance < 3.0:

                movement_distance = 0.0


            movement_speed = (
                movement_distance /
                delta_time
            )


        previous_tracking_point = (
            current_tracking_point
        )

    else:

        previous_tracking_point = None


    # =====================================================
    # 15. MOVEMENT FRAMES
    # =====================================================

    if hand_near_phone:

        if (
            movement_speed
            >= MOVEMENT_SPEED_THRESHOLD
        ):

            moving_frames += 1

        else:

            moving_frames = max(
                0,
                moving_frames - 1
            )

    else:

        moving_frames = 0


    # =====================================================
    # 16. NEAR DURATION
    # =====================================================

    if hand_near_phone:

        if near_start_time is None:

            near_start_time = current_time


        near_duration = (
            current_time -
            near_start_time
        )

    else:

        near_start_time = None

        near_duration = 0.0


    # =====================================================
    # 17. CONTACT DURATION
    # =====================================================

    if hand_contact_phone:

        if contact_start_time is None:

            contact_start_time = current_time


        contact_duration = (
            current_time -
            contact_start_time
        )

    else:

        contact_start_time = None

        contact_duration = 0.0


    # =====================================================
    # 18. INTERACTION EVIDENCE
    # =====================================================

    interaction_evidence = False


    # -----------------------------------------------------
    # IMPORTANT:
    #
    # Movement is NOT mandatory.
    #
    # Either:
    #
    # A) Hand actually contacts phone for sufficient time
    #
    # OR
    #
    # B) Hand stays near phone and shows sustained movement
    #
    # -----------------------------------------------------

    contact_evidence = (
        hand_contact_phone
        and
        contact_duration
        >= CONTACT_DURATION_THRESHOLD
    )


    movement_evidence = (
        hand_near_phone
        and
        near_duration
        >= NEAR_DURATION_THRESHOLD
        and
        moving_frames >= 8
    )


    if (
        contact_evidence
        or
        movement_evidence
    ):

        interaction_evidence = True


    # =====================================================
    # 19. EVENT COUNT
    # =====================================================

    if interaction_evidence:

        if not interaction_active:

            interaction_active = True


            interaction_event_count += 1


            interaction_start_time = (
                current_time
            )


            print(
                f"PHONE INTERACTION "
                f"EVIDENCE EVENT #"
                f"{interaction_event_count}"
            )

    else:

        # Interaction खत्म होने पर
        # next event ke liye reset

        interaction_active = False

        interaction_start_time = None


    # =====================================================
    # 20. STATUS
    # =====================================================

    if len(phone_boxes) == 0:

        status = "NO PHONE"


    elif len(hand_data) == 0:

        status = "PHONE PRESENT - NO HAND"


    elif hand_contact_phone:

        if contact_duration >= (
            CONTACT_DURATION_THRESHOLD
        ):

            status = "HAND ON PHONE"

        else:

            status = "HAND TOUCHING PHONE"


    elif hand_near_phone:

        if movement_evidence:

            status = "HAND MOVING NEAR PHONE"

        else:

            status = "HAND NEAR PHONE"


    else:

        status = "PHONE PRESENT - HAND FAR"


    # =====================================================
    # 21. DRAW PHONE BOX
    # =====================================================

    for phone in phone_boxes:

        x1, y1, x2, y2 = (
            phone["bbox"]
        )


        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )


        cv2.putText(
            frame,
            f"PHONE "
            f"{phone['confidence']:.2f}",
            (
                x1,
                max(
                    y1 - 10,
                    20
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )


    # =====================================================
    # 22. CONTACT POINT
    # =====================================================

    if nearest_contact_point is not None:

        cv2.circle(
            frame,
            nearest_contact_point,
            10,
            (255, 0, 255),
            2
        )


    # =====================================================
    # 23. DISPLAY
    # =====================================================

    cv2.putText(
        frame,
        f"Status: {status}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Phone Count: "
        f"{len(phone_boxes)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Near Duration: "
        f"{near_duration:.2f}s",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Contact Duration: "
        f"{contact_duration:.2f}s",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Movement: "
        f"{movement_speed:.1f}px/s",
        (20, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Interaction Events: "
        f"{interaction_event_count}",
        (20, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        "Phone Present != Phone Use",
        (20, 245),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )


    # =====================================================
    # 24. SHOW
    # =====================================================

    cv2.imshow(
        "Driver Drowsiness - Phone Interaction",
        frame
    )


    # =====================================================
    # 25. QUIT
    # =====================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# =========================================================
# 26. CLEANUP
# =========================================================

cap.release()

hand_detector.close()

cv2.destroyAllWindows()


print("=" * 70)

print("Phone Interaction Analysis stopped.")

print("=" * 70)