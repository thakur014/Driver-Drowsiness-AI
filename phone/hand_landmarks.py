import cv2
import mediapipe as mp


# =========================================================
# HAND LANDMARK DETECTION
# Driver Drowsiness & Distraction Intelligence System
# =========================================================


# ---------------------------------------------------------
# MediaPipe Tasks API
# ---------------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions


# ---------------------------------------------------------
# Model path
# ---------------------------------------------------------

MODEL_PATH = "models/hand_landmarker.task"


# ---------------------------------------------------------
# Hand Landmarker configuration
# ---------------------------------------------------------

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# ---------------------------------------------------------
# Create detector
# ---------------------------------------------------------

detector = HandLandmarker.create_from_options(options)


# ---------------------------------------------------------
# Camera
# ---------------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera open nahi ho raha.")
    exit()


print("=" * 60)
print("HAND LANDMARK DETECTION STARTED")
print("Press Q to quit")
print("=" * 60)


# =========================================================
# MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Frame read nahi hua.")
        break


    # -----------------------------------------------------
    # Convert BGR → RGB
    # -----------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # -----------------------------------------------------
    # MediaPipe Image
    # -----------------------------------------------------

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # -----------------------------------------------------
    # Detect hands
    # -----------------------------------------------------

    result = detector.detect(mp_image)


    # Number of detected hands

    hand_count = len(result.hand_landmarks)


    # -----------------------------------------------------
    # Draw landmarks
    # -----------------------------------------------------

    for hand_index, hand_landmarks in enumerate(
        result.hand_landmarks
    ):

        # Draw 21 landmarks
        for landmark in hand_landmarks:

            x = int(
                landmark.x * frame.shape[1]
            )

            y = int(
                landmark.y * frame.shape[0]
            )


            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )


        # -------------------------------------------------
        # Draw connections
        # -------------------------------------------------

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),

            (5, 9),
            (9, 13),
            (13, 17)
        ]


        for start, end in connections:

            x1 = int(
                hand_landmarks[start].x *
                frame.shape[1]
            )

            y1 = int(
                hand_landmarks[start].y *
                frame.shape[0]
            )


            x2 = int(
                hand_landmarks[end].x *
                frame.shape[1]
            )

            y2 = int(
                hand_landmarks[end].y *
                frame.shape[0]
            )


            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )


        # -------------------------------------------------
        # Hand label
        # -------------------------------------------------

        if hand_index < len(result.handedness):

            hand_label = result.handedness[
                hand_index
            ][0].category_name

        else:

            hand_label = "Unknown"


        # Get wrist position for label
        wrist = hand_landmarks[0]

        wrist_x = int(
            wrist.x * frame.shape[1]
        )

        wrist_y = int(
            wrist.y * frame.shape[0]
        )


        cv2.putText(
            frame,
            hand_label,
            (wrist_x, wrist_y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )


    # -----------------------------------------------------
    # Display hand count
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"Hands Detected: {hand_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    # -----------------------------------------------------
    # Display
    # -----------------------------------------------------

    cv2.imshow(
        "Driver Drowsiness - Hand Landmarks",
        frame
    )


    # -----------------------------------------------------
    # Quit
    # -----------------------------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =========================================================
# CLEANUP
# =========================================================

cap.release()
detector.close()
cv2.destroyAllWindows()

print("Hand Landmark Detection stopped.")
