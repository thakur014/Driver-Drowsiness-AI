import cv2
import time
from ultralytics import YOLO


# =========================================================
# PHONE TEMPORAL DETECTION
# Driver Drowsiness & Distraction Intelligence System
# =========================================================


# Load YOLO model
model = YOLO("yolo26n.pt")


# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera open nahi ho raha.")
    exit()


# =========================================================
# SETTINGS
# =========================================================

PHONE_CONFIDENCE = 0.35

# Phone continuously kitne seconds detect hona chahiye
PHONE_EVENT_DURATION = 1.5


# =========================================================
# TEMPORAL VARIABLES
# =========================================================

phone_detected = False

phone_start_time = None

phone_distraction_active = False

phone_event_count = 0

event_start_time = None


# FPS
previous_time = 0


print("=" * 60)
print("PHONE TEMPORAL DETECTION STARTED")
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
    # YOLO Detection
    # -----------------------------------------------------

    results = model.predict(
        source=frame,
        conf=PHONE_CONFIDENCE,
        verbose=False
    )


    current_phone_detected = False

    phone_boxes = []


    # -----------------------------------------------------
    # Check detections
    # -----------------------------------------------------

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            confidence = float(box.conf[0])

            class_name = result.names[class_id]


            if class_name.lower() in [
                "cell phone",
                "mobile phone",
                "phone"
            ]:

                current_phone_detected = True

                phone_boxes.append(
                    (
                        box,
                        confidence
                    )
                )


    # =====================================================
    # TEMPORAL LOGIC
    # =====================================================

    current_time = time.time()


    # -----------------------------------------------------
    # Phone detected
    # -----------------------------------------------------

    if current_phone_detected:

        # First frame of detection
        if not phone_detected:

            phone_detected = True

            phone_start_time = current_time

            phone_distraction_active = False

            event_start_time = None


        # Calculate continuous detection duration
        phone_duration = (
            current_time - phone_start_time
        )


        # -------------------------------------------------
        # Trigger event after threshold
        # -------------------------------------------------

        if (
            phone_duration >= PHONE_EVENT_DURATION
            and not phone_distraction_active
        ):

            phone_distraction_active = True

            phone_event_count += 1

            event_start_time = current_time

            print(
                f"PHONE DISTRACTION EVENT #{phone_event_count}"
            )


    # -----------------------------------------------------
    # Phone NOT detected
    # -----------------------------------------------------

    else:

        phone_detected = False

        phone_start_time = None

        phone_distraction_active = False

        event_start_time = None

        phone_duration = 0.0


    # =====================================================
    # DRAW PHONE BOXES
    # =====================================================

    for box, confidence in phone_boxes:

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0]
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
            f"PHONE {confidence:.2f}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )


    # =====================================================
    # STATUS
    # =====================================================

    if current_phone_detected:

        if phone_distraction_active:

            status = "PHONE DISTRACTION"

        else:

            status = "PHONE DETECTED"

    else:

        status = "NO PHONE"


    # =====================================================
    # FPS
    # =====================================================

    if previous_time != 0:

        fps = 1 / (
            current_time - previous_time
        )

    else:

        fps = 0


    previous_time = current_time


    # =====================================================
    # DISPLAY
    # =====================================================

    cv2.putText(
        frame,
        f"Status: {status}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Phone Duration: {phone_duration:.2f}s",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Event Threshold: {PHONE_EVENT_DURATION:.1f}s",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Phone Events: {phone_event_count}",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # =====================================================
    # SHOW
    # =====================================================

    cv2.imshow(
        "Driver Drowsiness - Phone Temporal Detection",
        frame
    )


    # Q = quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =========================================================
# CLEANUP
# =========================================================

cap.release()
cv2.destroyAllWindows()

print("Phone Temporal Detection stopped.")