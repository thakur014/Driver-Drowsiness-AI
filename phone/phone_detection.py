import cv2
import time
from ultralytics import YOLO


# =========================================================
# PHONE DETECTION
# Driver Drowsiness & Distraction Intelligence System
# =========================================================


# Load pretrained YOLO26 Nano model
# First run par model automatically download hoga.
model = YOLO("yolo26n.pt")


# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera open nahi ho raha.")
    exit()


# FPS calculation
previous_time = 0


print("=" * 60)
print("PHONE DETECTION STARTED")
print("Press Q to quit")
print("=" * 60)


while True:

    # -----------------------------------------------------
    # Read camera frame
    # -----------------------------------------------------
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Camera frame read nahi hua.")
        break


    # -----------------------------------------------------
    # YOLO Detection
    # -----------------------------------------------------
    results = model.predict(
        source=frame,
        conf=0.35,
        verbose=False
    )


    phone_count = 0


    # -----------------------------------------------------
    # Process detections
    # -----------------------------------------------------
    for result in results:

        boxes = result.boxes

        for box in boxes:

            # Confidence
            confidence = float(box.conf[0])

            # Class ID
            class_id = int(box.cls[0])

            # Class name
            class_name = result.names[class_id]


            # -------------------------------------------------
            # Phone class
            # -------------------------------------------------
            if class_name.lower() in [
                "cell phone",
                "mobile phone",
                "phone"
            ]:

                phone_count += 1


                # Bounding box coordinates
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )


                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    2
                )


                # Label
                label = f"PHONE {confidence:.2f}"


                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )


    # -----------------------------------------------------
    # FPS
    # -----------------------------------------------------
    current_time = time.time()

    if previous_time != 0:
        fps = 1 / (current_time - previous_time)
    else:
        fps = 0

    previous_time = current_time


    # -----------------------------------------------------
    # Status
    # -----------------------------------------------------
    if phone_count > 0:
        phone_status = "PHONE DETECTED"
    else:
        phone_status = "NO PHONE"


    # -----------------------------------------------------
    # Dashboard text
    # -----------------------------------------------------
    cv2.putText(
        frame,
        f"Phone Count: {phone_count}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Status: {phone_status}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # -----------------------------------------------------
    # Show frame
    # -----------------------------------------------------
    cv2.imshow(
        "Driver Drowsiness - Phone Detection",
        frame
    )


    # Q = quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ---------------------------------------------------------
# Cleanup
# ---------------------------------------------------------

cap.release()
cv2.destroyAllWindows()

print("Phone Detection stopped.")