import cv2

# Face detector load karo
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Camera start
camera = cv2.VideoCapture(0)

while True:

    # Camera se frame lo
    success, frame = camera.read()

    if not success:
        print("Camera open nahi ho raha.")
        break

    # Frame ko grayscale mein convert karo
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Face detect karo
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    # Har detected face ke around rectangle
    for (x, y, width, height) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face Detected",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Screen par frame show karo
    cv2.imshow("Driver Drowsiness AI - Face Detection", frame)

    # Q dabane par program band
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Camera release
camera.release()
cv2.destroyAllWindows()