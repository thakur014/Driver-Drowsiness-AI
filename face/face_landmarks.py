import cv2
import mediapipe as mp

# MediaPipe Tasks
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. MODEL KA PATH
# ==========================================

model_path = "models/face_landmarker.task"


# ==========================================
# 2. FACE LANDMARKER SETTINGS
# ==========================================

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


# ==========================================
# 3. FACE LANDMARKER MODEL LOAD
# ==========================================

landmarker = vision.FaceLandmarker.create_from_options(
    options
)


# ==========================================
# 4. CAMERA START
# ==========================================

camera = cv2.VideoCapture(0)


while True:

    # Camera se frame
    success, frame = camera.read()

    if not success:
        print("Camera open nahi ho raha.")
        break


    # OpenCV BGR hota hai
    # MediaPipe ko RGB chahiye
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # ======================================
    # 5. FRAME KO MEDIAPIPE IMAGE BANANA
    # ======================================

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # ======================================
    # 6. FACE LANDMARKS DETECT
    # ======================================

    result = landmarker.detect(mp_image)


    # ======================================
    # 7. LANDMARKS DRAW
    # ======================================

    if result.face_landmarks:

        for face_landmarks in result.face_landmarks:

            height, width, _ = frame.shape

            for landmark in face_landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    1,
                    (0, 255, 0),
                    -1
                )


    # ======================================
    # 8. CAMERA WINDOW
    # ======================================

    cv2.imshow(
        "Driver Drowsiness AI - Face Landmarks",
        frame
    )


    # Q = Exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# 9. CLEANUP
# ==========================================

camera.release()
cv2.destroyAllWindows()
landmarker.close()