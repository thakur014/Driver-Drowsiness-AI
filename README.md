# DriveGuard AI — Driver Drowsiness & Distraction Detection System

**DriveGuard AI** is a real-time, multi-modal computer vision and web analytics platform designed to detect driver fatigue, visual distraction, and unsafe mobile phone usage from standard camera feeds. It combines **MediaPipe Face & Hand Landmarkers**, **Ultralytics YOLO26n**, an explainable **0–100 Risk Engine**, cooldown-gated **WAV audio alerts**, **SQLite WAL session persistence**, and a **Django 6.1.1 Web Dashboard**.

---

## Key Features

- **Multi-Modal Fatigue & Drowsiness Detection**
  - **Eye Aspect Ratio (EAR):** Personalized driver calibration (`BASELINE_EAR = 0.299`, `ADAPTIVE_EAR_THRESHOLD = 0.209`) for eye closure and blink detection (`0.08s – 0.8s`).
  - **PERCLOS (60s Sliding Window):** Tracks percentage of eye closure over a 60-second window (with 30s warm-up) across `15%` (Possible), `25%` (Drowsy), and `35%` (Strong) thresholds.
  - **Mouth Aspect Ratio (MAR) & Yawning:** Calibrated thresholds separating normal speech (`mouth_open = 0.2514`) from genuine yawns (`yawn = 0.3068`, sustained `>= 1.5s` over a 300s window).
- **Head Pose & Iris Gaze Distraction Tracking**
  - Extracts 3D Euler angles (**Yaw, Pitch, Roll**) from MediaPipe's 4×4 facial transformation matrix with EMA smoothing (`α = 0.20`) and `±15°` deviation thresholds.
  - Tracks calibrated 5-direction iris gaze (`CENTER`, `LEFT`, `RIGHT`, `UP`, `DOWN`) stabilized over `5` consecutive frames and flags sustained off-road attention (`>= 1.5s`).
- **False-Positive-Resistant Phone Interaction Detection**
  - Uses **YOLO26n** (`yolo26n.pt` at 416px every 3 frames, `conf >= 0.35`) paired with **MediaPipe HandLandmarker** (21 keypoints per hand).
  - Distinguishes passive phone presence (`0` risk) from active **hand-phone interaction** requiring hand proximity (`<= 0.35`) sustained for `>= 0.8s`.
- **Explainable Risk Scoring & Cooldown Audio Alerts**
  - `FeatureFusion` synthesizes a unified driver state (`NORMAL`, `POSSIBLE DROWSINESS`, `ATTENTION AWAY`, `PHONE INTERACTION`, `DISTRACTED`, `DROWSY`, `DROWSY + DISTRACTED`).
  - `RiskEngine` calculates a bounded **0–100 Risk Score** (`SAFE 0–24`, `WARNING 25–49`, `HIGH RISK 50–74`, `CRITICAL 75–100`) with human-readable reasons.
  - `AlertEngine` and `SoundAlert` deliver non-blocking synthesized PCM WAV alerts (`warning.wav`, `high_risk.wav`, `critical.wav`, `recovered.wav`) with time-dwell gating and cooldowns (`5s / 4s / 2s`).
- **Django Web Dashboard & Per-User Isolation**
  - Protected by `LoginRequiredMiddleware` with Signup/Login authentication.
  - **Live Monitor (`/live/`):** Start/Stop the AI engine directly from the browser (`ai_process_manager.py`), view MJPEG live feed (`/camera/`), Risk Gauge, and 10 live telemetry cards.
  - **Overview, Sessions, Analytics & Alerts:** Interactive **Chart.js** visualizations, per-session timeline inspection, and user-isolated SQLite queries via `TEMP VIEW` (`dashboard/user_db.py`).

---

## System Architecture

```text
Camera Stream (OpenCV)
   ├──► MediaPipe FaceLandmarker (478 Landmarks + 4x4 Pose Matrix) ──► EAR, PERCLOS, MAR, Head Pose, Gaze
   ├──► MediaPipe HandLandmarker (21 Keypoints x 2 Hands)          ──► Hand-Phone Spatial Proximity
   └──► Ultralytics YOLO26n (yolo26n.pt, every 3 frames)           ──► Mobile Phone Bounding Box
                                     │
                                     ▼
                    FeatureFusion ──► RiskEngine (0–100) ──► AlertEngine + SoundAlert (WAV)
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
    storage/driver_sessions.db               storage/live_frame.jpg & live_status.json
       (SQLite WAL Mode)                            (Atomic IPC Buffers)
                 │                                       │
                 └───────────────────┬───────────────────┘
                                     ▼
                      Django 6.1.1 Web Dashboard (driverdashboard/)
             [Overview | Live Monitor | Sessions | Analytics | Alerts]
```

---

## Tech Stack

- **Language:** Python 3.13
- **Computer Vision & AI:** OpenCV, MediaPipe Tasks (`face_landmarker.task`, `hand_landmarker.task`), Ultralytics YOLO (`yolo26n.pt`), NumPy
- **Web Framework:** Django 6.1.1
- **Frontend:** HTML5, CSS3, JavaScript, Chart.js, Inline SVG HUD
- **Database:** SQLite 3 (WAL mode for concurrent reads/writes)
- **Audio:** Python `wave` & Windows `winsound`

---

## Project Structure

```text
Driver_Drowsiness_AI/
├── ai_process_manager.py          # Subprocess lifecycle, heartbeat & stop-flag manager
├── yolo26n.pt                     # Ultralytics YOLO26n weights for phone detection
├── test_session_analytics.py      # Session analytics verification script
├── test_session_recorder.py       # SQLite recorder verification script
├── view_database.py               # CLI database inspection utility
├── alert/
│   ├── alert_engine.py            # Cooldown-gated alert & recovery state machine
│   └── sound_alert.py             # Non-blocking PCM WAV alert player
├── drowsiness/
│   ├── drowsiness_engine.py
│   └── drowsiness_engine_v2.py    # Temporal sliding-window drowsiness engine
├── eyes/
│   ├── calibration_config.py      # Personalized EAR baseline & threshold
│   ├── ear_calibratrion.py        # Interactive EAR calibration tool
│   ├── ear_detection.py
│   ├── perclos_detection.py       # 60s rolling PERCLOS module
│   ├── gaze_calibration.py        # 5-direction iris gaze calibration
│   ├── gaze_calibration_config.json
│   └── gaze_detection.py
├── face/
│   ├── head_pose_v2.py            # 4x4 matrix Euler extraction + EMA smoothing
│   └── distraction_detection_v2.py
├── mouth/
│   ├── mar_calibration.py         # Closed / speaking / yawn MAR calibration
│   ├── mar_calibration_config.json
│   └── yawn_detection.py
├── phone/
│   ├── phone_detection.py         # YOLO26n phone detector
│   └── phone_attention_fusion.py  # Hand-phone distance & contact fusion
├── fusion/
│   ├── feature_fusion.py          # Multi-modal DriverFeatures fusion
│   ├── risk_engine.py             # Explainable 0–100 safety RiskEngine
│   └── live_fusion_engine.py      # Unified real-time camera & AI pipeline
├── models/
│   ├── face_landmarker.task
│   └── hand_landmarker.task
├── sounds/                        # Generated WAV alert tones
├── storage/
│   ├── session_recorder.py        # SQLite WAL recorder (sessions, samples, events)
│   ├── session_analytics.py       # Trip summary & statistics calculator
│   └── driver_sessions.db         # Telemetry database
└── driverdashboard/               # Django Web Application
    ├── manage.py
    ├── driverdashboard/settings.py
    ├── dashboard/                 # urls, views, auth_views, forms, middleware, user_db
    ├── static/                    # CSS & Chart.js scripts
    └── templates/                 # Landing, Auth, Overview, Live Monitor, Sessions, Analytics, Alerts
```

---

## Installation & Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd Driver_Drowsiness_AI
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv driver
   # Windows
   driver\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install opencv-python mediapipe ultralytics django numpy
   ```

4. **Initialize Django database (if running fresh)**
   ```bash
   cd driverdashboard
   python manage.py migrate
   cd ..
   ```

---

## Usage

### 1. Run the Web Dashboard (Recommended)
```bash
cd driverdashboard
python manage.py runserver
```
Open `http://127.0.0.1:8000/` in your browser:
1. Sign up or log in to your account.
2. Navigate to **Live Monitor (`/live/`)** and click **START MONITORING** to launch the AI engine in headless mode.
3. Click **STOP & SAVE SESSION** to save the trip and inspect **Sessions**, **Analytics**, and **Alerts**.

### 2. Run Standalone AI Engine (OpenCV Window Mode)
```bash
python -m fusion.live_fusion_engine
```

### 3. Personalized Calibration (Optional)
```bash
python eyes/ear_calibratrion.py
python mouth/mar_calibration.py
python eyes/gaze_calibration.py
```

---

## Verification & Testing

```bash
python -m fusion.feature_fusion
python -m fusion.risk_engine
python -m alert.alert_engine
python test_session_recorder.py
python test_session_analytics.py
```

---

## Authors

Developed by **Group No. 01**, Department of CSE – Artificial Intelligence & Data Science, **Sagar Institute of Science & Technology (SISTec), Bhopal (M.P.)**:

- **Priyanshu Singh Parmar** (`0187AS241105`) — *Project Lead, Feature Fusion, Risk Engine & Integration*
- **Sumit Singh Rathour** (`0187AS241133`) — *Computer Vision, EAR/MAR/Gaze Calibration & Head Pose*
- **Prince Kumar** (`0187AS241103`) — *YOLO26n Phone Detection, Hand Interaction & Alert Engine*
- **Umesh Kumar Sen** (`0187AS241141`) — *Django Web Dashboard, SQLite Storage, Analytics & Testing*
