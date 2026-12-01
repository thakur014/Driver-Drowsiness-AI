from storage.session_recorder import SessionRecorder

recorder = SessionRecorder()
session_id = recorder.start_session()

recorder.record_sample(
    risk_score=45,
    risk_level="WARNING",
    driver_state="DROWSY",
    drowsiness_state="POSSIBLE DROWSINESS",
    distraction_state="NORMAL",
    ear=0.22,
    perclos=18.0,
    mar=0.01,
    blink_rate=18.0,
    yawns_5min=1,
    head_yaw=3.0,
    head_pitch=-4.0,
    gaze_direction="CENTER",
    phone_present=False,
    phone_interaction=False,
    force=True
)

recorder.record_event(
    event_type="WARNING",
    severity="WARNING",
    message="Risk threshold reached.",
    risk_score=45
)

recorder.end_session(
    final_risk=45,
    final_state="DROWSY"
)

recorder.close()

print("TEST PASSED")
print("Session ID:", session_id)
print("Database: storage/driver_sessions.db")
