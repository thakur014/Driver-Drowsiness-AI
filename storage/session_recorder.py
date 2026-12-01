import sqlite3
import time
from datetime import datetime


class SessionRecorder:
    """
    Lightweight SQLite recorder for the Driver Drowsiness AI project.

    Design:
    - One row in sessions for each driving session.
    - One row in samples at most once per sample_interval.
    - One row in events whenever an important event occurs.
    """

    def __init__(self, db_path="storage/driver_sessions.db", sample_interval=1.0):
        self.db_path = db_path
        self.sample_interval = float(sample_interval)
        self.conn = None
        self.session_id = None
        self.last_sample_time = 0.0

    def connect(self):
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                duration_seconds REAL,
                final_risk INTEGER DEFAULT 0,
                final_state TEXT DEFAULT 'NORMAL',
                user_id INTEGER
            )
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                risk_score INTEGER,
                risk_level TEXT,
                driver_state TEXT,
                drowsiness_state TEXT,
                distraction_state TEXT,
                ear REAL,
                perclos REAL,
                mar REAL,
                blink_rate REAL,
                yawns_5min INTEGER,
                head_yaw REAL,
                head_pitch REAL,
                gaze_direction TEXT,
                phone_present INTEGER,
                phone_interaction INTEGER,
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            )
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                severity TEXT,
                message TEXT,
                risk_score INTEGER,
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            )
        """)


        columns = [
            row[1]
            for row in self.conn.execute("PRAGMA table_info(sessions)")
        ]

        if "user_id" not in columns:
            self.conn.execute(
                "ALTER TABLE sessions ADD COLUMN user_id INTEGER"
            )

        self.conn.commit()

    def start_session(self, user_id=None):
        if self.conn is None:
            self.connect()

        started = datetime.now().isoformat(timespec="seconds")

        cursor = self.conn.execute(
            """
            INSERT INTO sessions (started_at, user_id)
            VALUES (?, ?)
            """,
            (started, user_id)
        )

        self.session_id = cursor.lastrowid
        self.session_started_time = time.time()
        self.last_sample_time = 0.0
        self.conn.commit()

        return self.session_id

    def record_sample(
        self,
        risk_score=0,
        risk_level="NORMAL",
        driver_state="NORMAL",
        drowsiness_state="NORMAL",
        distraction_state="NORMAL",
        ear=0.0,
        perclos=0.0,
        mar=0.0,
        blink_rate=0.0,
        yawns_5min=0,
        head_yaw=0.0,
        head_pitch=0.0,
        gaze_direction="UNKNOWN",
        phone_present=False,
        phone_interaction=False,
        force=False
    ):
        if self.conn is None or self.session_id is None:
            return False

        now = time.time()

        if not force and (now - self.last_sample_time) < self.sample_interval:
            return False

        self.last_sample_time = now

        timestamp = datetime.now().isoformat(timespec="seconds")

        self.conn.execute(
            """
            INSERT INTO samples (
                session_id, timestamp, risk_score, risk_level,
                driver_state, drowsiness_state, distraction_state,
                ear, perclos, mar, blink_rate, yawns_5min,
                head_yaw, head_pitch, gaze_direction,
                phone_present, phone_interaction
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.session_id,
                timestamp,
                int(max(0, min(100, risk_score))),
                risk_level,
                driver_state,
                drowsiness_state,
                distraction_state,
                float(ear),
                float(perclos),
                float(mar),
                float(blink_rate),
                int(yawns_5min),
                float(head_yaw),
                float(head_pitch),
                gaze_direction,
                int(bool(phone_present)),
                int(bool(phone_interaction))
            )
        )

        self.conn.commit()
        return True

    def record_event(
        self,
        event_type,
        severity="INFO",
        message="",
        risk_score=0
    ):
        if self.conn is None or self.session_id is None:
            return False

        timestamp = datetime.now().isoformat(timespec="seconds")

        self.conn.execute(
            """
            INSERT INTO events (
                session_id, timestamp, event_type,
                severity, message, risk_score
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                self.session_id,
                timestamp,
                event_type,
                severity,
                message,
                int(max(0, min(100, risk_score)))
            )
        )

        self.conn.commit()
        return True

    def end_session(self, final_risk=0, final_state="NORMAL"):
        if self.conn is None or self.session_id is None:
            return

        ended = datetime.now().isoformat(timespec="seconds")
        duration = time.time() - self.session_started_time

        self.conn.execute(
            """
            UPDATE sessions
            SET ended_at = ?,
                duration_seconds = ?,
                final_risk = ?,
                final_state = ?
            WHERE id = ?
            """,
            (
                ended,
                round(duration, 2),
                int(max(0, min(100, final_risk))),
                final_state,
                self.session_id
            )
        )

        self.conn.commit()

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
            self.session_id = None


if __name__ == "__main__":
    recorder = SessionRecorder()
    session_id = recorder.start_session()

    recorder.record_sample(
        risk_score=20,
        risk_level="NORMAL",
        driver_state="NORMAL",
        drowsiness_state="NORMAL",
        distraction_state="NORMAL",
        ear=0.298,
        perclos=12.3,
        mar=0.006,
        blink_rate=12.0,
        yawns_5min=0,
        head_yaw=2.0,
        head_pitch=-3.0,
        gaze_direction="CENTER",
        phone_present=False,
        phone_interaction=False,
        force=True
    )

    recorder.record_event(
        event_type="SESSION_STARTED",
        severity="INFO",
        message="Driver monitoring session started.",
        risk_score=20
    )

    recorder.end_session(
        final_risk=20,
        final_state="NORMAL"
    )

    recorder.close()

    print(f"Session recorder test successful. Session ID: {session_id}")
