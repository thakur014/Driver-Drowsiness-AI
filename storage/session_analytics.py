import sqlite3
from statistics import mean


DB_PATH = "storage/driver_sessions.db"


class SessionAnalytics:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def get_session_ids(self):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM sessions ORDER BY id DESC"
            ).fetchall()
            return [row["id"] for row in rows]

    def get_session_summary(self, session_id):
        with self._connect() as conn:
            session = conn.execute(
                """
                SELECT *
                FROM sessions
                WHERE id = ?
                """,
                (session_id,)
            ).fetchone()

            if session is None:
                return None

            samples = conn.execute(
                """
                SELECT *
                FROM samples
                WHERE session_id = ?
                ORDER BY id
                """,
                (session_id,)
            ).fetchall()

            events = conn.execute(
                """
                SELECT *
                FROM events
                WHERE session_id = ?
                ORDER BY id
                """,
                (session_id,)
            ).fetchall()

        if not samples:
            return self._empty_summary(session, events)

        risks = [float(row["risk_score"]) for row in samples]
        ears = [float(row["ear"]) for row in samples]
        perclos = [float(row["perclos"]) for row in samples]
        mars = [float(row["mar"]) for row in samples]
        blink_rates = [float(row["blink_rate"]) for row in samples]
        yawns = [int(row["yawns_5min"]) for row in samples]

        normal_samples = sum(
            row["driver_state"] == "NORMAL"
            for row in samples
        )

        drowsy_samples = sum(
            "DROWS" in (row["driver_state"] or "").upper()
            or "DROWS" in (row["drowsiness_state"] or "").upper()
            for row in samples
        )

        distracted_samples = sum(
            "DISTRACT" in (row["driver_state"] or "").upper()
            or "DISTRACT" in (row["distraction_state"] or "").upper()
            for row in samples
        )

        phone_samples = sum(
            bool(row["phone_present"])
            for row in samples
        )

        phone_interaction_samples = sum(
            bool(row["phone_interaction"])
            for row in samples
        )

        event_types = [row["event_type"] for row in events]

        drowsiness_events = sum(
            event == "DROWSINESS"
            for event in event_types
        )

        distraction_events = sum(
            event in {
                "DISTRACTION",
                "HIGH RISK",
                "CRITICAL"
            }
            for event in event_types
        )

        phone_events = sum(
            event in {
                "PHONE_INTERACTION",
                "PHONE INTERACTION"
            }
            for event in event_types
        )

        warnings = sum(event == "WARNING" for event in event_types)
        high_risk = sum(event == "HIGH RISK" for event in event_types)
        critical = sum(event == "CRITICAL" for event in event_types)
        recovered = sum(event == "RECOVERED" for event in event_types)

        sample_count = len(samples)

        return {
            "session_id": session["id"],
            "started_at": session["started_at"],
            "ended_at": session["ended_at"],
            "duration_seconds": session["duration_seconds"] or 0.0,

            "sample_count": sample_count,

            "average_risk": round(mean(risks), 2),
            "maximum_risk": round(max(risks), 2),
            "minimum_risk": round(min(risks), 2),

            "average_ear": round(mean(ears), 4),
            "minimum_ear": round(min(ears), 4),

            "average_perclos": round(mean(perclos), 2),
            "maximum_perclos": round(max(perclos), 2),

            "average_mar": round(mean(mars), 4),
            "maximum_mar": round(max(mars), 4),

            "average_blink_rate": round(mean(blink_rates), 2),
            "maximum_yawns_5min": max(yawns),

            "drowsiness_events": drowsiness_events,
            "distraction_events": distraction_events,
            "phone_interaction_events": phone_events,

            "warning_alerts": warnings,
            "high_risk_alerts": high_risk,
            "critical_alerts": critical,
            "recovery_events": recovered,

            "normal_percentage": round(
                normal_samples / sample_count * 100, 2
            ),
            "drowsy_percentage": round(
                drowsy_samples / sample_count * 100, 2
            ),
            "distracted_percentage": round(
                distracted_samples / sample_count * 100, 2
            ),
            "phone_presence_percentage": round(
                phone_samples / sample_count * 100, 2
            ),
            "phone_interaction_percentage": round(
                phone_interaction_samples / sample_count * 100, 2
            ),

            "final_risk": session["final_risk"],
            "final_state": session["final_state"],
        }

    def _empty_summary(self, session, events):
        event_types = [row["event_type"] for row in events]

        return {
            "session_id": session["id"],
            "started_at": session["started_at"],
            "ended_at": session["ended_at"],
            "duration_seconds": session["duration_seconds"] or 0.0,
            "sample_count": 0,

            "average_risk": 0,
            "maximum_risk": 0,
            "minimum_risk": 0,

            "average_ear": 0,
            "minimum_ear": 0,
            "average_perclos": 0,
            "maximum_perclos": 0,
            "average_mar": 0,
            "maximum_mar": 0,
            "average_blink_rate": 0,
            "maximum_yawns_5min": 0,

            "drowsiness_events": event_types.count("DROWSINESS"),
            "distraction_events": 0,
            "phone_interaction_events": 0,

            "warning_alerts": event_types.count("WARNING"),
            "high_risk_alerts": event_types.count("HIGH RISK"),
            "critical_alerts": event_types.count("CRITICAL"),
            "recovery_events": event_types.count("RECOVERED"),

            "normal_percentage": 0,
            "drowsy_percentage": 0,
            "distracted_percentage": 0,
            "phone_presence_percentage": 0,
            "phone_interaction_percentage": 0,

            "final_risk": session["final_risk"],
            "final_state": session["final_state"],
        }


def print_summary(summary):
    if summary is None:
        print("Session not found.")
        return

    print("=" * 64)
    print("        DRIVER TRIP ANALYTICS")
    print("=" * 64)

    print(f"Session ID              : {summary['session_id']}")
    print(f"Duration                : {summary['duration_seconds']:.2f} sec")
    print(f"Samples                 : {summary['sample_count']}")

    print("-" * 64)
    print("RISK")
    print("-" * 64)
    print(f"Average Risk            : {summary['average_risk']}/100")
    print(f"Maximum Risk            : {summary['maximum_risk']}/100")
    print(f"Final Risk              : {summary['final_risk']}/100")

    print("-" * 64)
    print("DROWSINESS")
    print("-" * 64)
    print(f"Drowsiness Events       : {summary['drowsiness_events']}")
    print(f"Drowsy Time             : {summary['drowsy_percentage']}%")
    print(f"Average EAR             : {summary['average_ear']}")
    print(f"Minimum EAR             : {summary['minimum_ear']}")
    print(f"Average PERCLOS         : {summary['average_perclos']}%")
    print(f"Maximum PERCLOS         : {summary['maximum_perclos']}%")
    print(f"Average Blink Rate      : {summary['average_blink_rate']}/min")
    print(f"Maximum Yawns/5min      : {summary['maximum_yawns_5min']}")

    print("-" * 64)
    print("DISTRACTION / PHONE")
    print("-" * 64)
    print(f"Distraction Events      : {summary['distraction_events']}")
    print(f"Distracted Time         : {summary['distracted_percentage']}%")
    print(f"Phone Presence          : {summary['phone_presence_percentage']}%")
    print(f"Phone Interaction       : {summary['phone_interaction_percentage']}%")
    print(f"Phone Interaction Events: {summary['phone_interaction_events']}")

    print("-" * 64)
    print("ALERTS")
    print("-" * 64)
    print(f"Warnings                : {summary['warning_alerts']}")
    print(f"High Risk               : {summary['high_risk_alerts']}")
    print(f"Critical                : {summary['critical_alerts']}")
    print(f"Recoveries              : {summary['recovery_events']}")

    print("-" * 64)
    print("FINAL")
    print("-" * 64)
    print(f"Final State             : {summary['final_state']}")
    print("=" * 64)


if __name__ == "__main__":
    analytics = SessionAnalytics()

    session_ids = analytics.get_session_ids()

    if not session_ids:
        print("No sessions found in database.")
    else:
        print("Available Sessions:", session_ids)
        latest_session = session_ids[0]

        print(
            f"\nShowing latest session: {latest_session}\n"
        )

        summary = analytics.get_session_summary(
            latest_session
        )

        print_summary(summary)
