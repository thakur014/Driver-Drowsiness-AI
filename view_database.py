import sqlite3

DB_PATH = "storage/driver_sessions.db"

conn = sqlite3.connect(DB_PATH)
conn.row_factory = sqlite3.Row

print("=" * 80)
print("DRIVER DROWSINESS - DATABASE VIEWER")
print("=" * 80)

tables = ["sessions", "samples", "events"]

for table in tables:
    try:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{table.upper():10} : {count} rows")
    except sqlite3.Error as e:
        print(f"{table.upper():10} : ERROR - {e}")

print("\n" + "=" * 80)
print("SESSIONS")
print("=" * 80)

rows = conn.execute("""
    SELECT id, started_at, ended_at,
           duration_seconds, final_risk, final_state
    FROM sessions
    ORDER BY id DESC
    LIMIT 10
""").fetchall()

if not rows:
    print("No sessions found.")
else:
    for r in rows:
        print(
            f"ID={r['id']} | "
            f"Start={r['started_at']} | "
            f"End={r['ended_at']} | "
            f"Duration={r['duration_seconds']}s | "
            f"Risk={r['final_risk']} | "
            f"State={r['final_state']}"
        )

print("\n" + "=" * 80)
print("LATEST SAMPLES")
print("=" * 80)

rows = conn.execute("""
    SELECT id, session_id, timestamp,
           risk_score, risk_level,
           driver_state, drowsiness_state,
           distraction_state, ear, perclos,
           mar, blink_rate, yawns_5min,
           gaze_direction, phone_present,
           phone_interaction
    FROM samples
    ORDER BY id DESC
    LIMIT 10
""").fetchall()

if not rows:
    print("No samples found.")
else:
    for r in rows:
        print(
            f"ID={r['id']} | Session={r['session_id']} | "
            f"Risk={r['risk_score']} {r['risk_level']} | "
            f"Driver={r['driver_state']} | "
            f"Drowsy={r['drowsiness_state']} | "
            f"Distraction={r['distraction_state']} | "
            f"EAR={r['ear']:.3f} | "
            f"PERCLOS={r['perclos']:.1f}% | "
            f"MAR={r['mar']:.3f} | "
            f"Yawns={r['yawns_5min']} | "
            f"Gaze={r['gaze_direction']} | "
            f"Phone={r['phone_present']} | "
            f"Interaction={r['phone_interaction']}"
        )

print("\n" + "=" * 80)
print("LATEST EVENTS")
print("=" * 80)

rows = conn.execute("""
    SELECT id, session_id, timestamp,
           event_type, severity,
           message, risk_score
    FROM events
    ORDER BY id DESC
    LIMIT 20
""").fetchall()

if not rows:
    print("No events found.")
else:
    for r in rows:
        print(
            f"ID={r['id']} | Session={r['session_id']} | "
            f"{r['event_type']} | Severity={r['severity']} | "
            f"Risk={r['risk_score']} | "
            f"{r['message']}"
        )

conn.close()

print("\n" + "=" * 80)
print("DATABASE VIEW COMPLETE")
print("=" * 80)
