"""
Per-user data for the driver database (storage/driver_sessions.db).

The AI engine writes everything into ONE shared SQLite file, so every login
used to see the same sessions. This module:

1. adds a `user_id` column to `sessions` (once, automatically),
2. remembers which user pressed "Start AI" (table `engine_runs`),
3. gives every new session to the user who started the engine,
4. hands views a connection where `sessions`, `samples` and `events`
   only show the logged-in user's rows.

The existing queries in views.py do not need to change.
"""
import sqlite3
import threading

_local = threading.local()


def set_user_id(user_id):
    _local.user_id = user_id


def get_user_id():
    return getattr(_local, "user_id", None)


def _prepare(conn):
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }

    if "sessions" not in tables:
        return

    columns = [row[1] for row in conn.execute("PRAGMA table_info(sessions)")]

    if "user_id" not in columns:
        conn.execute("ALTER TABLE sessions ADD COLUMN user_id INTEGER")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS engine_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            baseline_id INTEGER NOT NULL
        )
        """
    )

    # A session belongs to the user whose engine run started right before it.
    conn.execute(
        """
        UPDATE sessions
        SET user_id = (
            SELECT r.user_id FROM engine_runs r
            WHERE r.baseline_id < sessions.id
            ORDER BY r.baseline_id DESC, r.id DESC
            LIMIT 1
        )
        WHERE user_id IS NULL
        """
    )
    conn.commit()


def register_engine_run(db_path, user_id):
    """Call right before the AI engine is started."""
    if user_id is None or not db_path.exists():
        return

    conn = sqlite3.connect(db_path, timeout=10)
    try:
        _prepare(conn)  # hand earlier sessions to the previous user first
        row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM sessions").fetchone()
        conn.execute(
            "INSERT INTO engine_runs (user_id, baseline_id) VALUES (?, ?)",
            (int(user_id), row[0]),
        )
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        conn.close()


def connect_user_db(db_path):
    """Same as sqlite3.connect, but only the logged-in user's data is visible."""
    conn = sqlite3.connect(db_path, timeout=10)

    try:
        _prepare(conn)
    except sqlite3.Error:
        pass

    user_id = get_user_id()
    mine = f"user_id = {int(user_id)}" if user_id is not None else "0"

    try:
        conn.execute(
            f"CREATE TEMP VIEW sessions AS "
            f"SELECT * FROM main.sessions WHERE {mine}"
        )
        for table in ("samples", "events"):
            conn.execute(
                f"CREATE TEMP VIEW {table} AS SELECT * FROM main.{table} "
                f"WHERE session_id IN (SELECT id FROM main.sessions WHERE {mine})"
            )
    except sqlite3.Error:
        pass

    return conn
