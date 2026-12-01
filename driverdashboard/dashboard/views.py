from pathlib import Path
import sqlite3
import sys
import time
from pathlib import Path
from django.http import FileResponse, Http404, StreamingHttpResponse

from django.conf import settings
from django.shortcuts import render
from .user_db import connect_user_db, register_engine_run

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_process_manager import (
    start_ai_engine,
    stop_ai_engine,
    get_ai_engine_status,
    read_live_status,
)


# =========================================================
# DRIVER SESSION DATABASE
# =========================================================

DB_PATH = (
    Path(settings.BASE_DIR).parent
    / "storage"
    / "driver_sessions.db"
)


# =========================================================
# GET LATEST SESSION
# =========================================================

def get_latest_session():

    if not DB_PATH.exists():
        return None

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        row = connection.execute(
            """
            SELECT
                id,
                started_at,
                ended_at,
                duration_seconds,
                final_risk,
                final_state
            FROM sessions
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

        if row is None:
            return None

        session = dict(row)

        # Risk → Safety Score
        risk = session["final_risk"] or 0

        session["safety_score"] = max(
            0,
            min(100, 100 - risk)
        )

        return session

    finally:

        connection.close()


# =========================================================
# GET ALL DRIVER SESSIONS
# =========================================================

def get_all_sessions():

    if not DB_PATH.exists():
        return []

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        rows = connection.execute(
            """
            SELECT
                id,
                started_at,
                ended_at,
                duration_seconds,
                final_risk,
                final_state
            FROM sessions
            ORDER BY id DESC
            """
        ).fetchall()

        sessions = []

        for row in rows:

            session = dict(row)

            # ---------------------------------------------
            # Risk → Safety Score
            # ---------------------------------------------

            risk = session["final_risk"] or 0

            session["safety_score"] = max(
                0,
                min(100, 100 - risk)
            )

            # ---------------------------------------------
            # Safe defaults
            # ---------------------------------------------

            session["final_state"] = (
                session["final_state"]
                or "UNKNOWN"
            )

            session["duration_seconds"] = (
                session["duration_seconds"]
                or 0
            )

            sessions.append(session)

        return sessions

    finally:

        connection.close()

# =========================================================
# OVERALL DRIVER ANALYTICS
# =========================================================

def get_overall_analytics():

    if not DB_PATH.exists():
        return None

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        # -------------------------------------------------
        # SESSION OVERVIEW
        # -------------------------------------------------

        session_data = connection.execute(
            """
            SELECT
                COUNT(*) AS total_sessions,

                COALESCE(
                    SUM(duration_seconds),
                    0
                ) AS total_drive_time,

                COALESCE(
                    AVG(final_risk),
                    0
                ) AS average_final_risk,

                COALESCE(
                    MAX(final_risk),
                    0
                ) AS maximum_final_risk

            FROM sessions
            """
        ).fetchone()


        # -------------------------------------------------
        # SAMPLE ANALYTICS
        # -------------------------------------------------

        sample_data = connection.execute(
            """
            SELECT

                COUNT(*) AS total_samples,

                COALESCE(
                    AVG(risk_score),
                    0
                ) AS average_risk,

                COALESCE(
                    MAX(risk_score),
                    0
                ) AS maximum_risk,

                COALESCE(
                    AVG(ear),
                    0
                ) AS average_ear,

                COALESCE(
                    MIN(ear),
                    0
                ) AS minimum_ear,

                COALESCE(
                    AVG(perclos),
                    0
                ) AS average_perclos,

                COALESCE(
                    MAX(perclos),
                    0
                ) AS maximum_perclos,

                COALESCE(
                    AVG(mar),
                    0
                ) AS average_mar,

                COALESCE(
                    MAX(mar),
                    0
                ) AS maximum_mar,

                COALESCE(
                    AVG(blink_rate),
                    0
                ) AS average_blink_rate,

                COALESCE(
                    MAX(yawns_5min),
                    0
                ) AS maximum_yawns

            FROM samples
            """
        ).fetchone()


        # -------------------------------------------------
        # EVENT ANALYTICS
        # -------------------------------------------------

        event_data = connection.execute(
            """
            SELECT

                COUNT(*) AS total_events,

                SUM(
                    CASE
                        WHEN event_type = 'DROWSINESS'
                        THEN 1
                        ELSE 0
                    END
                ) AS drowsiness_events,

                SUM(
                    CASE
                        WHEN event_type = 'WARNING'
                        THEN 1
                        ELSE 0
                    END
                ) AS warning_events,

                SUM(
                    CASE
                        WHEN event_type = 'HIGH RISK'
                        THEN 1
                        ELSE 0
                    END
                ) AS high_risk_events,

                SUM(
                    CASE
                        WHEN event_type = 'CRITICAL'
                        THEN 1
                        ELSE 0
                    END
                ) AS critical_events,

                SUM(
                    CASE
                        WHEN event_type = 'RECOVERY'
                        THEN 1
                        ELSE 0
                    END
                ) AS recovery_events

            FROM events
            """
        ).fetchone()


        # -------------------------------------------------
        # BUILD RESULT
        # -------------------------------------------------

        analytics = {
            "total_sessions":
                session_data["total_sessions"] or 0,

            "total_drive_time":
                session_data["total_drive_time"] or 0,

            "average_final_risk":
                session_data["average_final_risk"] or 0,

            "maximum_final_risk":
                session_data["maximum_final_risk"] or 0,

            "total_samples":
                sample_data["total_samples"] or 0,

            "average_risk":
                sample_data["average_risk"] or 0,

            "maximum_risk":
                sample_data["maximum_risk"] or 0,

            "average_ear":
                sample_data["average_ear"] or 0,

            "minimum_ear":
                sample_data["minimum_ear"] or 0,

            "average_perclos":
                sample_data["average_perclos"] or 0,

            "maximum_perclos":
                sample_data["maximum_perclos"] or 0,

            "average_mar":
                sample_data["average_mar"] or 0,

            "maximum_mar":
                sample_data["maximum_mar"] or 0,

            "average_blink_rate":
                sample_data["average_blink_rate"] or 0,

            "maximum_yawns":
                sample_data["maximum_yawns"] or 0,

            "total_events":
                event_data["total_events"] or 0,

            "drowsiness_events":
                event_data["drowsiness_events"] or 0,

            "warning_events":
                event_data["warning_events"] or 0,

            "high_risk_events":
                event_data["high_risk_events"] or 0,

            "critical_events":
                event_data["critical_events"] or 0,

            "recovery_events":
                event_data["recovery_events"] or 0,
        }


        # -------------------------------------------------
        # SAFETY SCORE
        # -------------------------------------------------

        analytics["average_safety_score"] = max(
            0,
            min(
                100,
                100 - analytics["average_final_risk"]
            )
        )


        return analytics


    finally:

        connection.close()


# =========================================================
# ANALYTICS CHART DATA
# =========================================================

# =========================================================
# ANALYTICS CHART DATA
# =========================================================

def get_analytics_chart_data():

    if not DB_PATH.exists():
        return {
            "sessions": [],
            "events": [],
            "drowsiness": [],
            "distraction": [],
            "phone": [],
        }

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        # =================================================
        # SESSION RISK DATA
        # =================================================

        session_rows = connection.execute(
            """
            SELECT
                id,
                final_risk,
                final_state
            FROM sessions
            ORDER BY id ASC
            """
        ).fetchall()

        sessions = []

        for row in session_rows:

            sessions.append({
                "id": row["id"],
                "risk": row["final_risk"] or 0,
                "state": row["final_state"] or "UNKNOWN",
            })


        # =================================================
        # SAFETY EVENTS
        # SESSION_STARTED EXCLUDED
        # =================================================

        event_rows = connection.execute(
            """
            SELECT
                event_type,
                COUNT(*) AS event_count
            FROM events
            WHERE event_type != 'SESSION_STARTED'
            GROUP BY event_type
            ORDER BY event_count DESC
            """
        ).fetchall()

        events = []

        for row in event_rows:

            events.append({
                "type":
                    row["event_type"] or "UNKNOWN",

                "count":
                    row["event_count"] or 0,
            })


        # =================================================
        # DROWSINESS DATA — SESSION WISE
        # =================================================

        drowsiness_rows = connection.execute(
            """
            SELECT

                session_id,

                AVG(ear) AS average_ear,

                AVG(perclos) AS average_perclos,

                MAX(perclos) AS maximum_perclos,

                MAX(yawns_5min) AS maximum_yawns,

                AVG(blink_rate) AS average_blink_rate

            FROM samples

            GROUP BY session_id

            ORDER BY session_id ASC
            """
        ).fetchall()

        drowsiness = []

        for row in drowsiness_rows:

            drowsiness.append({

                "session_id":
                    row["session_id"],

                "average_ear":
                    row["average_ear"] or 0,

                "average_perclos":
                    row["average_perclos"] or 0,

                "maximum_perclos":
                    row["maximum_perclos"] or 0,

                "maximum_yawns":
                    row["maximum_yawns"] or 0,

                "average_blink_rate":
                    row["average_blink_rate"] or 0,

            })


        # =================================================
        # DISTRACTION DATA — SESSION WISE
        # =================================================

        distraction_rows = connection.execute(
            """
            SELECT

                session_id,

                SUM(
                    CASE
                        WHEN distraction_state != 'NORMAL'
                        THEN 1
                        ELSE 0
                    END
                ) AS distraction_samples,

                SUM(
                    CASE
                        WHEN ABS(head_yaw) > 15
                             OR ABS(head_pitch) > 15
                        THEN 1
                        ELSE 0
                    END
                ) AS head_away_samples,

                SUM(
                    CASE
                        WHEN gaze_direction NOT IN (
                            'CENTER',
                            'UNKNOWN'
                        )
                        THEN 1
                        ELSE 0
                    END
                ) AS gaze_away_samples

            FROM samples

            GROUP BY session_id

            ORDER BY session_id ASC
            """
        ).fetchall()

        distraction = []

        for row in distraction_rows:

            distraction.append({

                "session_id":
                    row["session_id"],

                "distraction_samples":
                    row["distraction_samples"] or 0,

                "head_away_samples":
                    row["head_away_samples"] or 0,

                "gaze_away_samples":
                    row["gaze_away_samples"] or 0,

            })


        # =================================================
        # PHONE BEHAVIOUR — SESSION WISE
        # =================================================

        phone_rows = connection.execute(
            """
            SELECT

                session_id,

                SUM(
                    CASE
                        WHEN phone_present = 1
                        THEN 1
                        ELSE 0
                    END
                ) AS phone_presence_samples,

                SUM(
                    CASE
                        WHEN phone_interaction = 1
                        THEN 1
                        ELSE 0
                    END
                ) AS phone_interaction_samples

            FROM samples

            GROUP BY session_id

            ORDER BY session_id ASC
            """
        ).fetchall()

        phone = []

        for row in phone_rows:

            phone.append({

                "session_id":
                    row["session_id"],

                "phone_presence_samples":
                    row["phone_presence_samples"] or 0,

                "phone_interaction_samples":
                    row["phone_interaction_samples"] or 0,

            })


        # =================================================
        # FINAL RESULT
        # =================================================

        return {

            "sessions":
                sessions,

            "events":
                events,

            "drowsiness":
                drowsiness,

            "distraction":
                distraction,

            "phone":
                phone,

        }


    finally:

        connection.close()


# =========================================================
# ANALYTICS PAGE
# =========================================================

def analytics(request):

    overall_analytics = get_overall_analytics()

    chart_data = get_analytics_chart_data()

    return render(
        request,
        "dashboard/analytics.html",
        {
            "analytics": overall_analytics,
            "chart_data": chart_data,
        }
    )


# =========================================================
# GET LATEST SAMPLE
# =========================================================

def get_latest_sample(session_id):

    if not DB_PATH.exists():
        return None

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        row = connection.execute(
            """
            SELECT
                timestamp,
                risk_score,
                risk_level,
                driver_state,
                drowsiness_state,
                distraction_state,
                ear,
                perclos,
                mar,
                blink_rate,
                yawns_5min,
                head_yaw,
                head_pitch,
                gaze_direction,
                phone_present,
                phone_interaction
            FROM samples
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (session_id,)
        ).fetchone()

        if row is None:
            return None

        return dict(row)

    finally:

        connection.close()


        # =========================================================
# SESSION ANALYTICS
# =========================================================

def get_session_analytics(session_id):

    if not DB_PATH.exists():
        return None

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        row = connection.execute(
            """
            SELECT
                COUNT(*) AS sample_count,

                AVG(risk_score) AS average_risk,
                MAX(risk_score) AS maximum_risk,

                AVG(ear) AS average_ear,
                MIN(ear) AS minimum_ear,

                AVG(perclos) AS average_perclos,
                MAX(perclos) AS maximum_perclos,

                AVG(mar) AS average_mar,
                MAX(mar) AS maximum_mar,

                AVG(blink_rate) AS average_blink_rate,
                MAX(yawns_5min) AS maximum_yawns,

                SUM(
                    CASE
                        WHEN drowsiness_state != 'NORMAL'
                        THEN 1
                        ELSE 0
                    END
                ) AS drowsiness_samples,

                SUM(
                    CASE
                        WHEN distraction_state != 'NORMAL'
                        THEN 1
                        ELSE 0
                    END
                ) AS distraction_samples,

                SUM(
                    CASE
                        WHEN phone_interaction = 1
                        THEN 1
                        ELSE 0
                    END
                ) AS phone_interaction_samples,

                SUM(
                    CASE
                        WHEN risk_level = 'WARNING'
                        THEN 1
                        ELSE 0
                    END
                ) AS warning_samples

            FROM samples

            WHERE session_id = ?
            """,
            (session_id,)
        ).fetchone()

        if row is None:
            return None

        return dict(row)

    finally:

        connection.close()


        # =========================================================
# RISK TIMELINE
# =========================================================

def get_risk_timeline(session_id):

    if not DB_PATH.exists():
        return []

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        rows = connection.execute(
            """
            SELECT
                timestamp,
                risk_score,
                risk_level
            FROM samples
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,)
        ).fetchall()

        timeline = []

        for row in rows:

            timeline.append({
                "timestamp": row["timestamp"],
                "risk_score": row["risk_score"] or 0,
                "risk_level": row["risk_level"] or "UNKNOWN",
            })

        return timeline

    finally:

        connection.close()


# =========================================================
# SESSION EVENTS FOR TIMELINE
# =========================================================

def get_session_events(session_id):

    if not DB_PATH.exists():
        return []

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        rows = connection.execute(
            """
            SELECT
                timestamp,
                event_type,
                severity,
                message,
                risk_score
            FROM events
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,)
        ).fetchall()

        events = []

        for row in rows:

            events.append({
                "timestamp": row["timestamp"],
                "event_type": row["event_type"],
                "severity": row["severity"],
                "message": row["message"],
                "risk_score": row["risk_score"] or 0,
            })

        return events

    finally:

        connection.close()

# =========================================================
# ALERTS CENTER
# =========================================================

def get_all_alerts():

    if not DB_PATH.exists():
        return []

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        rows = connection.execute(
            """
            SELECT

                id,
                session_id,
                timestamp,
                event_type,
                severity,
                message,
                risk_score

            FROM events

            WHERE event_type != 'SESSION_STARTED'

            ORDER BY id DESC
            """
        ).fetchall()


        alerts = []


        for row in rows:

            alert = dict(row)


            # ---------------------------------------------
            # SAFE DEFAULTS
            # ---------------------------------------------

            alert["event_type"] = (
                alert["event_type"]
                or "UNKNOWN"
            )


            alert["severity"] = (
                alert["severity"]
                or "INFO"
            )


            alert["message"] = (
                alert["message"]
                or "No alert message available."
            )


            alert["risk_score"] = (
                alert["risk_score"]
                or 0
            )


            # ---------------------------------------------
            # ALERT CATEGORY
            # ---------------------------------------------

            event_type = alert["event_type"]


            if event_type == "DROWSINESS":

                alert["category"] = "DROWSINESS"


            elif event_type in (
                "WARNING",
                "HIGH RISK",
                "CRITICAL"
            ):

                alert["category"] = "RISK"


            elif event_type == "RECOVERY":

                alert["category"] = "RECOVERY"


            elif (
                "DISTRACTION"
                in event_type.upper()
            ):

                alert["category"] = "DISTRACTION"


            elif (
                "PHONE"
                in event_type.upper()
            ):

                alert["category"] = "PHONE"


            else:

                alert["category"] = "OTHER"


            alerts.append(alert)


        return alerts


    finally:

        connection.close()


# =========================================================
# ALERTS PAGE
# =========================================================

def alerts(request):

    all_alerts = get_all_alerts()


    return render(
        request,
        "dashboard/alerts.html",
        {
            "alerts": all_alerts,
        }
    )
# =========================================================
# HOME
# =========================================================

def home(request):

    latest_session = get_latest_session()

    latest_sample = None
    session_analytics = None
    risk_timeline = []

    if latest_session:

        session_id = latest_session["id"]

        latest_sample = get_latest_sample(
            session_id
        )

        session_analytics = get_session_analytics(
            session_id
        )

        risk_timeline = get_risk_timeline(
            session_id
        )

    return render(
        request,
        "dashboard/home.html",
        {
            "latest_session": latest_session,
            "latest_sample": latest_sample,
            "session_analytics": session_analytics,
            "risk_timeline": risk_timeline,
        }
    )



# =========================================================
# SESSIONS HISTORY
# =========================================================

def sessions(request):

    all_sessions = get_all_sessions()

    return render(
        request,
        "dashboard/sessions.html",
        {
            "sessions": all_sessions,
        }
    )


# =========================================================
# SESSION DETAILS
# =========================================================

def session_details(request, session_id):

    if not DB_PATH.exists():
        return render(
            request,
            "dashboard/session_details.html",
            {
                "session": None,
                "analytics": None,
                "timeline": [],
            }
        )

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        # -------------------------------------------------
        # GET SESSION
        # -------------------------------------------------

        row = connection.execute(
            """
            SELECT
                id,
                started_at,
                ended_at,
                duration_seconds,
                final_risk,
                final_state
            FROM sessions
            WHERE id = ?
            """,
            (session_id,)
        ).fetchone()

        if row is None:

            return render(
                request,
                "dashboard/session_details.html",
                {
                    "session": None,
                    "analytics": None,
                    "timeline": [],
                }
            )

        session = dict(row)

        # -------------------------------------------------
        # SAFETY SCORE
        # -------------------------------------------------

        risk = session["final_risk"] or 0

        session["safety_score"] = max(
            0,
            min(100, 100 - risk)
        )

        # -------------------------------------------------
        # ANALYTICS
        # -------------------------------------------------

        analytics = get_session_analytics(session_id)

        # -------------------------------------------------
        # RISK TIMELINE
        # -------------------------------------------------

        timeline = get_risk_timeline(session_id)
        events = get_session_events(session_id)

        return render(
            request,
            "dashboard/session_details.html",
             {
                "session": session,
                "analytics": analytics,
                "timeline": timeline,
                "events": events,
             }
        )

    finally:

        connection.close()


def get_live_monitor_data():

    if not DB_PATH.exists():
        return {
            "active": False,
            "message": "Database not available",
        }

    connection = connect_user_db(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:

        # Latest session
        session = connection.execute(
            """
            SELECT
                id,
                started_at,
                ended_at,
                duration_seconds,
                final_risk,
                final_state
            FROM sessions
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

        if not session:
            return {
                "active": False,
                "message": "No driving session found",
            }

        # Latest live sample
        sample = connection.execute(
            """
            SELECT
                timestamp,
                risk_score,
                risk_level,
                driver_state,
                drowsiness_state,
                distraction_state,
                ear,
                perclos,
                mar,
                blink_rate,
                yawns_5min,
                head_yaw,
                head_pitch,
                gaze_direction,
                phone_present,
                phone_interaction
            FROM samples
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (session["id"],)
        ).fetchone()

        if not sample:
            return {
                "active": False,
                "message": "Waiting for live AI data",
                "session": dict(session),
            }

        return {
            "active": True,

            "session": dict(session),

            "sample": {
                "timestamp": sample["timestamp"],
                "risk_score": sample["risk_score"] or 0,
                "risk_level": sample["risk_level"] or "UNKNOWN",

                "driver_state": sample["driver_state"] or "NORMAL",

                "drowsiness_state":
                    sample["drowsiness_state"] or "NORMAL",

                "distraction_state":
                    sample["distraction_state"] or "NORMAL",

                "ear": sample["ear"] or 0,
                "perclos": sample["perclos"] or 0,
                "mar": sample["mar"] or 0,

                "blink_rate":
                    sample["blink_rate"] or 0,

                "yawns_5min":
                    sample["yawns_5min"] or 0,

                "head_yaw":
                    sample["head_yaw"] or 0,

                "head_pitch":
                    sample["head_pitch"] or 0,

                "gaze_direction":
                    sample["gaze_direction"] or "CENTER",

                "phone_present":
                    bool(sample["phone_present"]),

                "phone_interaction":
                    bool(sample["phone_interaction"]),
            },
        }

    finally:
        connection.close()

def live_monitor(request):

    live_data = get_live_monitor_data()

    return render(
        request,
        "dashboard/live_monitor.html",
        {
            "live_data": live_data,
        }
    )

from django.http import JsonResponse


def start_ai(request):

    if request.method != "POST":

        return JsonResponse(
            {
                "success": False,
                "message": "POST request required."
            },
            status=405
        )

    result = start_ai_engine(user_id=request.user.id)

    return JsonResponse(result)


def stop_ai(request):

    if request.method != "POST":

        return JsonResponse(
            {
                "success": False,
                "message": "POST request required."
            },
            status=405
        )

    result = stop_ai_engine()

    return JsonResponse(result)


def ai_status(request):

    status = get_ai_engine_status()

    return JsonResponse(status)

# =========================================================
# LIVE CAMERA FEED
# =========================================================
# Django does NOT open the webcam here.
# The AI engine owns the camera and continuously publishes
# the processed frame to storage/live_frame.jpg.
# Django streams that changing JPEG as MJPEG.
# =========================================================

def _owns_engine(user_id):

    status = read_live_status()

    return bool(
        status
        and status.get("alive")
        and str(status.get("user_id")) == str(user_id)
    )


def live_frame_stream(user_id):

    frame_path = (
        Path(settings.BASE_DIR).parent
        / "storage"
        / "live_frame.jpg"
    )

    last_check = 0.0

    while True:

        now = time.time()

        # Stop streaming when this user's engine is no longer running.
        if now - last_check > 1.0:

            last_check = now

            if not _owns_engine(user_id):
                break

        if frame_path.exists():

            try:

                frame_bytes = frame_path.read_bytes()

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Cache-Control: no-cache\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )

            except (OSError, PermissionError):
                pass

        time.sleep(0.08)


def live_camera(request):

    if not _owns_engine(request.user.id):
        raise Http404("Your live camera is not running.")

    response = StreamingHttpResponse(
        live_frame_stream(request.user.id),
        content_type="multipart/x-mixed-replace; boundary=frame"
    )

    response["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response["Pragma"] = "no-cache"
    response["Expires"] = "0"

    return response


def live_status(request):

    status = read_live_status()

    mine = bool(status) and str(status.get("user_id")) == str(request.user.id)

    if status and status.get("alive"):

        if not mine:
            return JsonResponse({"running": True, "busy": True})

        status["running"] = True

        return JsonResponse(status)

    return JsonResponse({
        "running": False,
        "last_session_id": status.get("session_id") if mine else None,
    })


# =========================================================
# LIVE DRIVER FRAME
# =========================================================

def live_frame(request):

    frame_path = (
        Path(settings.BASE_DIR).parent
        / "storage"
        / "live_frame.jpg"
    )

    if not frame_path.exists():

        raise Http404(
            "Live driver frame is not available."
        )

    return FileResponse(
        open(frame_path, "rb"),
        content_type="image/jpeg"
    )
# =========================================================
# BROWSER CAMERA FRAME TEST
# =========================================================

from django.http import JsonResponse
from pathlib import Path
from django.conf import settings


def receive_browser_frame(request):

    if request.method != "POST":
        return JsonResponse(
            {
                "success": False,
                "message": "POST request required."
            },
            status=405
        )

    if not request.body:
        return JsonResponse(
            {
                "success": False,
                "message": "No camera frame received."
            },
            status=400
        )

    frame_path = (
        Path(settings.BASE_DIR).parent
        / "storage"
        / "browser_frame.jpg"
    )

    frame_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        with open(frame_path, "wb") as file:
            file.write(request.body)

        return JsonResponse(
            {
                "success": True,
                "message": "Browser camera frame received.",
                "size": len(request.body)
            }
        )

    except Exception as error:

        return JsonResponse(
            {
                "success": False,
                "message": str(error)
            },
            status=500
        )