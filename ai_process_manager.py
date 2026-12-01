import json
import os
import subprocess
import sys
import time
from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

AI_ENGINE_MODULE = "fusion.live_fusion_engine"

AI_ENGINE_FILE = PROJECT_ROOT / "fusion" / "live_fusion_engine.py"

STORAGE_DIR = PROJECT_ROOT / "storage"
STOP_FLAG = STORAGE_DIR / "ai_engine_stop.flag"
LOG_FILE = STORAGE_DIR / "ai_engine.log"
STATUS_FILE = STORAGE_DIR / "live_status.json"
FRAME_FILE = STORAGE_DIR / "live_frame.jpg"

# Engine writes live_status.json several times per second.
# If it is older than this, the engine is considered offline.
HEARTBEAT_SECONDS = 4


# =========================================================
# PROCESS STATE
# =========================================================

_ai_process = None


def _engine_python():
    """
    Engine needs cv2, mediapipe, ultralytics.
    Use the project's own 'driver' virtual environment if it exists,
    so it works even if Django is started with a different Python.
    """
    for candidate in (
        PROJECT_ROOT / "driver" / "Scripts" / "python.exe",
        PROJECT_ROOT / "driver" / "bin" / "python",
    ):
        if candidate.exists():
            return str(candidate)

    return sys.executable


def _remove(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _log_tail(offset=0, lines=6):
    """Last lines of the engine log written after `offset` (this run only)."""
    try:
        with open(LOG_FILE, "rb") as file:
            file.seek(offset)
            text = file.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""

    return "\n".join(text.strip().splitlines()[-lines:])


# =========================================================
# LIVE STATUS (written by the engine)
# =========================================================

def read_live_status():
    try:
        data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    fresh = (time.time() - data.get("updated_at", 0)) < HEARTBEAT_SECONDS

    data["alive"] = bool(data.get("running")) and fresh

    return data


# =========================================================
# START AI ENGINE
# =========================================================

def start_ai_engine(user_id=None):

    global _ai_process

    status = read_live_status()

    process_running = (
        _ai_process is not None and _ai_process.poll() is None
    )

    if process_running or (status and status["alive"]):
        return {
            "success": False,
            "message": "AI Engine is already running.",
            "pid": _ai_process.pid if process_running else status.get("pid"),
        }

    _ai_process = None

    if not AI_ENGINE_FILE.exists():
        return {
            "success": False,
            "message": f"AI Engine file not found: {AI_ENGINE_FILE}",
        }

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    _remove(STOP_FLAG)
    _remove(STATUS_FILE)
    _remove(FRAME_FILE)

    env = os.environ.copy()
    env["DG_HEADLESS"] = "1"          # no OpenCV window, dashboard shows video
    env["PYTHONUNBUFFERED"] = "1"

    if user_id is not None:
        env["DG_USER_ID"] = str(user_id)   # session will belong to this user
    else:
        env.pop("DG_USER_ID", None)

    log_start = LOG_FILE.stat().st_size if LOG_FILE.exists() else 0

    log_file = open(LOG_FILE, "a", encoding="utf-8", buffering=1)

    creation_flags = 0

    if os.name == "nt":
        creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP

    try:
        _ai_process = subprocess.Popen(
            [_engine_python(), "-m", AI_ENGINE_MODULE],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
    except Exception as exc:
        log_file.close()
        _ai_process = None
        return {
            "success": False,
            "message": f"Failed to start AI Engine: {exc}",
        }

    # Crash on start (missing module, camera busy...) shows up quickly.
    time.sleep(3)

    if _ai_process.poll() is not None:
        _ai_process = None
        return {
            "success": False,
            "message": "AI Engine stopped right after start. " + _log_tail(log_start),
        }

    return {
        "success": True,
        "message": "AI Engine started.",
        "pid": _ai_process.pid,
    }


# =========================================================
# STOP AI ENGINE
# =========================================================

def stop_ai_engine():

    global _ai_process

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    STOP_FLAG.touch()

    # Engine checks the flag every frame, saves the session and exits.
    deadline = time.time() + 10

    while time.time() < deadline:

        process_running = (
            _ai_process is not None and _ai_process.poll() is None
        )

        status = read_live_status()

        if not process_running and not (status and status["alive"]):
            break

        time.sleep(0.3)

    if _ai_process is not None and _ai_process.poll() is None:

        try:
            _ai_process.terminate()
            _ai_process.wait(timeout=3)

        except Exception:
            try:
                _ai_process.kill()
            except Exception:
                pass

    _ai_process = None

    _remove(STOP_FLAG)

    return {
        "success": True,
        "message": "AI Engine stopped.",
    }


# =========================================================
# GET AI ENGINE STATUS
# =========================================================

def get_ai_engine_status():

    global _ai_process

    if _ai_process is not None:

        if _ai_process.poll() is None:
            return {
                "running": True,
                "pid": _ai_process.pid,
                "status": "RUNNING",
            }

        _ai_process = None

    status = read_live_status()

    if status and status["alive"]:
        return {
            "running": True,
            "pid": status.get("pid"),
            "status": "RUNNING",
        }

    return {
        "running": False,
        "pid": None,
        "status": "OFFLINE",
    }
