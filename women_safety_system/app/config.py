"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
INCIDENT_DIR = DATA_DIR / "incidents"
OUTBOX_FILE = DATA_DIR / "outbox.jsonl"
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "safety.db"))
GRAPH_PATH = DATA_DIR / "city_graph.json"
STATIC_DIR = BASE_DIR / "app" / "static"
for _d in (DATA_DIR, MODEL_DIR, INCIDENT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _f(name, default):
    return float(os.getenv(name, default))


# ---- decision thresholds -------------------------------------------------
RISK_THRESHOLD = _f("RISK_THRESHOLD", 0.65)        # ask user to confirm
CRITICAL_THRESHOLD = _f("CRITICAL_THRESHOLD", 0.85)  # single-window trigger
CONFIRM_TIMEOUT_SEC = _f("CONFIRM_TIMEOUT_SEC", 20)  # no reply -> auto alert
COOLDOWN_SEC = _f("COOLDOWN_SEC", 60)                # after "I'm safe"
SENSOR_STALE_SEC = _f("SENSOR_STALE_SEC", 12)        # drop module score after
SCORE_DECAY_TAU = _f("SCORE_DECAY_TAU", 10.0)         # exp. decay of old scores

# ---- sensor settings -----------------------------------------------------
MOTION_FS = 50          # Hz, windows are resampled to this rate
MOTION_WINDOW = 100     # samples (2 s)
AUDIO_SR = 16000
AUDIO_WINDOW_SEC = 2.0
VIDEO_FRAMES = 16       # frames per analysis window (~4 s at 4 fps)
VIDEO_SIZE = 96         # frames are resized to SIZE x SIZE grayscale
VIDEO_STRIDE = 4        # analyse every N new frames
ENABLE_PERSON_DETECTION = os.getenv("ENABLE_PERSON_DETECTION", "0") == "1"

# ---- notification channels (all optional) -------------------------------
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")
TWILIO_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_FROM = os.getenv("TWILIO_FROM_NUMBER", "")
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", "")
EMERGENCY_WEBHOOK_URL = os.getenv("EMERGENCY_WEBHOOK_URL", "")
