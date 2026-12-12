"""FastAPI application: REST API + dashboard + public tracking page."""
import asyncio
import base64
import contextlib
import time
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .modules.audio import pcm16_to_float
from .pipeline import SafetyService

svc: Optional[SafetyService] = None


@contextlib.asynccontextmanager
async def lifespan(app):
    global svc
    svc = SafetyService()

    async def ticker():  # escalates unanswered confirmations even if the phone went silent
        while True:
            await asyncio.sleep(1)
            with svc.lock:
                svc.emergency.tick(svc.sessions.values())

    task = asyncio.create_task(ticker())
    yield
    task.cancel()


app = FastAPI(title="ML-Based Integrated Women Safety System", version="1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")
app.mount("/evidence", StaticFiles(directory=config.INCIDENT_DIR), name="evidence")


def _sess(sid):
    try:
        return svc.get(sid)
    except KeyError:
        raise HTTPException(404, "unknown session - create one with POST /api/session")


# ------------------------------------------------------------------ schemas
class SessionIn(BaseModel):
    name: str = "User"
    safe_pin: Optional[str] = None
    duress_pin: Optional[str] = None


class ContactIn(BaseModel):
    session_id: str
    name: str
    phone: str = ""
    email: str = ""


class MotionIn(BaseModel):
    session_id: str
    samples: List[List[float]] = Field(..., description="rows of [ax,ay,az,gx,gy,gz]; m/s^2 and rad/s")
    duration_s: float = 2.0


class AudioIn(BaseModel):
    session_id: str
    sample_rate: int = 16000
    pcm16_b64: str


class FrameIn(BaseModel):
    session_id: str
    jpeg_b64: str


class LocationIn(BaseModel):
    session_id: str
    lat: float
    lon: float
    accuracy: Optional[float] = None
    speed: Optional[float] = None


class SessionRef(BaseModel):
    session_id: str
    pin: Optional[str] = None


class SimIn(BaseModel):
    session_id: str
    scenario: str
    seed: Optional[int] = None


class RouteIn(BaseModel):
    start: List[float]
    end: List[float]
    hour: Optional[float] = None
    mode: str = "safest"


# -------------------------------------------------------------------- pages
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/track/{incident_id}", include_in_schema=False)
def track_page(incident_id: str):
    return FileResponse(config.STATIC_DIR / "track.html")


@app.get("/api/health")
def health():
    return {"ok": True, "time": time.time(), "thresholds": {"alert": config.RISK_THRESHOLD, "critical": config.CRITICAL_THRESHOLD,
                                                            "confirm_timeout_s": config.CONFIRM_TIMEOUT_SEC}}


# ------------------------------------------------------------ session/contacts
@app.post("/api/session")
def create_session(body: SessionIn):
    s = svc.create_session(body.name, body.safe_pin, body.duress_pin)
    return {"session_id": s.id, "name": s.name}


@app.post("/api/contacts")
def add_contact(c: ContactIn):
    _sess(c.session_id)
    return {"id": svc.db.add_contact(c.session_id, c.name, c.phone, c.email)}


@app.get("/api/contacts/{sid}")
def list_contacts(sid: str):
    _sess(sid)
    return svc.db.contacts(sid)


@app.delete("/api/contacts/{sid}/{cid}")
def del_contact(sid: str, cid: int):
    _sess(sid)
    svc.db.delete_contact(sid, cid)
    return {"ok": True}


# ----------------------------------------------------------------- sensors
def _wrap(module_res, assessed):
    return {"module": module_res, "assessment": assessed and {k: assessed[k] for k in ("risk",)}}


@app.post("/api/sensors/motion")
def sensors_motion(b: MotionIn):
    s = _sess(b.session_id)
    try:
        with svc.lock:
            res, a = svc.ingest_motion(s, b.samples, b.duration_s)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return _wrap(res, a)


@app.post("/api/sensors/audio")
def sensors_audio(b: AudioIn):
    s = _sess(b.session_id)
    x = pcm16_to_float(base64.b64decode(b.pcm16_b64), b.sample_rate)
    if len(x) < 4000:
        raise HTTPException(422, "need at least 0.25 s of audio")
    with svc.lock:
        res, a = svc.ingest_audio(s, x)
    return _wrap(res, a)


@app.post("/api/sensors/frame")
def sensors_frame(b: FrameIn):
    s = _sess(b.session_id)
    try:
        with svc.lock:
            res, a = svc.ingest_frame(s, base64.b64decode(b.jpeg_b64))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"module": res, "assessment": a and {"risk": a["risk"]}}


@app.post("/api/location")
def location(b: LocationIn):
    s = _sess(b.session_id)
    with svc.lock:
        svc.update_location(s, b.lat, b.lon, b.accuracy, b.speed)
    return {"ok": True}


# -------------------------------------------------------------- state + SOS
@app.get("/api/status/{sid}")
def status(sid: str):
    return svc.status(_sess(sid))


@app.post("/api/sos")
def sos(b: SessionRef):
    inc = svc.manual_sos(_sess(b.session_id))
    return {"incident": inc}


@app.post("/api/confirm-safe")
def confirm_safe(b: SessionRef):
    s = _sess(b.session_id)
    try:
        inc, ok = svc.confirm_safe(s, b.pin)
    except PermissionError:
        raise HTTPException(403, "wrong PIN")
    return {"resolved": ok, "incident": inc}


@app.get("/api/incidents/{sid}/history")
def history(sid: str):
    _sess(sid)
    return svc.db.incidents(sid)


@app.get("/api/incidents/{incident_id}")
def incident(incident_id: str):
    """Public (unguessable id) - used by the tracking page that trusted contacts open."""
    inc = svc.db.get_incident(incident_id)
    if not inc:
        raise HTTPException(404, "incident not found")
    return {"id": inc["id"], "user": inc["user"], "status": inc["status"], "trigger": inc["trigger"],
            "score": inc["score"], "created": inc["created"], "alert_time": inc.get("alert_time"),
            "evidence": inc.get("evidence", []), "trail": svc.db.trail(incident_id),
            "nearby_services": inc.get("alert", {}) and inc["alert"].get("authorities_notified", [])}


# ------------------------------------------------------------------- routes
@app.post("/api/route")
def route(b: RouteIn):
    hour = b.hour if b.hour is not None else time.localtime().tm_hour
    if not (svc.routes.in_coverage(*b.start, margin_m=1500) and svc.routes.in_coverage(*b.end, margin_m=1500)):
        raise HTTPException(422, "start/end outside the mapped area - see /api/route/bounds")
    return svc.routes.plan(tuple(b.start), tuple(b.end), hour, b.mode)


@app.get("/api/route/bounds")
def bounds():
    return svc.routes.bounds()


@app.get("/api/route/risk-map")
def risk_map(hour: Optional[float] = None):
    hour = hour if hour is not None else time.localtime().tm_hour
    return {"hour": hour, "edges": svc.routes.risk_map(hour), "services": svc.routes.services}


# --------------------------------------------------------------- simulation
@app.post("/api/simulate")
def simulate(b: SimIn):
    s = _sess(b.session_id)
    try:
        log = svc.simulate(s, b.scenario, b.seed)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"scenario": b.scenario, "steps": log, "status": svc.status(s)}


@app.get("/api/simulate/scenarios")
def scenarios():
    return list(svc.SCENARIOS)
