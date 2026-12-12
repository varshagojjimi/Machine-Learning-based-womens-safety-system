"""SafetyService: ties sensors -> ML modules -> fusion -> emergency state machine together."""
import base64
import threading
import time
from collections import deque

import cv2
import numpy as np

from . import config
from .db import Database
from .emergency import ALERT, PENDING, Dispatcher, EmergencyManager
from .modules import synthetic
from .modules.audio import AudioAnalyzer, pcm16_to_float
from .modules.motion import MotionAnalyzer, resample_window
from .modules.risk import MODULES, RiskEngine, TemporalSmoother, level_of
from .modules.route import RouteEngine
from .modules.vision import VisionAnalyzer, count_people, preprocess

FALL_FLOOR = 0.70   # a confident fall is always worth asking the user about


class Session:
    def __init__(self, sid, name):
        self.id, self.name = sid, name
        self.location = None
        self.scores = {}                      # module -> dict(score, label, ts)
        self.audio_ring = deque(maxlen=5)     # last ~10 s of audio (2 s chunks)
        self.snapshots = deque(maxlen=3)      # last JPEG evidence frames
        self.frames = deque(maxlen=config.VIDEO_FRAMES)
        self.frame_count = 0
        self.last_frame_t = 0.0
        self.smoother = TemporalSmoother()
        self.incident_id = None
        self.cooldown_until = 0.0
        self.safe_pin = self.duress_pin = None
        self.last_risk = {"probability": 0.0, "level": "SAFE", "smoothed": 0.0}
        self.created = time.time()


class SafetyService:
    def __init__(self, db_path=None):
        self.lock = threading.RLock()
        self.db = Database(db_path)
        self.motion, self.audio = MotionAnalyzer(), AudioAnalyzer()
        self.vision, self.risk = VisionAnalyzer(), RiskEngine()
        self.routes = RouteEngine()
        self.emergency = EmergencyManager(self.db, Dispatcher(self.routes))
        self.sessions = {}

    # ---------------- sessions
    def create_session(self, name, safe_pin=None, duress_pin=None):
        import uuid
        s = Session(uuid.uuid4().hex[:12], name or "User")
        s.safe_pin, s.duress_pin = safe_pin or None, duress_pin or None
        self.sessions[s.id] = s
        return s

    def get(self, sid):
        s = self.sessions.get(sid)
        if not s:
            raise KeyError(sid)
        return s

    # ---------------- module ingestion
    def _set(self, s, module, res, now):
        s.scores[module] = {"score": res["score"], "label": res["label"], "ts": now}

    def ingest_motion(self, s, samples, duration, now=None):
        now = now or time.time()
        w = resample_window(samples, duration)
        res = self.motion.analyze(w)
        self._set(s, "motion", res, now)
        return res, self.assess(s, now)

    def ingest_motion_window(self, s, window, now=None):
        now = now or time.time()
        res = self.motion.analyze(window)
        self._set(s, "motion", res, now)
        return res, self.assess(s, now)

    def ingest_audio(self, s, x, now=None):
        now = now or time.time()
        res = self.audio.analyze(x)
        s.audio_ring.append(np.asarray(x, dtype=np.float32))
        self._set(s, "audio", res, now)
        return res, self.assess(s, now)

    def ingest_frame(self, s, jpeg_bytes, now=None):
        now = now or time.time()
        img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("invalid image")
        if now - s.last_frame_t > 1.5:      # evidence snapshot every ~1.5 s
            s.snapshots.append((now, jpeg_bytes))
            s.last_frame_t = now
        s.frames.append(preprocess(img))
        s.frame_count += 1
        res = None
        if len(s.frames) == config.VIDEO_FRAMES and s.frame_count % config.VIDEO_STRIDE == 0:
            res = self.vision.analyze(np.stack(s.frames))
            if config.ENABLE_PERSON_DETECTION:
                res["people"] = count_people(img)
            self._set(s, "vision", res, now)
            return res, self.assess(s, now)
        return None, None

    def ingest_frames(self, s, frames, now=None):
        """frames: (T,S,S) uint8 array (already preprocessed) -> analysis."""
        now = now or time.time()
        res = self.vision.analyze(frames)
        self._set(s, "vision", res, now)
        return res, self.assess(s, now)

    def update_location(self, s, lat, lon, accuracy=None, speed=None, now=None):
        now = now or time.time()
        s.location = {"lat": lat, "lon": lon, "accuracy": accuracy, "speed": speed, "ts": now}
        self.emergency.on_location(s, now)

    # ---------------- fusion + decision
    def _effective_scores(self, s, now):
        out = {}
        for m in MODULES:
            d = s.scores.get(m)
            if d and now - d["ts"] <= config.SENSOR_STALE_SEC:
                out[m] = d["score"] * float(np.exp(-(now - d["ts"]) / config.SCORE_DECAY_TAU))
            else:
                out[m] = None
        return out

    def assess(self, s, now=None):
        now = now or time.time()
        with self.lock:
            self.emergency.tick(self.sessions.values(), now)
            eff = self._effective_scores(s, now)
            hour = time.localtime(now).tm_hour + time.localtime(now).tm_min / 60
            night = 1.0 if (hour >= 20 or hour < 5) else 0.0
            ctx = self.routes.risk_at(s.location["lat"], s.location["lon"], hour) if s.location else 0.3
            fused = self.risk.fuse(eff, ctx, night)
            m = s.scores.get("motion")
            if m and m["label"] == "fall" and eff.get("motion") and eff["motion"] >= 0.8:
                fused["probability"] = max(fused["probability"], FALL_FLOOR)
                fused["level"] = level_of(fused["probability"])
            dec = s.smoother.update(fused["probability"], now)
            fused.update(smoothed=dec["smoothed"], trigger=dec["trigger"])
            s.last_risk = fused
            incident = None
            if s.incident_id:
                incident = self.db.get_incident(s.incident_id)
            elif dec["trigger"] and now >= s.cooldown_until:
                scores = {k: (None if v is None else round(v, 3)) for k, v in eff.items()}
                reason = f"{dec['reason']} - dominant: {fused['dominant_module']}"
                incident = self.emergency.begin_confirmation(s, fused, reason, now, scores)
            return {"risk": fused, "effective_scores": eff, "incident": incident}

    def manual_sos(self, s, now=None):
        now = now or time.time()
        with self.lock:
            eff = self._effective_scores(s, now)
            return self.emergency.manual_sos(s, now, {k: v for k, v in eff.items()})

    def confirm_safe(self, s, pin=None, now=None):
        with self.lock:
            return self.emergency.confirm_safe(s, now or time.time(), pin)

    def status(self, s, now=None):
        now = now or time.time()
        with self.lock:
            self.emergency.tick(self.sessions.values(), now)
            incident = self.db.get_incident(s.incident_id) if s.incident_id else None
            eff = self._effective_scores(s, now)
            if not any(v is not None for v in eff.values()):  # nothing recent: let risk decay
                s.last_risk = {**s.last_risk, "probability": s.last_risk["probability"] * 0.85,
                               "smoothed": s.last_risk.get("smoothed", 0) * 0.85}
                s.last_risk["level"] = level_of(s.last_risk["probability"])
            mods = {m: ({"score": round(s.scores[m]["score"], 3), "label": s.scores[m]["label"],
                         "age_s": round(now - s.scores[m]["ts"], 1), "active": eff[m] is not None}
                        if m in s.scores else None) for m in MODULES}
            remaining = max(0, incident["deadline"] - now) if incident and incident["status"] == PENDING else None
            return {"session": s.id, "risk": s.last_risk, "modules": mods, "incident": incident,
                    "confirm_remaining_s": remaining, "location": s.location,
                    "thresholds": {"alert": config.RISK_THRESHOLD, "critical": config.CRITICAL_THRESHOLD}}

    # ---------------- scenario simulator (demo / testing without hardware)
    SCENARIOS = {
        "normal":      dict(motion="walk", audio="speech", video="calm_walk"),
        "false_alarm": dict(motion="stumble", audio="impact", video=None, once=True),
        "fall":        dict(motion="fall", audio="impact", video=None),
        "scream":      dict(motion=None, audio="scream", video=None),
        "violence":    dict(motion="struggle", audio="scream", video="fight"),
    }

    def simulate(self, s, scenario, seed=None):
        if scenario not in self.SCENARIOS:
            raise ValueError(f"unknown scenario; choose from {list(self.SCENARIOS)}")
        cfg = self.SCENARIOS[scenario]
        rng = np.random.default_rng(seed)
        t0 = time.time() - 4
        log = []
        for i in range(4):                # four 1-second steps of virtual time
            now = t0 + i
            if cfg.get("once") and i > 0:
                m, a, v = "walk", "speech", "calm_walk"   # spike was a single window only
            else:
                m, a, v = cfg["motion"], cfg["audio"], cfg["video"]
            if m:
                self.ingest_motion_window(s, synthetic.gen_motion_window(m, rng), now)
            if a:
                self.ingest_audio(s, synthetic.gen_audio_clip(a, rng), now)
            if v and i % 2 == 1:
                self.ingest_frames(s, synthetic.gen_video_clip(v, rng), now)
            r = self.assess(s, now + 0.5)
            log.append({"t": i, "probability": round(r["risk"]["probability"], 3), "smoothed": round(r["risk"]["smoothed"], 3),
                        "trigger": r["risk"]["trigger"]})
        return log
