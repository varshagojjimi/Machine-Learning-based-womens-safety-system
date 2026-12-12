"""Emergency-response state machine and alert dispatcher.

IDLE -> PENDING_CONFIRMATION --(user confirms safe)--> CANCELLED (false alarm, cooldown)
                             \\--(timeout / manual SOS)--> ALERT_SENT --(user confirms safe)--> RESOLVED
While ALERT_SENT, the live location keeps being appended to the incident trail (tracking page).
"""
import base64
import json
import logging
import smtplib
import time
import urllib.parse
import urllib.request
import uuid
from email.message import EmailMessage

from . import config
from .modules.audio import to_wav_bytes

log = logging.getLogger("emergency")
PENDING, ALERT, RESOLVED, CANCELLED = "PENDING_CONFIRMATION", "ALERT_SENT", "RESOLVED", "CANCELLED"


class Dispatcher:
    """Sends the alert through every configured channel. The outbox file channel always works."""

    def __init__(self, route_engine=None):
        self.route_engine = route_engine

    def build_message(self, inc, name):
        loc = inc.get("location")
        maps = f"https://maps.google.com/?q={loc['lat']:.6f},{loc['lon']:.6f}" if loc else "location unavailable"
        track = f"{config.PUBLIC_BASE_URL}/track/{inc['id']}"
        return (f"EMERGENCY ALERT: {name} may be in danger ({inc['trigger']}, threat {inc['score']:.0%}). "
                f"Location: {maps}  Live tracking: {track}")

    def send_all(self, inc, name, contacts, evidence_urls):
        msg = self.build_message(inc, name)
        results = []
        for c in contacts:
            if c.get("phone"):
                results.append(self._sms(c, msg))
            if c.get("email"):
                results.append(self._email(c, msg, inc))
            if not c.get("phone") and not c.get("email"):
                results.append({"to": c["name"], "channel": "none", "ok": False, "detail": "no phone/email"})
        authorities = []
        loc = inc.get("location")
        if loc and self.route_engine and self.route_engine.in_coverage(loc["lat"], loc["lon"]):
            authorities = self.route_engine.nearest_services(loc["lat"], loc["lon"], k=3)
        results.append(self._webhook(inc, name, msg, authorities, evidence_urls))
        results.append(self._outbox(inc, name, msg, contacts, authorities, evidence_urls))
        return {"message": msg, "deliveries": results, "authorities_notified": authorities}

    # -- channels ---------------------------------------------------------------
    def _sms(self, contact, msg):
        if not (config.TWILIO_SID and config.TWILIO_TOKEN and config.TWILIO_FROM):
            return {"to": contact["name"], "channel": "sms", "ok": True, "simulated": True}
        try:
            url = f"https://api.twilio.com/2010-04-01/Accounts/{config.TWILIO_SID}/Messages.json"
            data = urllib.parse.urlencode({"To": contact["phone"], "From": config.TWILIO_FROM, "Body": msg}).encode()
            req = urllib.request.Request(url, data=data)
            tok = base64.b64encode(f"{config.TWILIO_SID}:{config.TWILIO_TOKEN}".encode()).decode()
            req.add_header("Authorization", f"Basic {tok}")
            urllib.request.urlopen(req, timeout=10).read()
            return {"to": contact["name"], "channel": "sms", "ok": True}
        except Exception as e:  # noqa
            log.exception("sms failed")
            return {"to": contact["name"], "channel": "sms", "ok": False, "detail": str(e)}

    def _email(self, contact, msg, inc):
        if not (config.SMTP_HOST and config.SMTP_FROM):
            return {"to": contact["name"], "channel": "email", "ok": True, "simulated": True}
        try:
            m = EmailMessage()
            m["Subject"], m["From"], m["To"] = "EMERGENCY ALERT - Women Safety System", config.SMTP_FROM, contact["email"]
            m.set_content(msg)
            with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=10) as s:
                s.starttls()
                if config.SMTP_USER:
                    s.login(config.SMTP_USER, config.SMTP_PASSWORD)
                s.send_message(m)
            return {"to": contact["name"], "channel": "email", "ok": True}
        except Exception as e:  # noqa
            log.exception("email failed")
            return {"to": contact["name"], "channel": "email", "ok": False, "detail": str(e)}

    def _webhook(self, inc, name, msg, authorities, evidence_urls):
        if not config.EMERGENCY_WEBHOOK_URL:
            return {"to": "authorities", "channel": "webhook", "ok": True, "simulated": True,
                    "detail": f"{len(authorities)} nearby services listed"}
        try:
            body = json.dumps({"incident": inc["id"], "user": name, "message": msg, "location": inc.get("location"),
                               "score": inc["score"], "evidence": evidence_urls, "nearby_services": authorities}).encode()
            req = urllib.request.Request(config.EMERGENCY_WEBHOOK_URL, data=body, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
            return {"to": "authorities", "channel": "webhook", "ok": True}
        except Exception as e:  # noqa
            log.exception("webhook failed")
            return {"to": "authorities", "channel": "webhook", "ok": False, "detail": str(e)}

    def _outbox(self, inc, name, msg, contacts, authorities, evidence_urls):
        rec = {"ts": time.time(), "incident": inc["id"], "user": name, "message": msg,
               "contacts": [c["name"] for c in contacts], "authorities": authorities, "evidence": evidence_urls}
        with open(config.OUTBOX_FILE, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log.warning("ALERT %s", msg)
        return {"to": "outbox", "channel": "file", "ok": True}


class EmergencyManager:
    def __init__(self, db, dispatcher):
        self.db, self.dispatcher = db, dispatcher

    # -- helpers ----------------------------------------------------------------
    def _save_evidence(self, inc, session):
        d = config.INCIDENT_DIR / inc["id"]
        d.mkdir(parents=True, exist_ok=True)
        urls = []
        for i, (ts, jpg) in enumerate(list(session.snapshots)):
            (d / f"image_{i}.jpg").write_bytes(jpg)
            urls.append(f"{config.PUBLIC_BASE_URL}/evidence/{inc['id']}/image_{i}.jpg")
        if session.audio_ring:
            import numpy as np
            audio = np.concatenate(list(session.audio_ring))
            (d / "audio.wav").write_bytes(to_wav_bytes(audio))
            urls.append(f"{config.PUBLIC_BASE_URL}/evidence/{inc['id']}/audio.wav")
        (d / "incident.json").write_text(json.dumps(inc, indent=2))
        return urls

    # -- transitions ------------------------------------------------------------
    def begin_confirmation(self, session, risk, reason, now, scores):
        inc = {"id": uuid.uuid4().hex[:16], "session_id": session.id, "user": session.name, "status": PENDING,
               "created": now, "deadline": now + config.CONFIRM_TIMEOUT_SEC, "trigger": reason,
               "score": risk["probability"], "level": risk["level"], "module_scores": scores,
               "location": session.location, "alert": None, "history": [[now, PENDING, reason]]}
        session.incident_id = inc["id"]
        self.db.save_incident(inc)
        return inc

    def manual_sos(self, session, now, scores):
        inc = self.db.get_incident(session.incident_id) if session.incident_id else None
        if inc and inc["status"] == ALERT:
            return inc
        if not inc or inc["status"] != PENDING:
            inc = self.begin_confirmation(session, {"probability": 1.0, "level": "CRITICAL"}, "manual SOS button", now, scores)
        return self.escalate(session, inc, now, "manual SOS button")

    def escalate(self, session, inc, now, reason=None):
        inc["status"] = ALERT
        inc["alert_time"] = now
        inc["location"] = session.location or inc.get("location")
        inc["history"].append([now, ALERT, reason or "no response to confirmation"])
        evidence = self._save_evidence(inc, session)
        inc["evidence"] = evidence
        inc["alert"] = self.dispatcher.send_all(inc, session.name, self.db.contacts(session.id), evidence)
        if inc["location"]:
            self.db.add_location(inc["id"], inc["location"]["lat"], inc["location"]["lon"], inc["location"].get("accuracy"), now)
        self.db.save_incident(inc)
        return inc

    def confirm_safe(self, session, now, pin=None):
        """Returns (incident, ui_resolved).  A duress PIN looks 'safe' in the UI but escalates silently."""
        inc = self.db.get_incident(session.incident_id) if session.incident_id else None
        if not inc or inc["status"] in (RESOLVED, CANCELLED):
            return inc, True
        if session.duress_pin and pin == session.duress_pin:
            if inc["status"] == PENDING:
                inc = self.escalate(session, inc, now, "duress PIN entered")
            inc["history"].append([now, "DURESS", "duress PIN - alert continues silently"])
            self.db.save_incident(inc)
            return inc, True
        if inc["status"] == ALERT and session.safe_pin and pin != session.safe_pin:
            raise PermissionError("wrong PIN")
        was_pending = inc["status"] == PENDING
        inc["status"] = CANCELLED if was_pending else RESOLVED
        inc["history"].append([now, inc["status"], "user confirmed safe"])
        self.db.save_incident(inc)
        if was_pending:
            self.db.add_feedback(session.id, inc["id"], "false_alarm", inc.get("module_scores"))
        session.cooldown_until = now + config.COOLDOWN_SEC
        session.incident_id = None
        session.smoother.reset()
        return inc, True

    def tick(self, sessions, now=None):
        """Escalate pending incidents whose confirmation window expired."""
        now = now or time.time()
        for s in list(sessions):
            if not s.incident_id:
                continue
            inc = self.db.get_incident(s.incident_id)
            if inc and inc["status"] == PENDING and now >= inc["deadline"]:
                self.escalate(s, inc, now)

    def on_location(self, session, now):
        if session.incident_id and session.location:
            inc = self.db.get_incident(session.incident_id)
            if inc and inc["status"] == ALERT:
                self.db.add_location(inc["id"], session.location["lat"], session.location["lon"],
                                     session.location.get("accuracy"), now)
