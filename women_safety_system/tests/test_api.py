import base64
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.modules import synthetic


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def sess(client):
    sid = client.post("/api/session", json={"name": "Tester", "safe_pin": "1234", "duress_pin": "9999"}).json()["session_id"]
    client.post("/api/contacts", json={"session_id": sid, "name": "Mom", "phone": "+910000000000", "email": "mom@example.com"})
    client.post("/api/location", json={"session_id": sid, "lat": 13.62, "lon": 79.41, "accuracy": 8})
    return sid


def status(client, sid):
    return client.get(f"/api/status/{sid}").json()


def test_normal_day_no_alert(client, sess):
    r = client.post("/api/simulate", json={"session_id": sess, "scenario": "normal", "seed": 1}).json()
    assert not any(s["trigger"] for s in r["steps"]) and r["status"]["incident"] is None


def test_single_false_alarm_spike_is_suppressed(client, sess):
    r = client.post("/api/simulate", json={"session_id": sess, "scenario": "false_alarm", "seed": 2}).json()
    assert r["status"]["incident"] is None


def test_violence_confirm_then_timeout_sends_alert(client, sess):
    r = client.post("/api/simulate", json={"session_id": sess, "scenario": "violence", "seed": 3}).json()
    inc = r["status"]["incident"]
    assert inc["status"] == "PENDING_CONFIRMATION" and r["status"]["confirm_remaining_s"] > 0
    # simulate no response: move the deadline into the past and let the ticker/status escalate
    from app.main import svc
    svc.emergency.tick(svc.sessions.values(), now=time.time() + 60)
    st = status(client, sess)
    assert st["incident"]["status"] == "ALERT_SENT"
    alert = st["incident"]["alert"]
    assert "maps.google.com" in alert["message"] and any(d["channel"] == "sms" for d in alert["deliveries"])
    assert alert["authorities_notified"], "nearby police/hospital should be listed"
    # live location keeps being recorded
    client.post("/api/location", json={"session_id": sess, "lat": 13.621, "lon": 79.411})
    pub = client.get(f"/api/incidents/{inc['id']}").json()
    assert len(pub["trail"]) >= 2
    # PIN required to stand down
    assert client.post("/api/confirm-safe", json={"session_id": sess, "pin": "0000"}).status_code == 403
    assert client.post("/api/confirm-safe", json={"session_id": sess, "pin": "1234"}).json()["resolved"]
    assert client.get(f"/api/incidents/{inc['id']}").json()["status"] == "RESOLVED"


def test_user_confirms_safe_cancels_and_cooldown(client, sess):
    client.post("/api/simulate", json={"session_id": sess, "scenario": "scream", "seed": 4})
    assert status(client, sess)["incident"]["status"] == "PENDING_CONFIRMATION"
    client.post("/api/confirm-safe", json={"session_id": sess})
    st = status(client, sess)
    assert st["incident"] is None
    client.post("/api/simulate", json={"session_id": sess, "scenario": "scream", "seed": 5})
    assert status(client, sess)["incident"] is None, "cooldown after 'I'm safe'"


def test_manual_sos_alerts_immediately(client, sess):
    inc = client.post("/api/sos", json={"session_id": sess}).json()["incident"]
    assert inc["status"] == "ALERT_SENT"


def test_duress_pin_keeps_alert_running(client, sess):
    client.post("/api/sos", json={"session_id": sess})
    r = client.post("/api/confirm-safe", json={"session_id": sess, "pin": "9999"}).json()
    assert r["resolved"] and r["incident"]["status"] == "ALERT_SENT"


def test_raw_sensor_endpoints(client, sess):
    rng = np.random.default_rng(0)
    w = synthetic.gen_motion_window("fall", rng)
    r = client.post("/api/sensors/motion", json={"session_id": sess, "samples": w.tolist(), "duration_s": 2.0}).json()
    assert r["module"]["label"] == "fall"
    pcm = (synthetic.gen_audio_clip("scream", rng) * 32767).astype("<i2").tobytes()
    r = client.post("/api/sensors/audio", json={"session_id": sess, "pcm16_b64": base64.b64encode(pcm).decode()}).json()
    assert r["module"]["score"] > 0.7
    import cv2
    clip = synthetic.gen_video_clip("fight", rng)
    last = None
    for i in range(config.VIDEO_FRAMES + 4):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(clip[i % len(clip)], cv2.COLOR_GRAY2BGR))
        last = client.post("/api/sensors/frame", json={"session_id": sess, "jpeg_b64": base64.b64encode(buf).decode()}).json()
    assert client.get(f"/api/status/{sess}").json()["modules"]["vision"] is not None


def test_route_api(client):
    r = client.post("/api/route", json={"start": [13.605, 79.395], "end": [13.635, 79.425], "hour": 22}).json()
    assert r["risk_reduction_pct"] >= 0 and len(r["safest"]["coords"]) > 2
    assert client.post("/api/route", json={"start": [0, 0], "end": [1, 1]}).status_code == 422
    assert len(client.get("/api/route/risk-map?hour=22").json()["edges"]) > 100


def test_pages(client):
    assert client.get("/").status_code == 200 and client.get("/track/abc").status_code == 200
    assert client.get("/api/status/nope").status_code == 404
