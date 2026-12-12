import numpy as np
import pytest

from app.modules import audio, motion, route, synthetic, vision
from app.modules.risk import RiskEngine, TemporalSmoother


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(123)


def test_motion_detects_events(rng):
    m = motion.MotionAnalyzer()
    for kind, label in [("fall", "fall"), ("struggle", "struggle"), ("walk", "normal"), ("run", "running")]:
        hits = sum(m.analyze(synthetic.gen_motion_window(kind, rng))["label"] == label for _ in range(20))
        assert hits >= 17, kind


def test_motion_resample_irregular():
    s = np.random.default_rng(0).normal(size=(37, 6))
    assert motion.resample_window(s, 1.7).shape == (100, 6)
    with pytest.raises(ValueError):
        motion.resample_window(np.zeros((3, 6)), 1)


def test_audio_scream_vs_normal(rng):
    a = audio.AudioAnalyzer()
    scream = np.mean([a.analyze(synthetic.gen_audio_clip("scream", rng))["score"] for _ in range(15)])
    help_ = np.mean([a.analyze(synthetic.gen_audio_clip("help", rng))["score"] for _ in range(15)])
    speech = np.mean([a.analyze(synthetic.gen_audio_clip("speech", rng))["score"] for _ in range(15)])
    traffic = np.mean([a.analyze(synthetic.gen_audio_clip("traffic", rng))["score"] for _ in range(15)])
    assert scream > 0.8 and help_ > 0.8 and speech < 0.2 and traffic < 0.2
    assert a.analyze(np.zeros(32000, np.float32))["label"] == "silence"


def test_audio_pcm_roundtrip():
    x = (np.sin(np.linspace(0, 100, 16000)) * 0.5).astype(np.float32)
    wav = audio.to_wav_bytes(x)
    assert wav[:4] == b"RIFF"
    pcm = (x * 32767).astype("<i2").tobytes()
    assert np.allclose(audio.pcm16_to_float(pcm), x, atol=1e-3)


def test_vision_violence_vs_normal(rng):
    v = vision.VisionAnalyzer()
    fight = np.mean([v.analyze(synthetic.gen_video_clip("fight", rng))["score"] for _ in range(8)])
    shake = np.mean([v.analyze(synthetic.gen_video_clip("camera_shake", rng))["score"] for _ in range(8)])
    walk = np.mean([v.analyze(synthetic.gen_video_clip("calm_walk", rng))["score"] for _ in range(8)])
    assert fight > 0.8 and shake < 0.3 and walk < 0.2


def test_route_is_safer_than_fastest():
    e = route.RouteEngine()
    for hour in (13, 23):
        r = e.plan((13.605, 79.395), (13.635, 79.425), hour)
        assert r["safest"]["avg_risk"] <= r["fastest"]["avg_risk"]
        assert r["safest"]["coords"][0] == r["fastest"]["coords"][0]
    assert e.nearest_services(13.62, 79.41)[0]["distance_m"] >= 0


def test_risk_fusion_behaviour():
    r = RiskEngine()
    strong = r.fuse({"audio": 0.95, "motion": 0.9, "vision": 0.9}, 0.4, 1)["probability"]
    weak = r.fuse({"audio": 0.1, "motion": 0.05}, 0.3, 0)["probability"]
    assert strong > 0.9 and weak < 0.1
    # monotonic in each sensor
    assert r.fuse({"audio": 0.9}, 0.3, 0)["probability"] >= r.fuse({"audio": 0.5}, 0.3, 0)["probability"]


def test_smoother_suppresses_single_spike_but_not_critical():
    s = TemporalSmoother(0.65, 0.85)
    assert not s.update(0.7, 0.0)["trigger"]           # one spike
    assert not s.update(0.1, 2.0)["trigger"]
    s.reset()
    assert s.update(0.95, 10.0)["trigger"]             # critical bypass
    s.reset()
    s.update(0.8, 0.0); s.update(0.8, 2.0)
    assert s.update(0.8, 4.0)["trigger"]               # sustained
