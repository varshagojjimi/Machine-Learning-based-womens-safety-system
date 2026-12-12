"""Synthetic data generators.

Public datasets for this problem (SisFall, RWF-2000, AudioSet screams ...) are large and
licence-restricted, so the repository ships physically-motivated generators that let every
model be trained and tested out-of-the-box.  Replace them with real data via
`training/train_real.py` for a production-grade system.
"""
import cv2
import numpy as np

from .. import config

# ------------------------------------------------------------------ motion
MOTION_CLASSES = ["normal", "running", "fall", "struggle"]
MOTION_KINDS = {  # kind -> class index
    "idle": 0, "walk": 0, "stumble": 0, "run": 1, "fall": 2, "struggle": 3,
}


def _unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def gen_motion_window(kind, rng, n=config.MOTION_WINDOW, fs=config.MOTION_FS):
    """Returns (n, 6) array: ax, ay, az [m/s^2, incl. gravity], gx, gy, gz [rad/s]."""
    t = np.arange(n) / fs
    g = 9.81
    grav = _unit(rng) * g
    acc = np.tile(grav, (n, 1))
    gyro = np.zeros((n, 3))
    if kind == "walk":
        f, amp, ph = rng.uniform(1.6, 2.3), rng.uniform(1.0, 3.2), rng.uniform(0, 6.28)
        acc += amp * np.sin(2 * np.pi * f * t + ph)[:, None] * _unit(rng)
        gyro += rng.uniform(0.2, 1.0) * np.sin(2 * np.pi * f * t)[:, None] * _unit(rng)
    elif kind == "run":
        f, amp, ph = rng.uniform(2.5, 3.5), rng.uniform(6.0, 13.0), rng.uniform(0, 6.28)
        acc += amp * np.sin(2 * np.pi * f * t + ph)[:, None] * _unit(rng)
        acc += 0.3 * amp * np.sin(4 * np.pi * f * t)[:, None] * _unit(rng)
        gyro += rng.uniform(1.5, 4.0) * np.sin(2 * np.pi * f * t)[:, None] * _unit(rng)
    elif kind == "stumble":  # hard negative: jolt without free-fall
        t0 = rng.integers(20, 70)
        acc[t0:t0 + 4] += _unit(rng) * rng.uniform(8, 16)
        gyro[t0:t0 + 8] += _unit(rng) * rng.uniform(1, 3)
    elif kind == "fall":
        t0 = rng.integers(15, 55)
        k = rng.integers(7, 18)
        acc[t0:t0 + k] *= rng.uniform(0.0, 0.3)               # free-fall
        acc[t0 + k:t0 + k + 3] += _unit(rng) * rng.uniform(26, 50)  # impact
        gyro[t0:t0 + k + 8] += _unit(rng) * rng.uniform(2, 6)  # tumbling
        new_g = _unit(rng) * g
        acc[t0 + k + 3:] = new_g                               # lying still, new orientation
    elif kind == "struggle":
        for _ in range(rng.integers(2, 4)):
            f, amp = rng.uniform(3, 9), rng.uniform(3.5, 10.0)
            acc += amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))[:, None] * _unit(rng)
        acc += np.cumsum(rng.normal(0, 0.6, size=(n, 3)), axis=0) * rng.uniform(0.2, 0.8)
        gyro += rng.uniform(2.0, 6.0) * np.sin(2 * np.pi * rng.uniform(2, 7) * t)[:, None] * _unit(rng)
        gyro += rng.normal(0, 1.2, size=(n, 3))
    # idle: gravity only
    acc += rng.normal(0, rng.uniform(0.05, 0.3), size=acc.shape)
    gyro += rng.normal(0, rng.uniform(0.01, 0.1), size=gyro.shape)
    return np.hstack([acc, gyro])


def make_motion_dataset(n_per_kind=250, seed=0):
    from .motion import extract_features
    rng = np.random.default_rng(seed)
    X, y = [], []
    for kind, cls in MOTION_KINDS.items():
        for _ in range(n_per_kind):
            X.append(extract_features(gen_motion_window(kind, rng)))
            y.append(cls)
    return np.array(X), np.array(y)


# ------------------------------------------------------------------- audio
AUDIO_KINDS = {  # kind -> 1 distress / 0 normal
    "scream": 1, "help": 1,
    "speech": 0, "shout": 0, "traffic": 0, "music": 0, "impact": 0, "silence": 0, "laugh": 0,
}


def _harmonics(f0, sr, n_harm, decay, formants=None):
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = np.zeros_like(f0)
    for k in range(1, n_harm + 1):
        fk = f0 * k
        w = 1.0 / k ** decay
        if formants:
            w = w * (0.05 + sum(np.exp(-0.5 * ((fk - fc) / bw) ** 2) for fc, bw in formants))
        sig += w * (fk < sr / 2 * 0.95) * np.sin(k * phase)
    return sig


def _lowpass_noise(n, sr, cutoff, rng):
    spec = np.fft.rfft(rng.normal(size=n))
    f = np.fft.rfftfreq(n, 1 / sr)
    return np.fft.irfft(spec / (1 + (f / cutoff) ** 2), n)


def _norm(x, level):
    return x / (np.abs(x).max() + 1e-9) * level


def gen_audio_clip(kind, rng, sr=config.AUDIO_SR, dur=config.AUDIO_WINDOW_SEC):
    n = int(sr * dur)
    t = np.arange(n) / sr
    if kind == "scream":
        base = rng.uniform(550, 1500)
        f0 = base * (1 + rng.uniform(-0.1, 0.25) * t / dur)
        f0 *= 1 + rng.uniform(0.02, 0.05) * np.sin(2 * np.pi * rng.uniform(5, 7) * t)
        sig = _harmonics(f0, sr, 10, rng.uniform(0.4, 0.8))
        t0, d = rng.uniform(0, 0.6), rng.uniform(0.8, 1.8)
        env = np.clip((t - t0) / 0.03, 0, 1) * np.clip((t0 + d - t) / 0.15, 0, 1)
        sig = np.tanh(rng.uniform(1, 3) * sig) * env
        sig += rng.normal(0, rng.uniform(0.02, 0.2), n) * env
        sig = _norm(sig, rng.uniform(0.4, 0.95))
    elif kind == "help":
        base = rng.uniform(300, 700)
        f0 = base * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(1, 2) * t))
        sig = _harmonics(f0, sr, 12, 0.7, [(rng.uniform(600, 900), 150), (rng.uniform(1200, 1800), 250)])
        env = sum(np.exp(-0.5 * ((t - c) / 0.18) ** 2) for c in np.sort(rng.uniform(0.2, 1.8, rng.integers(2, 4))))
        sig = _norm(sig * env, rng.uniform(0.4, 0.9)) + rng.normal(0, 0.02, n)
    elif kind in ("speech", "shout"):
        shout = kind == "shout"
        base = rng.uniform(180, 380) if shout else rng.uniform(85, 260)
        f0 = base * (1 + 0.1 * np.sin(2 * np.pi * rng.uniform(0.3, 1.2) * t))
        forms = [(rng.uniform(400, 800), 120), (rng.uniform(1000, 2000), 200), (rng.uniform(2200, 3000), 250)]
        sig = _harmonics(f0, sr, 25, 1.0, forms)
        env = (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2.5, 5) * t + rng.uniform(0, 6.28))) ** 1.5
        env *= (np.sin(2 * np.pi * rng.uniform(0.4, 1.0) * t) > -0.6)
        sig = _norm(sig * env, rng.uniform(0.5, 0.9) if shout else rng.uniform(0.05, 0.5))
        sig += rng.normal(0, 0.005, n)
    elif kind == "traffic":
        sig = _lowpass_noise(n, sr, rng.uniform(150, 500), rng)
        sig *= 1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * t)
        sig = _norm(sig, rng.uniform(0.1, 0.6))
    elif kind == "music":
        sig = np.zeros(n)
        for _ in range(3):
            f = rng.uniform(200, 1200)
            sig += np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) + 0.2 * np.sin(6 * np.pi * f * t)
        sig *= 1 + 0.3 * np.sin(2 * np.pi * rng.uniform(3, 6) * t)
        sig = _norm(sig, rng.uniform(0.1, 0.5)) + rng.normal(0, 0.003, n)
    elif kind == "impact":  # claps / door slams
        sig = np.zeros(n)
        for c in rng.uniform(0.1, 1.8, rng.integers(1, 4)):
            i = int(c * sr)
            m = min(n - i, int(0.15 * sr))
            sig[i:i + m] += rng.normal(0, 1, m) * np.exp(-np.arange(m) / (0.02 * sr))
        sig = _norm(sig, rng.uniform(0.3, 0.9)) + rng.normal(0, 0.005, n)
    elif kind == "laugh":
        f0 = rng.uniform(250, 450) * np.ones(n)
        sig = _harmonics(f0, sr, 10, 1.0, [(800, 200), (1800, 300)])
        sig *= (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(5, 7) * t)) ** 2
        sig = _norm(sig, rng.uniform(0.2, 0.6)) + rng.normal(0, 0.01, n)
    else:  # silence / room noise
        sig = rng.normal(0, rng.uniform(0.001, 0.02), n)
    if kind not in ("silence",):  # ambient background
        sig = sig + _lowpass_noise(n, sr, rng.uniform(300, 4000), rng) * rng.uniform(0.002, 0.08) * (np.abs(sig).max() + 0.05)
    return np.clip(sig, -1, 1).astype(np.float32)


def make_audio_dataset(n_per_kind=120, seed=0):
    from .audio import extract_features
    rng = np.random.default_rng(seed)
    X, y = [], []
    for kind, cls in AUDIO_KINDS.items():
        reps = n_per_kind if cls else int(n_per_kind * 0.4)  # 2 distress kinds vs 7 normal kinds
        for _ in range(reps):
            clip = gen_audio_clip(kind, rng)
            if rng.random() < 0.5:  # augmentation: add background noise, SNR 8-30 dB
                sig = np.sqrt((clip ** 2).mean() + 1e-12)
                clip = np.clip(clip + rng.normal(0, sig / 10 ** (rng.uniform(8, 30) / 20), clip.shape), -1, 1).astype(np.float32)
            X.append(extract_features(clip))
            y.append(cls)
    return np.array(X), np.array(y)


# ------------------------------------------------------------------- video
VIDEO_KINDS = {
    "calm_walk": 0, "crowd": 0, "run": 0, "camera_shake": 0, "static": 0,
    "fight": 1, "struggle": 1,
}


def _person(img, x, y, intensity, arms=None):
    x, y = int(x), int(y)
    cv2.ellipse(img, (x, y), (4, 10), 0, 0, 360, intensity, -1)       # torso
    cv2.circle(img, (x, y - 14), 4, intensity, -1)                      # head
    if arms is not None:
        for ang in arms:
            cv2.line(img, (x, y - 5), (int(x + 13 * np.cos(ang)), int(y - 5 + 13 * np.sin(ang))), intensity, 2)


def gen_video_clip(kind, rng, T=config.VIDEO_FRAMES, S=config.VIDEO_SIZE):
    bg = cv2.GaussianBlur(rng.normal(rng.uniform(70, 130), 25, (S, S)).astype(np.float32), (0, 0), 3)
    if kind == "static":
        persons = []
    elif kind == "crowd":
        persons = [dict(p=rng.uniform(15, S - 15, 2), v=_rv(rng, 0.3, 1.2)) for _ in range(rng.integers(4, 8))]
    elif kind in ("fight", "struggle"):
        c = rng.uniform(25, S - 25, 2)
        persons = [dict(p=c + rng.uniform(-10, 10, 2), v=np.zeros(2)) for _ in range(rng.integers(2, 4))]
    elif kind == "run":
        persons = [dict(p=rng.uniform(10, 30, 2), v=_rv(rng, 3.0, 6.0)) for _ in range(rng.integers(1, 3))]
    else:  # calm_walk, camera_shake
        persons = [dict(p=rng.uniform(15, S - 15, 2), v=_rv(rng, 0.3, 1.6)) for _ in range(rng.integers(1, 4))]
    inten = [rng.uniform(20, 235) for _ in persons]
    centre = np.array([S / 2, S / 2]) + 0.0
    freq = rng.uniform(0.25, 0.5)
    frames = []
    for i in range(T):
        img = bg.copy()
        shift = rng.normal(0, 1.8, 2) if kind == "camera_shake" else np.zeros(2)
        for j, pr in enumerate(persons):
            arms = None
            if kind == "fight":
                if rng.random() > 0.3:
                    pr["v"] = _rv(rng, 2.0, 8.0)
                arms = rng.uniform(0, 2 * np.pi, 2)
            elif kind == "struggle":
                pr["v"] = np.array([np.sin(2 * np.pi * freq * i + j) * rng.uniform(3, 7),
                                    np.cos(2 * np.pi * freq * i + j) * rng.uniform(3, 7)])
                arms = rng.uniform(0, 2 * np.pi, 2)
            elif kind in ("calm_walk", "crowd", "run"):
                pr["v"] = pr["v"] + rng.normal(0, 0.08, 2)
            pr["p"] = pr["p"] + pr["v"]
            for d in (0, 1):  # bounce off walls
                if pr["p"][d] < 12 or pr["p"][d] > S - 12:
                    pr["v"][d] *= -1
                    pr["p"][d] = np.clip(pr["p"][d], 12, S - 12)
            _person(img, pr["p"][0], pr["p"][1], inten[j], arms)
        if kind == "camera_shake":
            M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
            img = cv2.warpAffine(img, M, (S, S), borderMode=cv2.BORDER_REFLECT)
        img = img * rng.uniform(0.97, 1.03) + rng.normal(0, 2.0, img.shape)
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    return np.stack(frames)


def _rv(rng, lo, hi):
    a = rng.uniform(0, 2 * np.pi)
    return rng.uniform(lo, hi) * np.array([np.cos(a), np.sin(a)])


def make_video_dataset(n_per_kind=70, seed=0):
    from .vision import extract_features
    rng = np.random.default_rng(seed)
    X, y = [], []
    for kind, cls in VIDEO_KINDS.items():
        reps = int(n_per_kind * (1.8 if cls else 0.7))
        for _ in range(reps):
            clip = gen_video_clip(kind, rng)
            if rng.random() < 0.5:  # augmentation: extra camera noise (std 0-8 grey levels)
                clip = np.clip(clip.astype(np.float32) + rng.normal(0, rng.uniform(0, 8), clip.shape), 0, 255).astype(np.uint8)
            X.append(extract_features(clip))
            y.append(cls)
    return np.array(X), np.array(y)


# ------------------------------------------------------------------ fusion
def make_fusion_dataset(n=12000, seed=0):
    """Simulates what the three modality scorers + context output in danger / safe situations.

    columns: m, a, v, m_av, a_av, v_av, ctx_risk, night
    """
    rng = np.random.default_rng(seed)
    night = (rng.random(n) < 0.4).astype(float)
    ctx = rng.beta(2, 4, n)                       # street risk: independent of the label ...
    y = (rng.random(n) < 0.15 + 0.3 * ctx + 0.1 * night).astype(int)  # ... but raises the prior
    avail = (rng.random((n, 3)) < np.array([0.85, 0.8, 0.5])).astype(float)
    # danger events are detected by each modality with probability d; false alarms happen w.p. fa
    det = np.array([0.65, 0.7, 0.65])
    fa = np.array([0.07, 0.06, 0.04])
    S = np.zeros((n, 3))
    for k in range(3):
        hit = np.where(y == 1, rng.random(n) < det[k], rng.random(n) < fa[k])
        S[:, k] = np.where(hit, rng.beta(6, 2, n), rng.beta(1.3, 7, n))
    S = S * avail
    X = np.column_stack([S, avail, ctx, night])
    return X, y
