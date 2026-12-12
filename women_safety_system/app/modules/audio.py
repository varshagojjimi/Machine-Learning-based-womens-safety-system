"""Audio analysis: scream / cry-for-help detection from microphone audio."""
import io
import wave

import joblib
import warnings
import numpy as np
from scipy.fft import dct
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .. import config
from . import synthetic

SR = config.AUDIO_SR
FRAME, HOP = 512, 256
MODEL_PATH = config.MODEL_DIR / "audio_model.joblib"


def _mel_fb(n_mels=26, n_fft=FRAME, sr=SR, fmin=50.0):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    hz = mel2hz(np.linspace(hz2mel(fmin), hz2mel(sr / 2), n_mels + 2))
    b = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        l, c, r = b[i - 1], b[i], b[i + 1]
        for k in range(l, c):
            fb[i - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[i - 1, k] = (r - k) / max(r - c, 1)
    return fb


_FB = _mel_fb()
_FREQS = np.fft.rfftfreq(FRAME, 1 / SR)
_BANDS = [(0, 300), (300, 800), (800, 2000), (2000, 4000), (4000, 8001)]


def extract_features(x):
    x = np.asarray(x, dtype=np.float32)
    need = int(SR * config.AUDIO_WINDOW_SEC)
    x = np.pad(x, (0, max(0, need - len(x))))[:need]
    nf = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None] + HOP * np.arange(nf)[:, None]
    raw = x[idx]
    frames = raw * np.hanning(FRAME)
    spec = np.abs(np.fft.rfft(frames, axis=1))
    pw = spec ** 2 + 1e-10
    rms = np.sqrt((frames ** 2).mean(1) + 1e-12)
    active = rms > max(0.05 * rms.max(), 1e-3)
    if not active.any():
        active[:] = True
    zcr = (np.diff(np.sign(raw), axis=1) != 0).mean(1)
    centroid = (pw * _FREQS).sum(1) / pw.sum(1)
    bw = np.sqrt((((_FREQS - centroid[:, None]) ** 2) * pw).sum(1) / pw.sum(1))
    cum = np.cumsum(pw, 1) / pw.sum(1, keepdims=True)
    rolloff = _FREQS[np.minimum((cum < 0.85).sum(1), len(_FREQS) - 1)]
    flat = np.exp(np.log(pw).mean(1)) / pw.mean(1)
    bands = [pw[:, (_FREQS >= lo) & (_FREQS < hi)].sum(1) / pw.sum(1) for lo, hi in _BANDS]
    # pitch by auto-correlation
    ac = np.fft.irfft(pw, axis=1)
    ac = ac / (ac[:, :1] + 1e-12)
    lo, hi = SR // 2000, SR // 150
    seg = ac[:, lo:hi]
    peak, lag = seg.max(1), seg.argmax(1) + lo
    f0 = SR / lag
    voiced = (peak > 0.3) & active
    vfrac = voiced.sum() / active.sum()
    f0v = f0[voiced]
    mel = np.log(spec ** 2 @ _FB.T + 1e-8)
    mf = dct(mel, norm="ortho", axis=1)[:, :13]
    a = active
    feats = [rms[a].mean(), rms.max(), rms[a].std(), np.log((rms.max() + 1e-6) / (np.median(rms) + 1e-6)),
             zcr[a].mean(), centroid[a].mean(), centroid[a].std(), bw[a].mean(), rolloff[a].mean(), flat[a].mean(),
             *[b[a].mean() for b in bands],
             vfrac, np.median(f0v) if len(f0v) else 0.0, f0v.std() if len(f0v) > 1 else 0.0, peak[a].mean(),
             *mf[a].mean(0), *mf[a].std(0)]
    return np.array(feats, dtype=float)


def pcm16_to_float(raw_bytes, sample_rate=SR):
    x = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
    if sample_rate != SR and len(x):
        n_new = int(len(x) * SR / sample_rate)
        x = np.interp(np.linspace(0, len(x) - 1, n_new), np.arange(len(x)), x).astype(np.float32)
    return x


def to_wav_bytes(x_float, sr=SR):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x_float, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _safe_load(train_fn):
    """Load the saved model; if it was saved by a different scikit-learn version, retrain automatically."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return joblib.load(MODEL_PATH)
    except Exception:
        train_fn()
        return joblib.load(MODEL_PATH)


class AudioAnalyzer:
    def __init__(self):
        self.model = None
        self.load()

    def load(self):
        if not MODEL_PATH.exists():
            train()
        self.model = _safe_load(train)

    def analyze(self, x):
        x = np.asarray(x, dtype=np.float32)
        level = float(np.sqrt((x ** 2).mean() + 1e-12)) if len(x) else 0.0
        if level < 0.004:  # near silence: skip the model entirely
            return {"score": 0.0, "label": "silence", "level": level}
        p = float(self.model.predict_proba(extract_features(x)[None])[0][list(self.model.classes_).index(1)])
        return {"score": p, "label": "distress_sound" if p >= 0.5 else "normal_sound", "level": level}


def train(n_per_kind=140, seed=0):
    X, y = synthetic.make_audio_dataset(n_per_kind, seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    clf.fit(Xtr, ytr)
    joblib.dump(clf, MODEL_PATH)
    return {"accuracy": float(clf.score(Xte, yte)),
            "report": classification_report(yte, clf.predict(Xte), target_names=["normal", "distress"], output_dict=True)}


def train_from_arrays(X, y):
    clf = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0, n_jobs=-1).fit(X, y)
    joblib.dump(clf, MODEL_PATH)
