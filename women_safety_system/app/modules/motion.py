"""Motion analysis: accelerometer + gyroscope -> fall / running / struggle detection."""
import joblib
import warnings
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .. import config
from . import synthetic

MODEL_PATH = config.MODEL_DIR / "motion_model.joblib"
CLASSES = synthetic.MOTION_CLASSES
# how dangerous is each class on its own (before fusion)
DANGER_WEIGHT = np.array([0.0, 0.0, 0.95, 1.0])  # running alone is not danger


def extract_features(w, fs=config.MOTION_FS):
    """w: (n, 6) -> 1-D feature vector."""
    w = np.asarray(w, dtype=float)
    n = len(w)
    acc, gyro = w[:, :3], w[:, 3:]
    am = np.linalg.norm(acc, axis=1)
    gm = np.linalg.norm(gyro, axis=1)
    dyn = am - am.mean()
    jerk = np.abs(np.diff(am)) * fs
    spec = np.abs(np.fft.rfft(dyn * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, 1 / fs)
    tot = spec.sum() + 1e-9
    dom = freqs[1 + spec[1:].argmax()]
    low = spec[(freqs >= 0.5) & (freqs < 3)].sum() / tot
    mid = spec[(freqs >= 3) & (freqs < 8)].sum() / tot
    high = spec[freqs >= 8].sum() / tot
    zc = (np.diff(np.sign(dyn)) != 0).mean()
    ff = (am < 3.0).mean()
    ff_impact = 0.0
    for i in np.where(am < 4.0)[0]:
        if am[i + 1:i + 16].size and am[i + 1:i + 16].max() > 20:
            ff_impact = 1.0
            break
    post_still = am[int(0.7 * n):].std()
    return np.array([
        am.mean(), am.std(), am.max(), am.min(), jerk.mean(), jerk.max(),
        gm.mean(), gm.std(), gm.max(), dom, low, mid, high, zc,
        ff, ff_impact, post_still, np.abs(dyn).mean(),
    ])


def resample_window(samples, duration_s, fs=config.MOTION_FS, n=config.MOTION_WINDOW):
    """Browser sensor events come at irregular rates; resample the last n/fs seconds."""
    s = np.asarray(samples, dtype=float)
    if s.ndim != 2 or s.shape[1] != 6 or len(s) < 10:
        raise ValueError("samples must be an (m>=10, 6) array: ax,ay,az,gx,gy,gz")
    duration_s = max(float(duration_s), 0.5)
    t_src = np.linspace(0, duration_s, len(s))
    t_end = duration_s
    t_start = max(0.0, t_end - n / fs)
    t_dst = np.linspace(t_start, t_end, n)
    return np.column_stack([np.interp(t_dst, t_src, s[:, c]) for c in range(6)])


def _safe_load(train_fn):
    """Load the saved model; if it was saved by a different scikit-learn version, retrain automatically."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return joblib.load(MODEL_PATH)
    except Exception:
        train_fn()
        return joblib.load(MODEL_PATH)


class MotionAnalyzer:
    def __init__(self):
        self.model = None
        self.load()

    def load(self):
        if MODEL_PATH.exists():
            self.model = _safe_load(train)

    def analyze(self, window):
        """window: (100, 6) at 50 Hz -> dict"""
        p = self.model.predict_proba(extract_features(window)[None])[0]
        probs = {CLASSES[int(c)]: float(pr) for c, pr in zip(self.model.classes_, p)}
        score = float(np.clip(sum(probs[CLASSES[i]] * DANGER_WEIGHT[i] for i in range(4)), 0, 1))
        label = max(probs, key=probs.get)
        return {"score": score, "label": label, "probs": probs}


def train(n_per_kind=250, seed=0):
    X, y = synthetic.make_motion_dataset(n_per_kind, seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    clf = RandomForestClassifier(n_estimators=250, random_state=seed, n_jobs=-1)
    clf.fit(Xtr, ytr)
    acc = float(clf.score(Xte, yte))
    joblib.dump(clf, MODEL_PATH)
    return {"accuracy": acc, "report": classification_report(yte, clf.predict(Xte), target_names=CLASSES, output_dict=True)}


def train_from_arrays(X, y):
    """Plug in features from a real dataset (e.g. SisFall) - y uses the CLASSES indices."""
    clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(X, y)
    joblib.dump(clf, MODEL_PATH)
