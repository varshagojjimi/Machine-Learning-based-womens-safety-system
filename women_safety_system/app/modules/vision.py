"""Computer-vision analysis: violence / aggressive-behaviour detection from camera frames.

Pipeline: grayscale 96x96 frames -> dense Farneback optical flow over a 16-frame window ->
motion-statistics (magnitude, erraticness, direction dispersion, local-vs-global motion,
number of motion blobs ...) -> gradient-boosting classifier.  Using motion statistics instead of
a heavy 3-D CNN keeps the module real-time on a laptop/phone-class server; swap
`extract_features` + the classifier for an I3D/SlowFast model if GPU is available.
"""
import cv2
import joblib
import warnings
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .. import config
from . import synthetic

MODEL_PATH = config.MODEL_DIR / "vision_model.joblib"
S = config.VIDEO_SIZE
_hog = None


def preprocess(frame_bgr_or_gray):
    f = frame_bgr_or_gray
    if f.ndim == 3:
        f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    return cv2.resize(f, (S, S), interpolation=cv2.INTER_AREA)


def extract_features(frames):
    """frames: (T, S, S) uint8 -> feature vector (17,)"""
    T = len(frames)
    # camera noise creates fake motion in optical flow -> denoise first (robustness to real cameras)
    frames = np.stack([cv2.GaussianBlur(f, (5, 5), 1.2) for f in frames])
    flows = [cv2.calcOpticalFlowFarneback(frames[i], frames[i + 1], None, 0.5, 2, 9, 2, 5, 1.1, 0) for i in range(T - 1)]
    F = np.stack(flows)                                   # (T-1, S, S, 2)
    mag = np.linalg.norm(F, axis=3)
    gvec = F.mean(axis=(1, 2))                            # global (camera) motion per step
    resid = np.linalg.norm(F - gvec[:, None, None, :], axis=3)
    per_t = mag.mean(axis=(1, 2))
    mask = mag > 1.0
    ang = np.arctan2(F[..., 1], F[..., 0])
    disp, dom_ang, blobs = [], [], []
    for i in range(T - 1):
        w = mag[i][mask[i]]
        if w.size > 20:
            a = ang[i][mask[i]]
            vec = (w * np.exp(1j * a)).sum()
            disp.append(1 - abs(vec) / w.sum())
            dom_ang.append(np.angle(vec))
        n_lab, _ = cv2.connectedComponents(cv2.morphologyEx(mask[i].astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        blobs.append(n_lab - 1)
    d_ang = np.abs(np.angle(np.exp(1j * np.diff(dom_ang)))) if len(dom_ang) > 1 else np.zeros(1)
    return np.array([
        mag.mean(), mag.std(), np.percentile(mag, 95), mag.max(),
        (mag > 2).mean(), (mag > 4).mean(),
        per_t.std(), np.abs(np.diff(per_t)).mean(),
        resid.mean(), np.percentile(resid, 95), np.linalg.norm(gvec, axis=1).mean(),
        np.mean(disp) if disp else 0.0, d_ang.mean(), mask.mean(), np.mean(blobs),
        np.abs(np.diff(gvec, axis=0)).mean(), (resid > 3).mean(),
    ])


def count_people(frame_bgr):
    """Optional (ENABLE_PERSON_DETECTION=1): HOG+SVM pedestrian count for situational awareness."""
    global _hog
    if _hog is None:
        _hog = cv2.HOGDescriptor()
        _hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    small = cv2.resize(frame_bgr, (320, 240))
    rects, _ = _hog.detectMultiScale(small, winStride=(8, 8))
    return int(len(rects))


def _safe_load(train_fn):
    """Load the saved model; if it was saved by a different scikit-learn version, retrain automatically."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return joblib.load(MODEL_PATH)
    except Exception:
        train_fn()
        return joblib.load(MODEL_PATH)


class VisionAnalyzer:
    def __init__(self):
        self.model = None
        self.load()

    def load(self):
        if not MODEL_PATH.exists():
            train()
        self.model = _safe_load(train)

    def analyze(self, frames):
        frames = np.asarray(frames, dtype=np.uint8)
        feats = extract_features(frames)
        p = float(self.model.predict_proba(feats[None])[0][list(self.model.classes_).index(1)])
        return {"score": p, "label": "violent_activity" if p >= 0.5 else "normal_activity",
                "motion_energy": float(feats[0])}


def train(n_per_kind=70, seed=0):
    X, y = synthetic.make_video_dataset(n_per_kind, seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=seed).fit(Xtr, ytr)
    joblib.dump(clf, MODEL_PATH)
    return {"accuracy": float(clf.score(Xte, yte)),
            "report": classification_report(yte, clf.predict(Xte), target_names=["normal", "violent"], output_dict=True)}


def video_file_to_windows(path, target_fps=4.0, stride=8):
    """Slides a 16-frame window over a video file (used by training on real data & /api/analyze/video)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / target_fps)))
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(preprocess(f))
        i += 1
    cap.release()
    T = config.VIDEO_FRAMES
    return [np.stack(frames[k:k + T]) for k in range(0, max(0, len(frames) - T + 1), stride)]


def train_from_arrays(X, y):
    clf = GradientBoostingClassifier(n_estimators=250, max_depth=3, random_state=0).fit(X, y)
    joblib.dump(clf, MODEL_PATH)
