"""Risk-assessment engine: ML sensor fusion + temporal false-alarm suppression."""
from collections import deque

import joblib
import warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .. import config
from . import synthetic

MODEL_PATH = config.MODEL_DIR / "risk_model.joblib"
MODULES = ["motion", "audio", "vision"]


def level_of(p):
    if p >= config.CRITICAL_THRESHOLD:
        return "CRITICAL"
    if p >= config.RISK_THRESHOLD:
        return "HIGH"
    if p >= 0.35:
        return "ELEVATED"
    return "SAFE"


def _safe_load(train_fn):
    """Load the saved model; if it was saved by a different scikit-learn version, retrain automatically."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return joblib.load(MODEL_PATH)
    except Exception:
        train_fn()
        return joblib.load(MODEL_PATH)


class RiskEngine:
    """Combines module scores (None = sensor unavailable) with context into one threat score."""

    def __init__(self):
        self.model = None
        self.load()

    def load(self):
        if not MODEL_PATH.exists():
            train()
        self.model = _safe_load(train)

    def fuse(self, scores, context_risk=0.3, night=0.0):
        s = [scores.get(m) for m in MODULES]
        avail = [0.0 if v is None else 1.0 for v in s]
        x = np.array([[*(0.0 if v is None else v for v in s), *avail, context_risk, night]])
        p = float(self.model.predict_proba(x)[0][1])
        active = {m: v for m, v in zip(MODULES, s) if v is not None}
        top = max(active, key=active.get) if active else None
        return {"probability": p, "level": level_of(p), "n_modalities": int(sum(avail)),
                "dominant_module": top, "context_risk": context_risk}


class TemporalSmoother:
    """Suppresses one-off spikes: EMA + 'k of last 3 windows' persistence rule.

    trigger = (EMA >= threshold AND >=2 of last 3 samples >= 0.85*threshold)  OR  sample >= critical
    Samples are taken at most once per `min_gap` seconds so bursts of requests don't count as persistence.
    """

    def __init__(self, threshold=None, critical=None, alpha=0.55, min_gap=1.0):
        self.th = threshold or config.RISK_THRESHOLD
        self.crit = critical or config.CRITICAL_THRESHOLD
        self.alpha, self.min_gap = alpha, min_gap
        self.hist, self.ema, self.last_t = deque(maxlen=6), 0.0, None

    def update(self, p, now):
        if self.last_t is None or now - self.last_t >= self.min_gap:
            self.hist.append(p)
            self.ema = self.alpha * p + (1 - self.alpha) * self.ema
            self.last_t = now
        else:  # same time-slot: keep the most pessimistic reading
            self.hist[-1] = max(self.hist[-1], p)
            self.ema = max(self.ema, self.alpha * p + (1 - self.alpha) * self.ema)
        last3 = list(self.hist)[-3:]
        persist = sum(x >= 0.85 * self.th for x in last3) >= 2
        trigger = (self.ema >= self.th and persist) or p >= self.crit
        reason = "critical single-window score" if p >= self.crit else ("sustained high risk" if trigger else None)
        return {"smoothed": float(self.ema), "raw": float(p), "trigger": bool(trigger), "reason": reason}

    def reset(self):
        self.hist.clear()
        self.ema, self.last_t = 0.0, None


def train(seed=0):
    X, y = synthetic.make_fusion_dataset(seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    # monotonic: higher module scores / street risk / night can never lower the threat probability
    clf = HistGradientBoostingClassifier(max_iter=150, max_depth=3, learning_rate=0.1,
                                         monotonic_cst=[1, 1, 1, 0, 0, 0, 1, 1], random_state=seed).fit(Xtr, ytr)
    joblib.dump(clf, MODEL_PATH)
    pf = clf.predict_proba(Xte)[:, 1]
    # compare with naive "any sensor above 0.5" rule -> false-alarm reduction
    naive = (Xte[:, :3].max(1) >= 0.5)
    fused = pf >= config.RISK_THRESHOLD
    neg = yte == 0
    return {"auc": float(roc_auc_score(yte, pf)),
            "fused_false_alarm_rate": float(fused[neg].mean()), "naive_false_alarm_rate": float(naive[neg].mean()),
            "fused_recall": float(fused[~neg].mean()), "naive_recall": float(naive[~neg].mean())}
