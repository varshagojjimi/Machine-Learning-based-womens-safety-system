"""Evaluate every model and the full pipeline.

Usage:   python -m training.evaluate            (about 2-3 minutes)
         python -m training.evaluate --quick    (smaller test sets, about 1 minute)

Writes  reports/evaluation_report.json, reports/evaluation_report.md  and  reports/*.png
All test data is freshly generated with seeds that differ from the training seeds, so the
models never saw these samples.  A second "stress" test adds extra sensor / background noise
to show how the numbers drop when conditions get harder.
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support, r2_score,
                             roc_auc_score, roc_curve)

from app import config
from app.modules import audio, motion, risk, route, synthetic, vision

REPORT_DIR = config.BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)
TEST_SEED = 20261211
rows_md = []


def binary_metrics(y, pred, score=None):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"accuracy": accuracy_score(y, pred), "precision": p, "recall": r, "f1": f,
           "specificity": tn / max(tn + fp, 1), "false_alarm_rate": fp / max(tn + fp, 1),
           "miss_rate": fn / max(tp + fn, 1), "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
           "n_samples": int(len(y))}
    if score is not None and len(set(y)) > 1:
        out["roc_auc"] = roc_auc_score(y, score)
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def build(kinds, gen, feat, n, seed, mutate=None):
    rng = np.random.default_rng(seed)
    X, y, k = [], [], []
    for kind, cls in kinds.items():
        for _ in range(n):
            s = gen(kind, rng)
            if mutate:
                s = mutate(s, rng)
            X.append(feat(s)); y.append(cls); k.append(kind)
    return np.array(X), np.array(y), np.array(k)


# ----------------------------------------------------------------- noise for the stress tests
def noisy_motion(w, rng):
    w = w.copy(); w[:, :3] += rng.normal(0, 0.8, w[:, :3].shape); w[:, 3:] += rng.normal(0, 0.3, w[:, 3:].shape); return w


def noisy_audio(x, rng, snr_db=5):
    sig = np.sqrt((x ** 2).mean() + 1e-12)
    return np.clip(x + rng.normal(0, sig / (10 ** (snr_db / 20)), x.shape), -1, 1).astype(np.float32)


def noisy_video(f, rng):
    return np.clip(f.astype(np.float32) + rng.normal(0, 10, f.shape), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- per-model evaluation
def eval_motion(n):
    m = motion.MotionAnalyzer().model
    res = {}
    for name, mut in (("clean", None), ("stress_noise", noisy_motion)):
        X, y, kinds = build(synthetic.MOTION_KINDS, synthetic.gen_motion_window, motion.extract_features, n, TEST_SEED, mut)
        pred = m.predict(X)
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3], zero_division=0)
        danger_true, danger_pred = np.isin(y, [2, 3]).astype(int), np.isin(pred, [2, 3]).astype(int)
        res[name] = {"accuracy": round(accuracy_score(y, pred), 4), "macro_f1": round(f1_score(y, pred, average="macro"), 4),
                     "per_class": {motion.CLASSES[i]: {"precision": round(p[i], 4), "recall": round(r[i], 4), "f1": round(f[i], 4), "support": int(s[i])} for i in range(4)},
                     "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
                     "danger_detection(fall+struggle)": binary_metrics(danger_true, danger_pred)}
    return res


def eval_binary_module(name, analyzer_model, kinds, gen, feat, n, stress):
    res = {}
    for tag, mut in (("clean", None), ("stress_noise", stress)):
        X, y, k = build(kinds, gen, feat, n, TEST_SEED, mut)
        classes = list(analyzer_model.classes_)
        score = analyzer_model.predict_proba(X)[:, classes.index(1)]
        res[tag] = binary_metrics(y, (score >= 0.5).astype(int), score)
        res[tag]["per_kind_positive_rate"] = {kind: round(float((score[k == kind] >= 0.5).mean()), 3) for kind in kinds}
        res[tag]["_curve"] = (y, score)
    return res


def eval_fusion():
    m = risk.RiskEngine().model
    X, y = synthetic.make_fusion_dataset(n=20000, seed=TEST_SEED)
    p = m.predict_proba(X)[:, 1]
    out = {"roc_auc": round(float(roc_auc_score(y, p)), 4), "at_threshold": {}}
    for th in (0.3, 0.5, config.RISK_THRESHOLD, 0.8):
        out["at_threshold"][str(th)] = binary_metrics(y, (p >= th).astype(int))
    naive = (X[:, :3].max(1) >= 0.5).astype(int)
    out["naive_any_sensor_rule"] = binary_metrics(y, naive)
    out["_curve"] = (y, p)
    return out


def eval_route_model(engine):
    rng = np.random.default_rng(TEST_SEED)
    n = 5000
    crime, light, traf, foot = (rng.random(n) for _ in range(4))
    inc = rng.poisson(1 + 9 * crime)
    hour = rng.uniform(0, 24, n)
    tf = np.array([route._time_feats(h) for h in hour])
    y = route._true_risk(crime, light, traf, foot, inc, tf[:, 2], rng)
    pred = engine.model.predict(np.column_stack([crime, light, traf, foot, inc, tf]))
    mse = mean_squared_error(y, pred)
    out = {"model": {"MAE": round(float(mean_absolute_error(y, pred)), 4), "RMSE": round(float(np.sqrt(mse)), 4), "R2": round(float(r2_score(y, pred)), 4)}}
    rng = np.random.default_rng(1)
    b = engine.bounds()
    red, extra, ok = [], [], 0
    N = 60
    for _ in range(N):
        a = (rng.uniform(b["min"][0], b["max"][0]), rng.uniform(b["min"][1], b["max"][1]))
        c = (rng.uniform(b["min"][0], b["max"][0]), rng.uniform(b["min"][1], b["max"][1]))
        h = float(rng.choice([10, 14, 19, 22, 2]))
        if engine.nearest_node(*a)[0] == engine.nearest_node(*c)[0]:
            continue
        r = engine.plan(a, c, h)
        ok += r["safest"]["avg_risk"] <= r["fastest"]["avg_risk"] + 1e-9
        red.append(r["risk_reduction_pct"]); extra.append(r["extra_time_min"])
    out["planner"] = {"routes_tested": len(red), "safest_not_riskier_than_fastest_pct": round(100 * ok / len(red), 1),
                      "mean_risk_reduction_pct": round(float(np.mean(red)), 1), "median_risk_reduction_pct": round(float(np.median(red)), 1),
                      "mean_extra_walking_min": round(float(np.mean(extra)), 1)}
    return out


def eval_end_to_end(seeds):
    os.environ["DB_PATH"] = tempfile.mktemp(suffix=".db")
    from app.pipeline import SafetyService
    svc = SafetyService(os.environ["DB_PATH"])
    out = {}
    for sc in svc.SCENARIOS:
        hit = 0
        for sd in range(seeds):
            s = svc.create_session("eval")
            svc.update_location(s, 13.62, 79.41)
            svc.simulate(s, sc, seed=1000 + sd)
            inc = svc.status(s)["incident"]
            hit += bool(inc)
        out[sc] = {"alert_raised": hit, "runs": seeds, "rate": round(hit / seeds, 3)}
    pos = [k for k in ("fall", "scream", "violence")]
    neg = [k for k in ("normal", "false_alarm")]
    tp = sum(out[k]["alert_raised"] for k in pos); fn = seeds * len(pos) - tp
    fp = sum(out[k]["alert_raised"] for k in neg); tn = seeds * len(neg) - fp
    out["summary"] = {"event_recall": round(tp / (tp + fn), 3), "event_precision": round(tp / max(tp + fp, 1), 3),
                      "false_alarm_rate": round(fp / (fp + tn), 3), "accuracy": round((tp + tn) / (tp + tn + fp + fn), 3)}
    return out


# ----------------------------------------------------------------- output helpers
def table(title, header, rows):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda r: "  ".join(str(x).ljust(w[i]) for i, x in enumerate(r))
    s = f"\n{title}\n" + line(header) + "\n" + "-" * (sum(w) + 2 * len(w)) + "\n" + "\n".join(line(r) for r in rows)
    print(s); rows_md.append((title, header, rows))


def save_plots(R):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("(matplotlib not installed - skipping PNG plots)"); return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    cms = [("Motion (4 classes)", np.array(R["motion"]["clean"]["confusion_matrix"]), motion.CLASSES),
           ("Audio (distress)", np.array(R["audio"]["clean"]["confusion_matrix"]), ["normal", "distress"]),
           ("Vision (violence)", np.array(R["vision"]["clean"]["confusion_matrix"]), ["normal", "violent"])]
    for a, (t, cm, lab) in zip(ax, cms):
        a.imshow(cm, cmap="Purples")
        a.set_xticks(range(len(lab))); a.set_yticks(range(len(lab))); a.set_xticklabels(lab, rotation=30); a.set_yticklabels(lab)
        a.set_xlabel("Predicted"); a.set_ylabel("Actual"); a.set_title(t)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout(); plt.savefig(REPORT_DIR / "confusion_matrices.png", dpi=130); plt.close()
    plt.figure(figsize=(5.5, 5))
    for name, (y, s) in (("Audio", R["_curves"]["audio"]), ("Vision", R["_curves"]["vision"]), ("Fusion", R["_curves"]["fusion"])):
        fpr, tpr, _ = roc_curve(y, s); plt.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curves (held-out data)")
    plt.legend(); plt.tight_layout(); plt.savefig(REPORT_DIR / "roc_curves.png", dpi=130); plt.close()


def write_markdown(R):
    md = ["# Evaluation report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Test data is freshly generated (seed {TEST_SEED}), never used for training.",
          "Synthetic data: results show the pipeline works, not real-world accuracy.", ""]
    for title, header, rows in rows_md:
        md += [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        md += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]
    md += ["![confusion matrices](confusion_matrices.png)", "", "![ROC curves](roc_curves.png)"]
    (REPORT_DIR / "evaluation_report.md").write_text("\n".join(md))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    nm, na, nv, ne = (60, 25, 25, 8) if a.quick else (150, 60, 45, 20)
    t0 = time.time(); R = {}
    print("Evaluating motion ..."); R["motion"] = eval_motion(nm)
    print("Evaluating audio ...");  R["audio"] = eval_binary_module("audio", audio.AudioAnalyzer().model, synthetic.AUDIO_KINDS, synthetic.gen_audio_clip, audio.extract_features, na, noisy_audio)
    print("Evaluating vision ..."); R["vision"] = eval_binary_module("vision", vision.VisionAnalyzer().model, synthetic.VIDEO_KINDS, synthetic.gen_video_clip, vision.extract_features, nv, noisy_video)
    print("Evaluating fusion ...");  R["fusion"] = eval_fusion()
    print("Evaluating route model + planner ..."); R["route"] = eval_route_model(route.RouteEngine())
    print("Running end-to-end scenarios ..."); R["end_to_end"] = eval_end_to_end(ne)

    R["_curves"] = {"audio": R["audio"]["clean"].pop("_curve"), "vision": R["vision"]["clean"].pop("_curve"), "fusion": R["fusion"].pop("_curve")}
    R["audio"]["stress_noise"].pop("_curve"); R["vision"]["stress_noise"].pop("_curve")

    # ---- console + markdown tables
    mc = R["motion"]["clean"]
    table("MOTION (accelerometer + gyroscope) - clean test set", ["class", "precision", "recall", "f1", "support"],
          [[k, v["precision"], v["recall"], v["f1"], v["support"]] for k, v in mc["per_class"].items()] + [["ACCURACY", "", "", mc["accuracy"], ""], ["macro F1", "", "", mc["macro_f1"], ""]])
    cm = mc["confusion_matrix"]
    table("Motion confusion matrix (rows = actual, cols = predicted)", [""] + motion.CLASSES, [[motion.CLASSES[i]] + cm[i] for i in range(4)])
    summ = []
    for mod in ("audio", "vision"):
        for tag in ("clean", "stress_noise"):
            d = R[mod][tag]
            summ.append([mod, tag, d["accuracy"], d["precision"], d["recall"], d["f1"], d.get("roc_auc", ""), d["false_alarm_rate"], d["n_samples"]])
    d = R["motion"]["clean"]["danger_detection(fall+struggle)"]
    summ.insert(0, ["motion (danger)", "clean", d["accuracy"], d["precision"], d["recall"], d["f1"], "", d["false_alarm_rate"], d["n_samples"]])
    d = R["motion"]["stress_noise"]["danger_detection(fall+struggle)"]
    summ.insert(1, ["motion (danger)", "stress_noise", d["accuracy"], d["precision"], d["recall"], d["f1"], "", d["false_alarm_rate"], d["n_samples"]])
    table("BINARY DETECTORS (positive = danger)", ["module", "test set", "accuracy", "precision", "recall", "f1", "ROC-AUC", "false-alarm", "n"], summ)
    for mod in ("audio", "vision"):
        table(f"{mod.upper()}: share of clips predicted as danger, by sound/scene type (clean | stress)",
              ["type", "clean", "stress_noise"], [[k, v, R[mod]["stress_noise"]["per_kind_positive_rate"][k]] for k, v in R[mod]["clean"]["per_kind_positive_rate"].items()])
    f = R["fusion"]
    fr = [[th, v["accuracy"], v["precision"], v["recall"], v["f1"], v["false_alarm_rate"]] for th, v in f["at_threshold"].items()]
    n = f["naive_any_sensor_rule"]; fr.append(["naive 'any sensor>=0.5'", n["accuracy"], n["precision"], n["recall"], n["f1"], n["false_alarm_rate"]])
    table(f"RISK FUSION ENGINE (ROC-AUC {f['roc_auc']}) at different alert thresholds (system default = {config.RISK_THRESHOLD})",
          ["threshold", "accuracy", "precision", "recall", "f1", "false-alarm"], fr)
    r = R["route"]
    table("STREET-RISK REGRESSOR", ["MAE", "RMSE", "R2"], [[r["model"]["MAE"], r["model"]["RMSE"], r["model"]["R2"]]])
    table("SAFE-ROUTE PLANNER", list(r["planner"].keys()), [list(r["planner"].values())])
    e = R["end_to_end"]
    table(f"END-TO-END (whole pipeline, {ne} random runs per scenario)", ["scenario", "alerts raised", "runs", "rate"],
          [[k, v["alert_raised"], v["runs"], v["rate"]] for k, v in e.items() if k != "summary"])
    table("END-TO-END SUMMARY (fall/scream/violence = should alert; normal/false_alarm = should not)", list(e["summary"].keys()), [list(e["summary"].values())])

    save_plots(R)
    R.pop("_curves")
    (REPORT_DIR / "evaluation_report.json").write_text(json.dumps(R, indent=2, default=float))
    write_markdown(R)
    print(f"\nSaved reports/evaluation_report.json, evaluation_report.md and PNG plots  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
