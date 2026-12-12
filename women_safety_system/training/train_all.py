"""Train every model on the built-in synthetic generators and write models/metrics.json
Usage:  python -m training.train_all"""
import json

from app import config
from app.modules import audio, motion, risk, route, vision


def main():
    metrics = {}
    print("[1/5] motion  (RandomForest)");  metrics["motion"] = motion.train()["accuracy"]
    print("[2/5] audio   (RandomForest)");  metrics["audio"] = audio.train()["accuracy"]
    print("[3/5] vision  (GradientBoosting on optical-flow stats)"); metrics["vision"] = vision.train()["accuracy"]
    print("[4/5] fusion  (monotonic HistGradientBoosting)");  metrics["fusion"] = risk.train()
    print("[5/5] street-risk regressor");  route.train_risk_model(); metrics["route_model"] = "trained"
    (config.MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
