# Machine Learning-Based Integrated Women Safety System
**Smart Surveillance · Violence Detection · Emergency Response · Safe Route Recommendation**

B.Tech CSE (AI & ML) · Mohan Babu University · Project abstract 2026-27 (AIML-B5, Batch 8)
Team: G. Varsha, G. Chandana, P. Sreenivasulu, P. Kishore · Supervisor: Mr. Ranjeet Kumar

A working implementation of every component in the abstract: multi-sensor ML threat detection → ML risk-fusion
engine → user confirmation → automatic emergency alert with live location, images and audio → continuous tracking
until the user is confirmed safe, plus a learned safe-route planner.

## Architecture

```
 Phone / camera / mic / GPS (browser dashboard or any client calling the REST API)
        | accelerometer+gyro | audio (2 s) | camera frames (4 fps) | GPS
        v                    v             v                       v
  Motion HAR           Scream/distress   Violence detection    Location intelligence
  RandomForest         RandomForest      optical flow +        street-risk regressor
  fall/run/struggle    (MFCC, pitch)     GradientBoosting      + Dijkstra safe routing
        \                  |                  /                      |
         +-----------------+-----------------+---- context risk -----+
                           v
        Risk-assessment engine (app/modules/risk.py)
        monotonic HistGradientBoosting threat score + EMA / k-of-n persistence rule
                           | score >= threshold
                           v
        Emergency manager (app/emergency.py)
        PENDING_CONFIRMATION (countdown) --"I'm safe"--> CANCELLED (false alarm, cooldown)
              | no response / SOS button
              v
        ALERT_SENT: SMS / e-mail / webhook with live location, photos, audio,
        nearest police + hospital; live tracking page --PIN "I'm safe"--> RESOLVED
```

| Abstract requirement | Where it lives |
|---|---|
| Computer-vision violence / suspicious behaviour detection | `app/modules/vision.py` (Farneback optical flow -> 17 motion statistics -> GradientBoosting) |
| Audio classification of screams / cries for help | `app/modules/audio.py` (spectral, pitch, 13-MFCC features -> RandomForest) |
| Accelerometer + gyroscope falls, running, struggle | `app/modules/motion.py` (18 time/frequency features -> RandomForest) |
| Safest route using crime, traffic, lighting, history | `app/modules/route.py` (GBR edge-risk model + Dijkstra, time-of-day aware) |
| ML risk-assessment engine, fewer false alarms | `app/modules/risk.py` (monotonic fusion model + temporal smoother) |
| User confirmation -> timeout -> auto alert | `app/emergency.py` |
| Alert with live location, images, audio, details to trusted contacts and authorities | `Dispatcher` (Twilio SMS, SMTP e-mail, webhook, outbox file) + `/evidence/<incident>/...` |
| Continuous tracking until confirmed safe | `/track/<incident-id>` page + location trail in SQLite |

Extras: manual SOS (hold 2 s), safe-PIN to stand down, **duress PIN** (looks safe on screen, keeps alerting),
false-alarm feedback table for re-training, scenario simulator, HTTPS mode for phone sensors.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                                          # http://localhost:8000
```
Pre-trained models are already in `models/`; if you delete them they retrain automatically (about 1 min).
Re-train any time: `python -m training.train_all`.

1. Open http://localhost:8000, **Create profile**, add a trusted contact.
2. Use the **Scenario simulator** (normal / false alarm / fall / scream / violence). Watch the threat score,
   the confirmation popup with countdown, and the alert after the timeout. Alerts are written to
   `data/outbox.jsonl` (simulated delivery) unless Twilio/SMTP/webhook are configured in `.env`.
3. Click the map twice for start and destination, then **Plan route** (green = safest, blue = fastest);
   *Toggle risk map* shows the learned street risk for the chosen hour.
4. Real phone: `python run.py --https`, open `https://<laptop-ip>:8000` on the phone, accept the self-signed
   certificate, tick GPS/Motion/Mic/Camera and start monitoring (browsers only allow these sensors on HTTPS/localhost).

Evaluation: `python -m training.evaluate`.  Tests: `python -m pytest -q` (17 tests: modules, fusion, state machine, API, PIN/duress, routing).
Docker: `docker build -t women-safety . && docker run -p 8000:8000 women-safety`.

## REST API (interactive docs at `/docs`)

| Method & path | Purpose |
|---|---|
| `POST /api/session`, `POST/GET/DELETE /api/contacts` | profile, PINs, trusted contacts |
| `POST /api/sensors/motion` | motion window `{samples:[[ax,ay,az,gx,gy,gz]...], duration_s}` |
| `POST /api/sensors/audio` | `{sample_rate, pcm16_b64}`, at least 0.25 s of mono PCM16 |
| `POST /api/sensors/frame` | one camera frame `{jpeg_b64}` (analysis every 4 frames once 16 are buffered) |
| `POST /api/location` | GPS fix (also feeds the live tracking trail during an alert) |
| `GET /api/status/{session}` | threat score, per-module scores, incident, confirmation countdown |
| `POST /api/sos`, `POST /api/confirm-safe` | manual SOS / "I'm safe" (+PIN) |
| `POST /api/route`, `GET /api/route/risk-map` | safe-route planning |
| `GET /api/incidents/{id}` | public tracking data (unguessable id) |
| `POST /api/simulate` | run a synthetic scenario through the real pipeline |

## Configuration (`.env.example`)
`RISK_THRESHOLD` (0.65), `CRITICAL_THRESHOLD` (0.85), `CONFIRM_TIMEOUT_SEC` (20), `PUBLIC_BASE_URL`
(set to your public https URL so alert links work for contacts), Twilio / SMTP / `EMERGENCY_WEBHOOK_URL`.
Export them as environment variables before `python run.py`.

## Evaluation (accuracy, precision, recall, F1, confusion matrix, ROC-AUC)

```bash
python -m training.evaluate            # about 1 minute; add --quick for a faster run
```
Writes `reports/evaluation_report.md`, `evaluation_report.json`, `confusion_matrices.png`, `roc_curves.png`.
Test data is freshly generated with a seed never used in training. A "stress" test adds extra sensor,
background and camera noise. Results on the bundled synthetic data:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Motion, 4 classes (normal / running / fall / struggle) | 1.000 | 1.000 | 1.000 | 1.000 (macro) | - |
| Audio, scream / cry for help | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Vision, violence | 0.981 | 0.947 | 0.989 | 0.967 | 0.997 |
| Risk fusion at the 0.65 alert threshold | 0.874 | 0.889 | 0.644 | 0.747 | 0.926 |
| Street-risk regressor | R2 0.986, MAE 0.018, RMSE 0.022 | | | | |

* Fusion false-alarm rate is 3.3 % at the default threshold, versus 13.6 % for the naive "any sensor fires" rule.
  The cost is lower per-window recall, which the persistence rule and the user-confirmation step make up for.
* Safe-route planner (60 random routes): the safest route was never riskier than the fastest, with a mean risk
  reduction of 34 % for about 12 extra walking minutes.
* End to end (20 runs per scenario): fall, scream and violence raised an alert in 20/20 runs; normal and single
  loud noise raised none (event recall 1.0, false-alarm rate 0.0).
* Under heavy noise: motion 98 %, audio 97 % accuracy; vision is the most noise-sensitive module (ROC-AUC stays
  0.996 but its 0.5 threshold needs re-calibration on noisy footage; see the report).

## Important: honest limitations (mention these in your report / viva)
* **Models are trained on synthetic data** produced by physically-motivated simulators
  (`app/modules/synthetic.py`) so the project runs anywhere. The near-perfect scores show the pipeline works,
  *not* real-world accuracy. Re-train on real data before any real use:
  * audio: scream / non-scream clips (Kaggle "Human Screaming Detection", AudioSet, ESC-50) ->
    `python -m training.train_real --audio-dir data/audio` (folders `distress/` and `normal/`)
  * video: RWF-2000 / Real-Life Violence Situations / Hockey Fights -> `--video-dir data/video`
    (folders `violence/` and `nonviolence/`)
  * motion: SisFall / UP-Fall -> `motion.train_from_arrays(X, y)`
  * street risk: real crime / lighting / incident records via `RouteEngine.from_edges_csv(nodes.csv, edges.csv)`
    or an OpenStreetMap road graph (e.g. `osmnx`) with those attributes joined on.
* The city map is a synthetic grid around Tirupati; routes outside it are rejected.
* Browser sensors only work while the page is open; a production system needs a native Android/iOS background
  service. Alerts are simulated until Twilio/SMTP/webhook credentials are provided; the system does **not**
  contact police by itself, so integrate with an official control-room API where one exists.
* Demo-level security (no login, in-memory sessions). Add authentication, HTTPS, encryption of evidence and
  consent/privacy handling (camera + microphone data) before deployment.
* This is a decision-support tool, not a replacement for emergency services (India: 112, women helpline 181).

## Project layout
```
app/         main.py (API) pipeline.py (fusion + decisions) emergency.py db.py config.py
app/modules  motion.py audio.py vision.py route.py risk.py synthetic.py
app/static   index.html app.js style.css track.html
training/    train_all.py train_real.py        tests/  test_modules.py test_api.py
models/      trained *.joblib + metrics.json   data/   city_graph.json (+ runtime db / outbox / evidence)
```
