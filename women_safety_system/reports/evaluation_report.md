# Evaluation report

Generated 2026-12-11 06:24. Test data is freshly generated (seed 20261211), never used for training.
Synthetic data: results show the pipeline works, not real-world accuracy.

### MOTION (accelerometer + gyroscope) - clean test set

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| normal | 1.0 | 1.0 | 1.0 | 450 |
| running | 1.0 | 1.0 | 1.0 | 150 |
| fall | 1.0 | 1.0 | 1.0 | 150 |
| struggle | 1.0 | 1.0 | 1.0 | 150 |
| ACCURACY |  |  | 1.0 |  |
| macro F1 |  |  | 1.0 |  |

### Motion confusion matrix (rows = actual, cols = predicted)

|  | normal | running | fall | struggle |
|---|---|---|---|---|
| normal | 450 | 0 | 0 | 0 |
| running | 0 | 150 | 0 | 0 |
| fall | 0 | 0 | 150 | 0 |
| struggle | 0 | 0 | 0 | 150 |

### BINARY DETECTORS (positive = danger)

| module | test set | accuracy | precision | recall | f1 | ROC-AUC | false-alarm | n |
|---|---|---|---|---|---|---|---|---|
| motion (danger) | clean | 1.0 | 1.0 | 1.0 | 1.0 |  | 0.0 | 900 |
| motion (danger) | stress_noise | 0.9844 | 0.9554 | 1.0 | 0.9772 |  | 0.0233 | 900 |
| audio | clean | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 540 |
| audio | stress_noise | 0.9685 | 0.8759 | 1.0 | 0.9339 | 0.9994 | 0.0405 | 540 |
| vision | clean | 0.981 | 0.9468 | 0.9889 | 0.9674 | 0.9971 | 0.0222 | 315 |
| vision | stress_noise | 0.6032 | 0.4186 | 1.0 | 0.5902 | 0.9957 | 0.5556 | 315 |

### AUDIO: share of clips predicted as danger, by sound/scene type (clean | stress)

| type | clean | stress_noise |
|---|---|---|
| scream | 1.0 | 1.0 |
| help | 1.0 | 1.0 |
| speech | 0.0 | 0.0 |
| shout | 0.0 | 0.217 |
| traffic | 0.0 | 0.0 |
| music | 0.0 | 0.0 |
| impact | 0.0 | 0.0 |
| silence | 0.0 | 0.0 |
| laugh | 0.0 | 0.067 |

### VISION: share of clips predicted as danger, by sound/scene type (clean | stress)

| type | clean | stress_noise |
|---|---|---|
| calm_walk | 0.0 | 0.511 |
| crowd | 0.0 | 0.222 |
| run | 0.022 | 0.556 |
| camera_shake | 0.089 | 1.0 |
| static | 0.0 | 0.489 |
| fight | 0.978 | 1.0 |
| struggle | 1.0 | 1.0 |

### RISK FUSION ENGINE (ROC-AUC 0.9261) at different alert thresholds (system default = 0.65)

| threshold | accuracy | precision | recall | f1 | false-alarm |
|---|---|---|---|---|---|
| 0.3 | 0.8676 | 0.7374 | 0.84 | 0.7854 | 0.1212 |
| 0.5 | 0.8826 | 0.8339 | 0.7405 | 0.7844 | 0.0598 |
| 0.65 | 0.8742 | 0.8894 | 0.6441 | 0.7471 | 0.0325 |
| 0.8 | 0.8562 | 0.9409 | 0.5352 | 0.6823 | 0.0136 |
| naive 'any sensor>=0.5' | 0.8592 | 0.7166 | 0.8469 | 0.7763 | 0.1358 |

### STREET-RISK REGRESSOR

| MAE | RMSE | R2 |
|---|---|---|
| 0.0178 | 0.0222 | 0.9857 |

### SAFE-ROUTE PLANNER

| routes_tested | safest_not_riskier_than_fastest_pct | mean_risk_reduction_pct | median_risk_reduction_pct | mean_extra_walking_min |
|---|---|---|---|---|
| 60 | 100.0 | 34.4 | 38.1 | 12.3 |

### END-TO-END (whole pipeline, 20 random runs per scenario)

| scenario | alerts raised | runs | rate |
|---|---|---|---|
| normal | 0 | 20 | 0.0 |
| false_alarm | 0 | 20 | 0.0 |
| fall | 20 | 20 | 1.0 |
| scream | 20 | 20 | 1.0 |
| violence | 20 | 20 | 1.0 |

### END-TO-END SUMMARY (fall/scream/violence = should alert; normal/false_alarm = should not)

| event_recall | event_precision | false_alarm_rate | accuracy |
|---|---|---|---|
| 1.0 | 1.0 | 0.0 | 1.0 |

![confusion matrices](confusion_matrices.png)

![ROC curves](roc_curves.png)