# Results

All numbers are produced by `scripts/evaluate.py` from the checkpoint's own held-out split and read verbatim out of `results/<run>/metrics.json`. Speed is in m/s unless a table says otherwise.

**Training budget.** Every run trains for exactly 20 epochs on the same windows with the same seed and optimiser; early stopping is disabled so that no comparison is confounded by one model having been stopped sooner than another.

## Summary of findings

Each statement below is computed from the tables that follow, not written by hand.

- **Architecture.** `B5_transformer` has the lowest speed RMSE (3.643 m/s), 0.1% better than the next best `B4_tcn` (3.648). Full order: B5_transformer 3.64 < B4_tcn 3.65 < B3_cnn_gru 3.67 < B1_cnn 3.73 < B2_gru 3.74 < B0_mlp 3.78.
- **Against the floor.** The best model reaches 3.643 m/s against 7.098 for the best possible constant predictor — a 49% reduction. A model failing to beat 7.10 has learned nothing trip-specific.
- **Ablation.** Adding the motion head improves speed RMSE by 2.7% relative to `B3_cnn_gru` (3.669 → 3.570 m/s).
- **Ablation.** Adding heteroscedastic uncertainty improves speed RMSE by 0.3% relative to `B3_cnn_gru` (3.669 → 3.657 m/s).
- **Ablation.** Adding alignment channels + attitude head costs speed RMSE by 12.5% relative to `B3_cnn_gru` (3.669 → 4.126 m/s).
- **Ablation.** Adding the reliability head costs speed RMSE by 0.4% relative to `B3_cnn_gru` (3.669 → 3.684 m/s).
- **Ablation.** The full multi-task model costs speed RMSE by 9.7% relative to `B3_cnn_gru` (3.669 → 4.024 m/s).
- **Window length.** 5 s is best (3.609 m/s); across 1–5 s the spread is only 8.2%, so the shortest acceptable window can be chosen on latency grounds.
- **Uncertainty (`A4_cnngru_unc`).** NLL 2.233 vs 2.716 for an uninformative constant σ — the heteroscedastic head does earn its place. E[z²] = 1.14 (1.0 is calibrated), ρ(σ, |error|) = +0.700.
- **Reliability (`A6_cnngru_unc_rel`).** ρ(C_phone, |error|) = -0.398 and speed RMSE is 2.15× higher in the least-reliable bin than the most reliable (not monotone across bins). Negative ρ is the correct sign.
- **Attitude (`A5_cnngru_unc_align`).** The correction head reduces geodesic error from 71.3° (trusting the causal estimator) to 49.7°, +30.3%.
- **Generalisation.** `unseen_driver_A`: 4.407 m/s, +23% versus the in-domain best (3.570).
- **Generalisation.** `unseen_driver_B`: 4.558 m/s, +28% versus the in-domain best (3.570).
- **Generalisation.** `unseen_route_Vw`: 4.906 m/s, +37% versus the in-domain best (3.570).
- **Generalisation.** `unseen_vehicle_V`: 10.543 m/s, +195% versus the in-domain best (3.570).
- **Robustness (`A7_full`).** Worst condition is `vibration_severe` at 3.28× the clean RMSE; 21/30 conditions stay within 10% of clean.

## 0. Reference floors

An RMSE means nothing without knowing what costs nothing. These are evaluated on the same primary test split as every model below.

| baseline | MAE | RMSE | p95 AE |
|---|---|---|---|
| predict train mean | 7.061 | 8.527 | 13.355 |
| predict train median | 6.388 | 7.875 | 12.042 |
| oracle constant | 5.712 | 7.098 | 14.685 |

`oracle constant` uses the test set's own mean, so it is not achievable in practice — it is the best any constant predictor could possibly do and marks the point below which a model has learned nothing about *this* trip.

## 1. Architecture comparison (B0–B5)

Single-task speed head, no uncertainty, identical channels, window, split, seed, optimiser and epoch budget. The only difference between rows is the encoder.

Augmentation is **on for every run in every table** (orientation, sensor-noise, dropout, spike and simulated-device corruption of the raw six axes). Orientation and noise robustness are part of the task, and holding the policy fixed keeps each comparison to the single factor being varied.

| run | arch | params | win s | MAE | RMSE | medAE | p95AE | relMAE | R2 | NLL | E[z²] | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0_mlp | mlp | 28,289 | 3.0 | 2.479 | 3.781 | 1.549 | 8.454 | 0.378 | 0.716 | — | — | — |
| B1_cnn | cnn | 73,777 | 3.0 | 2.470 | 3.726 | 1.531 | 8.088 | 0.363 | 0.724 | — | — | — |
| B2_gru | gru | 15,617 | 3.0 | 2.432 | 3.741 | 1.439 | 8.238 | 0.347 | 0.722 | — | — | — |
| B3_cnn_gru | cnn_gru | 72,353 | 3.0 | 2.453 | 3.669 | 1.503 | 7.898 | 0.363 | 0.733 | — | — | — |
| B4_tcn | tcn | 94,225 | 3.0 | 2.391 | 3.648 | 1.419 | 7.944 | 0.349 | 0.736 | — | — | — |
| B5_transformer | transformer | 38,833 | 3.0 | 2.381 | 3.643 | 1.457 | 7.807 | 0.337 | 0.737 | — | — | — |

## 2. Component ablation (A1–A7)

`A1` and `A2` are the same configurations as `B1_cnn` and `B3_cnn_gru`; the ladder continues from the architecture comparison rather than retraining identical models under new names.

| run | arch | params | win s | MAE | RMSE | medAE | p95AE | relMAE | R2 | NLL | E[z²] | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1_cnn_only (= B1_cnn) | cnn | 73,777 | 3.0 | 2.470 | 3.726 | 1.531 | 8.088 | 0.363 | 0.724 | — | — | — |
| A2_cnn_gru (= B3_cnn_gru) | cnn_gru | 72,353 | 3.0 | 2.453 | 3.669 | 1.503 | 7.898 | 0.363 | 0.733 | — | — | — |
| A3_cnngru_motion | cnn_gru | 72,873 | 3.0 | 2.304 | 3.570 | 1.346 | 7.822 | 0.326 | 0.747 | — | — | — |
| A4_cnngru_unc | cnn_gru | 72,418 | 3.0 | 2.389 | 3.657 | 1.395 | 7.982 | 0.344 | 0.735 | 2.233 | 1.14 | 0.026 |
| A5_cnngru_unc_align | cnn_gru | 73,813 | 3.0 | 2.752 | 4.126 | 1.732 | 9.063 | 0.418 | 0.662 | 2.506 | 0.97 | 0.039 |
| A6_cnngru_unc_rel | cnn_gru | 72,808 | 3.0 | 2.410 | 3.684 | 1.385 | 8.108 | 0.346 | 0.731 | 2.257 | 1.17 | 0.029 |
| A7_full | cnn_gru | 74,723 | 3.0 | 2.633 | 4.024 | 1.567 | 9.294 | 0.389 | 0.679 | 2.452 | 0.90 | 0.051 |

## 3. Window length

Same architecture, heads and budget throughout; only the causal window changes. The 3 s row is the identical configuration to `A4_cnngru_unc` in the ablation above, trained as a separate process from the same seed — their agreement is a determinism check on the whole pipeline.

| run | arch | params | win s | MAE | RMSE | medAE | p95AE | relMAE | R2 | NLL | E[z²] | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W1s | cnn_gru | 72,418 | 1.0 | 2.615 | 3.906 | 1.631 | 8.491 | 0.396 | 0.698 | 2.316 | 0.92 | 0.047 |
| W2s | cnn_gru | 72,418 | 2.0 | 2.604 | 3.866 | 1.626 | 8.173 | 0.383 | 0.704 | 2.293 | 0.95 | 0.037 |
| W3s | cnn_gru | 72,418 | 3.0 | 2.389 | 3.657 | 1.395 | 7.982 | 0.344 | 0.735 | 2.233 | 1.14 | 0.026 |
| W5s | cnn_gru | 72,418 | 5.0 | 2.348 | 3.609 | 1.424 | 7.648 | 0.338 | 0.741 | 2.245 | 1.16 | 0.024 |

## 4. Generalisation protocols

Driver and vehicle are perfectly confounded in IO-VNBD — each driver recorded with exactly one car — so a held-out-driver result is simultaneously a held-out-vehicle result and cannot be attributed to either factor alone. There is only one handset in the corpus, so no held-out-device protocol exists; device generalisation is simulated (§6).

| run | protocol | params | win s | MAE | RMSE | medAE | p95AE | relMAE | R2 | NLL | E[z²] | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P_unseen_driver_A | unseen_driver_A | 74,723 | 3.0 | 3.038 | 4.407 | 2.089 | 9.407 | 0.431 | 0.478 | 2.816 | 1.80 | 0.039 |
| P_unseen_driver_B | unseen_driver_B | 74,723 | 3.0 | 3.324 | 4.558 | 2.423 | 9.627 | 0.379 | 0.357 | 2.660 | 1.47 | 0.050 |
| P_unseen_route_Vw | unseen_route_Vw | 74,723 | 3.0 | 3.512 | 4.906 | 2.756 | 9.907 | 0.384 | 0.779 | 2.615 | 1.07 | 0.013 |
| P_unseen_vehicle_V | unseen_vehicle_V | 74,723 | 3.0 | 7.848 | 10.543 | 5.688 | 20.929 | 0.488 | -0.232 | 9.757 | 15.71 | 0.377 |

## 4b. Checkpoint selection

Selection minimises validation speed RMSE **penalised by miscalibration** (`rmse x (1 + 0.25 |log E[z^2]|)`), which is what the brief asks for. That criterion can prefer a slightly less accurate but better-calibrated epoch, so the RMSE-optimal epoch is reported alongside it: the gap between the two columns is the accuracy deliberately traded for calibration, not a training failure.

| run | epochs | selected epoch | val RMSE @ selected | RMSE-optimal epoch | best val RMSE | gap |
|---|---|---|---|---|---|---|
| A3_cnngru_motion | 20 | 9 | 3.561 | 9 | 3.561 | 0.0% |
| A4_cnngru_unc | 20 | 11 | 3.391 | 11 | 3.391 | 0.0% |
| A5_cnngru_unc_align | 20 | 3 | 3.782 | 3 | 3.782 | 0.0% |
| A6_cnngru_unc_rel | 20 | 11 | 3.410 | 7 | 3.406 | 0.1% |
| A7_full | 20 | 3 | 3.792 | 8 | 3.625 | 4.6% |
| B0_mlp | 20 | 6 | 4.121 | 6 | 4.121 | 0.0% |
| B1_cnn | 20 | 7 | 3.606 | 7 | 3.606 | 0.0% |
| B2_gru | 20 | 8 | 3.721 | 8 | 3.721 | 0.0% |
| B3_cnn_gru | 20 | 7 | 3.528 | 7 | 3.528 | 0.0% |
| B4_tcn | 20 | 11 | 3.579 | 11 | 3.579 | 0.0% |
| B5_transformer | 20 | 9 | 4.032 | 9 | 4.032 | 0.0% |
| P_unseen_driver_A | 20 | 5 | 3.689 | 3 | 3.525 | 4.6% |
| P_unseen_driver_B | 20 | 8 | 3.489 | 8 | 3.489 | 0.0% |
| P_unseen_route_Vw | 20 | 3 | 3.825 | 3 | 3.825 | 0.0% |
| P_unseen_vehicle_V | 20 | 6 | 3.599 | 2 | 3.474 | 3.6% |
| W1s | 20 | 7 | 3.834 | 7 | 3.834 | 0.0% |
| W2s | 20 | 6 | 3.587 | 6 | 3.587 | 0.0% |
| W3s | 20 | 11 | 3.391 | 11 | 3.391 | 0.0% |
| W5s | 20 | 4 | 3.367 | 4 | 3.367 | 0.0% |

## 5. Detailed results — `A7_full`

Architecture `cnn_gru`, 74,723 parameters, 3.0 s window, heads ['speed', 'uncertainty', 'attitude', 'motion', 'reliability'], 10,250 test windows.

### 5.1 Speed error by speed band

| band | n | MAE | RMSE | medAE | p95AE | rel MAE |
|---|---|---|---|---|---|---|
| 0-10 km/h | 2,959 | 0.964 | 1.883 | 0.301 | 4.313 | 1.372 |
| 10-30 km/h | 1,928 | 2.912 | 3.826 | 2.220 | 7.513 | 0.540 |
| 30-60 km/h | 4,183 | 2.400 | 3.340 | 1.737 | 7.244 | 0.214 |
| 60-100 km/h | 1,114 | 6.724 | 7.667 | 6.589 | 12.986 | 0.300 |
| >100 km/h | 66 | 15.042 | 15.134 | 14.988 | 17.646 | 0.499 |

### 5.2 Speed error by true motion state

| motion state | n | MAE | RMSE | p95AE |
|---|---|---|---|---|
| stationary | 1,849 | 0.497 | 1.075 | 2.333 |
| normal_driving | 4,352 | 3.628 | 5.052 | 11.230 |
| acceleration | 755 | 1.864 | 2.649 | 4.957 |
| braking | 2,204 | 2.692 | 3.721 | 8.113 |
| turning | 523 | 1.730 | 2.498 | 4.835 |
| rough_road | 188 | 3.845 | 5.066 | 9.476 |
| pothole_bump | 89 | 3.109 | 4.203 | 9.303 |
| phone_movement | 290 | 3.585 | 5.008 | 8.681 |

### 5.3 Uncertainty calibration

| model | NLL | E[z²] | ECE | mean σ | ρ(σ,|e|) |
|---|---|---|---|---|---|
| heteroscedastic head | 2.452 | 0.90 | 0.051 | 3.514 | 0.590 |
| constant sigma = RMSE | 2.811 | 1.00 | 0.061 | 4.024 | 0.000 |

The constant-sigma row is calibrated on average by construction and carries no information about *which* predictions are bad. Beating its NLL is the minimum bar for a heteroscedastic head; the rank correlation ρ(σ,|e|) is what makes the output useful to a filter.

Nominal vs empirical coverage:

| nominal | empirical | gap (pp) |
|---|---|---|
| 50% | 63.4% | +13.4 |
| 68% | 76.8% | +8.8 |
| 80% | 85.4% | +5.4 |
| 90% | 91.9% | +1.9 |
| 95% | 94.8% | -0.2 |
| 99% | 97.8% | -1.2 |

Predicted σ against realised error (decile bins):

| mean σ | n | realised RMSE | realised MAE |
|---|---|---|---|
| 0.777 | 1,025 | 0.286 | 0.165 |
| 1.164 | 1,025 | 0.611 | 0.453 |
| 1.942 | 1,025 | 1.580 | 1.260 |
| 2.902 | 1,025 | 3.166 | 2.326 |
| 3.714 | 1,025 | 4.527 | 3.254 |
| 4.175 | 1,025 | 4.596 | 3.241 |
| 4.517 | 1,025 | 4.837 | 3.429 |
| 4.842 | 1,025 | 4.662 | 3.355 |
| 5.225 | 1,025 | 5.533 | 4.208 |
| 5.879 | 1,025 | 5.620 | 4.642 |

### 5.4 Motion classification

Accuracy **0.516**, macro-F1 **0.501**, balanced accuracy **0.663**, weighted F1 **0.507**.

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| stationary | 0.744 | 0.949 | 0.834 | 1,849 |
| normal_driving | 0.805 | 0.266 | 0.399 | 4,352 |
| acceleration | 0.332 | 0.530 | 0.408 | 755 |
| braking | 0.387 | 0.500 | 0.437 | 2,204 |
| turning | 0.648 | 0.866 | 0.741 | 523 |
| rough_road | 0.143 | 0.761 | 0.241 | 188 |
| pothole_bump | 0.206 | 0.652 | 0.314 | 89 |
| phone_movement | 0.529 | 0.783 | 0.631 | 290 |

Confusion matrix, row-normalised (%), rows = truth:

| true \ pred | stationar | normal_dr | accelerat | braking | turning | rough_roa | pothole_b | phone_mov | support |
|---|---|---|---|---|---|---|---|---|---|
| **stationary** | 94.9 | 0.0 | 1.2 | 3.8 | 0.1 | 0.0 | 0.0 | 0.0 | 1849 |
| **normal_driving** | 3.5 | 26.6 | 12.7 | 34.0 | 2.1 | 14.9 | 3.6 | 2.6 | 4352 |
| **acceleration** | 2.4 | 7.3 | 53.0 | 20.3 | 7.3 | 4.9 | 1.6 | 3.3 | 755 |
| **braking** | 19.6 | 9.8 | 8.3 | 50.0 | 3.1 | 5.9 | 1.5 | 1.7 | 2204 |
| **turning** | 0.2 | 0.6 | 5.0 | 4.2 | 86.6 | 1.3 | 0.4 | 1.7 | 523 |
| **rough_road** | 0.0 | 3.2 | 2.7 | 2.1 | 1.1 | 76.1 | 9.0 | 5.9 | 188 |
| **pothole_bump** | 0.0 | 1.1 | 3.4 | 5.6 | 3.4 | 14.6 | 65.2 | 6.7 | 89 |
| **phone_movement** | 0.0 | 0.0 | 3.4 | 3.1 | 8.3 | 6.2 | 0.7 | 78.3 | 290 |

Operationally costly confusions:

| pair | direction | rate |
|---|---|---|
| turning vs phone movement | turning as phone movement | 1.72% |
| turning vs phone movement | phone movement as turning | 8.28% |
| pothole bump vs rough road | pothole bump as rough road | 14.61% |
| pothole bump vs rough road | rough road as pothole bump | 9.04% |
| braking vs rough road | braking as rough road | 5.94% |
| braking vs rough road | rough road as braking | 2.13% |
| stationary vs phone movement | stationary as phone movement | 0.00% |
| stationary vs phone movement | phone movement as stationary | 0.00% |

### 5.5 Attitude correction

| model | roll MAE° | pitch MAE° | yaw MAE° | geodesic MAE° | geodesic median° |
|---|---|---|---|---|---|
| predicted correction | 1.37 | 1.67 | 69.50 | 51.96 | 42.39 |
| identity (trust the causal estimator) | 1.27 | 1.30 | 71.15 | 71.30 | 56.93 |

Improvement over the identity baseline: geodesic_mae **+27.1%**, geodesic_median **+25.5%**, yaw_mae **+2.3%**, pitch_mae **-28.2%**, roll_mae **-8.0%**

### 5.6 Smartphone reliability

| C_phone bin | n | mean C | speed RMSE | MAE | p95 AE |
|---|---|---|---|---|---|
| 0.0-0.2 | 238 | 0.17 | 7.307 | 5.454 | 15.804 |
| 0.2-0.4 | 1,728 | 0.32 | 5.784 | 4.361 | 12.661 |
| 0.4-0.6 | 3,039 | 0.50 | 4.402 | 3.078 | 9.924 |
| 0.6-0.8 | 5,236 | 0.69 | 2.639 | 1.676 | 5.782 |
| 0.8-1.0 | 9 | None | None | None | None |

Rank correlation between C_phone and absolute speed error: **-0.365** (negative is correct — higher confidence, lower error). Monotone across bins: **True**. RMSE ratio between the least- and most-reliable bins: **2.77×**.

Filter consistency: mean normalised innovation squared is **0.90** using the model's σ alone and **0.31** after reliability inflation with λ = 8.23, p = 2 (1.0 is consistent; above 1 means the filter would still be over-confident).

## 6. Robustness / stress tests — `A7_full`

Corruption is applied to the raw six axes at segment level and every derived channel is recomputed from the corrupted stream, so no clean view of the signal survives anywhere in the input.

### 6.1 Orientation

| condition | speed RMSE | RMSE / clean | mean C_phone | mean σ |
|---|---|---|---|---|
| clean (reference) | 4.024 | 1.00 | 0.560 | 3.514 |
| pitch+20 | 4.063 | 1.01 | 0.562 | 3.838 |
| pitch-20 | 4.035 | 1.00 | 0.567 | 3.532 |
| portrait_to_flat | 5.351 | 1.33 | 0.455 | 6.066 |
| random_pose | 4.289 | 1.07 | 0.543 | 4.332 |
| roll+20 | 3.936 | 0.98 | 0.565 | 3.749 |
| roll-20 | 4.188 | 1.04 | 0.560 | 3.813 |
| yaw+180 | 4.577 | 1.14 | 0.566 | 3.478 |
| yaw+30 | 4.170 | 1.04 | 0.562 | 3.523 |
| yaw+90_landscape | 4.243 | 1.05 | 0.569 | 3.583 |
| yaw-30 | 4.037 | 1.00 | 0.564 | 3.551 |

### 6.2 Movement

| condition | speed RMSE | RMSE / clean | mean C_phone | mean σ |
|---|---|---|---|---|
| clean (reference) | 4.024 | 1.00 | 0.560 | 3.514 |
| handling_large | 4.256 | 1.06 | 0.564 | 3.699 |
| handling_small | 4.216 | 1.05 | 0.573 | 3.580 |
| pickup_and_remount | 4.389 | 1.09 | 0.568 | 3.765 |

Handling-event detection (positives are the injected events only — the heuristic `phone_movement` label on clean data is itself unverified, so scoring against it would measure agreement with a guess):

| condition | n windows | precision | recall | F1 | FPR | C during | C outside |
|---|---|---|---|---|---|---|---|
| handling_large | 26 | 0.016 | 0.269 | 0.030 | 0.043 | 0.409 | 0.565 |
| handling_small | 13 | 0.009 | 0.308 | 0.017 | 0.044 | 0.394 | 0.573 |
| pickup_and_remount | 34 | 0.029 | 0.382 | 0.054 | 0.043 | 0.368 | 0.569 |

Confidence recovery after a disturbance:

| condition | events | mean C drop | median recovery s | p90 recovery s | never recovered |
|---|---|---|---|---|---|
| handling_large | 9 | 0.094 | 5.6 | 21.6 | 1 |
| handling_small | 9 | 0.066 | 0.4 | 1.8 | 1 |
| pickup_and_remount | 9 | 0.123 | 6.8 | 26.8 | 1 |

### 6.3 Noise

| condition | speed RMSE | RMSE / clean | mean C_phone | mean σ |
|---|---|---|---|---|
| clean (reference) | 4.024 | 1.00 | 0.560 | 3.514 |
| bias_drift | 4.136 | 1.03 | 0.555 | 3.550 |
| noise_high | 8.885 | 2.21 | 0.540 | 4.699 |
| noise_low | 4.045 | 1.01 | 0.559 | 3.546 |
| noise_mid | 5.218 | 1.30 | 0.591 | 4.013 |
| saturation | 4.169 | 1.04 | 0.566 | 3.537 |
| spikes | 7.045 | 1.75 | 0.490 | 5.011 |

### 6.4 Sampling

| condition | speed RMSE | RMSE / clean | mean C_phone | mean σ |
|---|---|---|---|---|
| clean (reference) | 4.024 | 1.00 | 0.560 | 3.514 |
| burst_dropout_2s | 4.054 | 1.01 | 0.560 | 3.514 |
| dropout_20pct | 4.153 | 1.03 | 0.525 | 3.887 |
| dropout_5pct | 3.969 | 0.99 | 0.579 | 3.551 |
| timestamp_jitter | 4.031 | 1.00 | 0.557 | 3.559 |

### 6.5 Vibration

| condition | speed RMSE | RMSE / clean | mean C_phone | mean σ |
|---|---|---|---|---|
| clean (reference) | 4.024 | 1.00 | 0.560 | 3.514 |
| vibration_mild | 8.890 | 2.21 | 0.518 | 4.722 |
| vibration_rough | 11.900 | 2.96 | 0.422 | 4.908 |
| vibration_severe | 13.209 | 3.28 | 0.342 | 5.077 |

### 6.6 Device

| condition | speed RMSE | RMSE / clean | mean C_phone | mean σ |
|---|---|---|---|---|
| clean (reference) | 4.024 | 1.00 | 0.560 | 3.514 |
| device_good | 4.024 | 1.00 | 0.560 | 3.507 |
| device_poor | 4.107 | 1.02 | 0.562 | 3.554 |
| device_typical | 4.045 | 1.01 | 0.561 | 3.503 |
| device_very_poor | 4.895 | 1.22 | 0.551 | 3.912 |

These are **simulated** devices. IO-VNBD contains a single handset, so this is a controlled sensitivity study over published MEMS error characteristics, not a measurement of transfer to real unseen hardware.

## 7. Deployment cost

| run | params | FP32 MB | FP16 MB | INT8 MB | median ms (1t) | p95 ms (1t) | median ms (4t) | peak RSS MB | ONNX parity |
|---|---|---|---|---|---|---|---|---|---|
| A7_full | 74,723 | 0.336 | 0.202 | 0.208 | 0.111 | 0.167 | 0.119 | 487.3 | yes |
| B3_cnn_gru | 72,353 | 0.323 | None | 0.195 | 0.114 | 0.176 | 0.115 | 485.4 | yes |

Latency is ONNX Runtime on CPU, batch size 1 — the closest available proxy for a phone. At 10 Hz the sample budget is 100 ms per update.

- `A7_full`: **0.11%** of the 10 Hz sample budget on a single CPU thread; input ring buffer 2.3 kB.
  - FP16 halves the file (0.336 → 0.202 MB) with a maximum speed difference of 8.54e-03 m/s.
  - PyTorch dynamic INT8 (Linear + GRU): 0.311 → 0.247 MB of weights, speed RMSE change 0.0300 m/s, but median latency 0.868 ms — 7.8× **slower** than ONNX FP32. Quantisation is not worth taking at this model size; the FP32 graph already uses a fraction of the budget.
- `B3_cnn_gru`: **0.11%** of the 10 Hz sample budget on a single CPU thread; input ring buffer 1.8 kB.
  - PyTorch dynamic INT8 (Linear + GRU): 0.298 → 0.235 MB of weights, speed RMSE change 0.0396 m/s, but median latency 0.764 ms — 6.7× **slower** than ONNX FP32. Quantisation is not worth taking at this model size; the FP32 graph already uses a fraction of the budget.
