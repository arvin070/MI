# G2_OFFLINE_V1 — final release report

**G2_OFFLINE_V1 · version 1.0.0 · FROZEN**

Frozen 2026-10-06T10:06:14.701868+00:00. Checkpoint `00d2c620e7402714e6f99462…`. Every prediction reports its model version through `AIReading.model_version`.

## Model

| | |
|---|---|
| architecture | cnn_gru |
| parameters | 72,418 |
| exported size | 0.325 MB FP32 |
| input | float32 (1, 15, 30) channel-first |
| window | 30 samples · 3.0 s · stride 8 |
| checkpoint | `00d2c620e7402714e6f99462d6daf3d2a5892f0a94c13c60bdb483f64e9fc0c5` |

## Lineage

| Component | SHA-256 |
|---|---|
| sensor pipeline | `1e73ba610f13f89c45771ce22d4c05b7…` |
| calibration | `81f6b87544a1d5e46ea8de51de05083f…` |
| quality engine | `77066279e2a7b776351056c5b84d8e0b…` |
| preprocessing | `fd2ca327266e5cf4fe118e52447b19a4…` |
| uncertainty | `1e36600bba5914a7eb984a7bb7bb821a…` |
| reliability | `a42d598f7b81f8beae0f7db39dc458cd…` |
| end to end | `307183206a76f8efb428ed6fb0ed9371…` |
| g2 checkpoint | `00d2c620e7402714e6f99462d6daf3d2…` |
| feature schema | `7e56a092e06719d237a6121b2cabe5fb…` |
| window configuration | `51f4eed5b0c47b5170482e13c63034d8…` |
| reliability configuration | `4ada170849331885146ded6795b4e9ef…` |
| runtime export | `ea23e1544e0689f98a5b3160de30be44…` |
| end to end configuration | `38eaa7fdd2656d3bf1bbec67680a0a5e…` |

## Dataset

| | |
|---|---|
| dataset | `datasets/iovnbd_v1` |
| protocol / split seed | primary / 1234 |
| meta hash | `a9e6b88304059bdebef15a95db06a2e9…` |
| test windows per condition | 10,250 |
| conditions reported | 7 |

## Final performance — frozen test split, run once

| | ungated | after gating |
|---|---:|---:|
| RMSE | 5.069 | **1.541** |
| MAE | 3.688 | **1.068** |
| p95 abs error | 10.875 | 3.259 |
| error > 5 m/s | 28.06% | **1.25%** |
| ECE | 0.0249 | — |
| E[z²] | 1.053 | — |
| NLL | 2.863 | — |

### By condition

| Condition | n | RMSE (95% CI) | MAE | Δ% | ECE | E[z²] | mean σ |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 10,250 | 3.640 [3.55, 3.73] | 2.350 | +0.0% | 0.0699 | 0.888 | 3.24 |
| noise_high | 10,250 | 6.748 [6.67, 6.83] | 5.405 | +85.4% | 0.0830 | 1.556 | 5.38 |
| gyro_only_high | 10,250 | 3.879 [3.80, 3.96] | 2.760 | +6.6% | 0.0431 | 0.852 | 3.82 |
| vibration_mild | 10,250 | 4.558 [4.48, 4.64] | 3.401 | +25.2% | 0.0345 | 1.067 | 4.52 |
| vibration_rough | 10,250 | 4.802 [4.71, 4.89] | 3.424 | +31.9% | 0.0785 | 0.887 | 4.80 |
| vibration_mild+noise_high | 10,250 | 6.275 [6.20, 6.35] | 5.059 | +72.4% | 0.0498 | 1.253 | 5.63 |
| vibration_rough+noise_low | 10,250 | 4.775 [4.69, 4.86] | 3.418 | +31.2% | 0.0788 | 0.865 | 4.82 |

## Reliability

| | |
|---|---:|
| coverage (RELIABLE) | 12.6% |
| usable (RELIABLE + DEGRADED) | 36.0% |
| rejection | 64.0% |
| false acceptance | 1.25% |
| false rejection | 60.8% |
| detection rate | 89.5% |

State distribution: RELIABLE 12.6% · DEGRADED 23.4% · UNRELIABLE 64.0% · INVALID 0.0%

## Against the historical baseline

Worst absolute difference across 7 conditions: **0.0000%**. Identical model, split and protocol; any residual is float accumulation order, not a change in behaviour.

| Condition | historical | final | Δ% |
|---|---:|---:|---:|
| clean | 3.6402 | 3.6402 | +0.0000% |
| noise_high | 6.7483 | 6.7483 | -0.0000% |
| gyro_only_high | 3.8787 | 3.8787 | +0.0000% |
| vibration_mild | 4.5577 | 4.5577 | -0.0000% |
| vibration_rough | 4.8023 | 4.8023 | -0.0000% |
| vibration_mild+noise_high | 6.2753 | 6.2753 | -0.0000% |
| vibration_rough+noise_low | 4.7754 | 4.7754 | +0.0000% |

## Validation suites

| Suite | checks | result |
|---|---:|:--:|
| golden regression | 102 | PASS |
| reliability layer | 58 | PASS |
| end to end | 52 | PASS |
| conformance | 8 | PASS |
| deployment equivalence | 32 | PASS |

## Reproducibility

Prediction digest `b5c7c6eeae2944a3237b262b48475aaa…`, identical across two fresh interpreters with different `PYTHONHASHSEED`: **True**.

- Python 3.14.7 · torch 2.14.0+cpu · onnxruntime 1.29.0 · numpy 2.5.2
- split seed 1234, training seed 1234
- dataset `a9e6b88304059bdebef15a95…`

```bash
.venv/bin/python -m scripts.stage10_freeze_v1
.venv/bin/python -m scripts.test_g2_offline_v1
.venv/bin/python -m scripts.test_reliability_v1
.venv/bin/python -m scripts.test_e2e_v1
.venv/bin/python -m scripts.run_conformance
```

## Known limitations

Every weakness found in Stages 5-9, carried forward unchanged.

| ID | Stage | Severity | Finding | Detected by σ? |
|---|---:|---|---|:--:|
| L1 | 5 | high | Stationary vehicles under strong sensor noise | **no** |
| L2 | 5 | medium | Speeds above 25 m/s are weak regardless of corruption | yes |
| L3 | 5 | high | Overconfidence under strong broadband noise | **no** |
| L4 | 7 | high | Module 3 quality channels invert under strong noise | n/a |
| L5 | 7 | high | False-safe predictions survive gating | **no** |
| L6 | 8 | medium | High false-rejection rate | n/a |
| L7 | 6 | low | Hardware energy was not measurable | n/a |
| L8 | 6 | medium | On-device timing measured only on an x86_64 emulator | n/a |
| L9 | 9 | low | Calibration changes the model input | n/a |

**L1 — Stationary vehicles under strong sensor noise**  
Evidence: RMSE 0.651 -> 10.544 (+1520%) in the stationary band under noise_high.  
Handling: the gate rejects most such windows, but 44% of surviving false-safe cases are stationary; low speed must never be treated as low risk.

**L2 — Speeds above 25 m/s are weak regardless of corruption**  
Evidence: RMSE 11.360 clean, 11.212 under noise_high (-1.3%).  
Handling: a baseline capability limit, not a robustness failure; 3.2% of windows.

**L3 — Overconfidence under strong broadband noise**  
Evidence: E[z^2] 1.734 at noise_high: sigma understates error by ~32%.  
Handling: the gate's sigma bands are set from validation p95, not from a Gaussian assumption, so the miscalibration is absorbed.

**L4 — Module 3 quality channels invert under strong noise**  
Evidence: all five usable channels show higher error in their best-quality quartile; every channel is negatively correlated with speed, so high reported quality means a stationary vehicle.  
Handling: excluded from the gate decision by measurement; carried in the contract as evidence only.

**L5 — False-safe predictions survive gating**  
Evidence: 264 of 29,683 accepted test windows (0.89%) exceed 5 m/s error, worst 10.59 m/s.  
Handling: consumers of a RELIABLE label must tolerate ~1% substantial error.

**L6 — High false-rejection rate**  
Evidence: 65.3% of rejected test predictions would have been acceptable.  
Handling: the price of a 25x reduction in substantial-error rate; DEGRADED remains consumable so usable coverage is 34.4%.

**L7 — Hardware energy was not measurable**  
Evidence: RAPL root-only, battery gauge cannot resolve the load (+0.00 W +/- 0.01 over 4 paired blocks).  
Handling: CPU time reported instead; no battery figure is claimed.

**L8 — On-device timing measured only on an x86_64 emulator**  
Evidence: warm median 0.1501 ms on sdk_gphone64_x86_64.  
Handling: proves the graph runs under Android ONNX Runtime and is bit-stable; ARM handset latency remains unmeasured.

**L9 — Calibration changes the model input**  
Evidence: Module 2 shifts normalised gyroscope channels by 3.01e-04.  
Handling: expected and correct; equivalence is verified with matched calibration on both sides.

## Change control

G2_OFFLINE_V1 is immutable. Any change to training data, weights, architecture, features, preprocessing, normalisation, uncertainty or a reliability threshold produces a new version.

The next candidate is **G2_OFFLINE_V2**, and it the full Stage 4-10 validation sequence.

Release contains 29 files; see `manifest/SHA256SUMS`.

