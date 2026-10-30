# Model card — smartphone vehicle dead-reckoning motion model

## What it is

A small causal temporal network that reads a smartphone's 6-axis IMU and emits,
once per sample, the quantities a navigation filter needs while GNSS is degraded
or absent:

| output | type | meaning |
|---|---|---|
| `speed_mps` | float ≥ 0 | vehicle forward speed |
| `speed_sigma` | float > 0 | heteroscedastic 1σ on that speed |
| `attitude_correction` | float[3] | rotation vector (roll, pitch, yaw), radians, vehicle frame |
| `motion_probabilities` | float[8] | stationary, normal_driving, acceleration, braking, turning, rough_road, pothole_bump, phone_movement |
| `phone_reliability` | float ∈ [0,1] | `C_phone`, trustworthiness of this handset right now |
| `alignment_confidence` | float ∈ [0,1] | `C_align`, confidence in the phone→vehicle frame |

It is a **learned virtual motion sensor**, not a navigation system. It never
predicts latitude or longitude, and it never takes GNSS as an input.

## Intended use

Producing a speed measurement, with an honest covariance, for an ESKF/InEKF that
is dead-reckoning a vehicle through a tunnel, an urban canyon, a car park or a
jamming event. The reliability output is meant to be consumed as a covariance
scale:

```
R_eff = R_ai · (1 + λ (1 − C_phone)^p)
```

which is strictly positive and monotonically decreasing in `C_phone`, so the
filter can only become more conservative — never over-confident — because of this
term.

## Out of scope

- Not a positioning model. Integrating its speed without a filter will drift.
- Not validated on two-wheelers, off-road driving, or non-passenger vehicles.
- Not validated on real unseen handsets (see *Limitations*).
- Not a safety-critical component; it has no fail-operational guarantees.

## Inputs

Six raw channels (`ax, ay, az, gx, gy, gz`) plus causal summary statistics
(vibration energy, low-frequency magnitudes, jerk, rate of change of vibration)
and a sampling-health channel, standardised with statistics fitted on the
training split only. Optional variants add the causal phone-to-vehicle alignment
outputs. The window is strictly causal — the prediction at sample *t* uses only
samples ≤ *t*.

Magnetometer, gravity and fused-orientation channels are available but are
**not** in the recommended configuration: on IO-VNBD the fused orientation
contradicts the accelerometer and does not track the vehicle, and the ablation is
the arbiter of whether the others earn their place.

## Training data

[IO-VNBD](https://github.com/onyekpeu/IO-VNBD) — UK, Nigeria and France public
roads, one Android handset at 10 Hz, synchronised with a vehicle CAN/GNSS logger.
After gap segmentation, per-span lag correction and a phone/vehicle coupling
gate, **22.9 h across 44 segments and 38 trips** survive out of ~30 h recorded.

Labels come from the CAN bus: `Indicated Vehicle Speed` for speed (cross-checked
against four wheel-speed sensors, disagreements masked), CAN dynamics for motion
state, a non-causal alignment reference for attitude, and a constructed
six-factor proxy for reliability. Motion classes are **rule-based** — the dataset
has no manual motion annotation, so the rules define the task.

## Evaluation

See [`RESULTS.md`](RESULTS.md). Splits are at trip level and balanced by duration,
never at row level. Held-out-driver, held-out-vehicle and held-out-route
protocols are reported separately from in-domain performance, together with
orientation, handset-movement, noise, sampling-fault, vibration and simulated
device stress tests.

Uncertainty is judged by calibration (E[z²], coverage, ECE), sharpness and
discrimination against a constant-σ reference that is calibrated by construction
and carries no information. Reliability is judged by whether it *orders* error,
not by whether it reproduces its own training proxy.

## Limitations

- **No unseen-device evaluation is possible.** IO-VNBD contains one handset.
  Device generalisation is a *simulated* sensitivity study over published MEMS
  error characteristics and is labelled as such everywhere it appears.
- **Driver and vehicle are perfectly confounded** — each driver recorded with one
  car — so a held-out-driver result cannot be attributed to driver or vehicle
  alone.
- **No cross-domain evaluation.** No Indian-road dataset is present. The loader
  and split machinery accept one without changes to the model or metrics.
- **Motion metrics measure agreement with documented rules**, not with human
  judgement.
- **The `phone_movement` class on clean data is unverified** — the handset barely
  moves in this corpus — so detection is scored against *injected* events, where
  ground truth is exact.
- **The mount in this corpus is compliant** (~11% longitudinal transmission). A
  rigid cradle is a different, easier regime; a phone loose in a bag is a harder
  one, and neither is represented.
- **Speed error grows with speed.** The stratified tables should be read before
  trusting the pooled number for any particular operating regime.

## Ethical and privacy notes

The model consumes inertial data only. It does not require, and is not trained
to accept, GNSS position at inference. Inertial traces are nonetheless
identifying in aggregate — driving style and route are recoverable from them — so
on-device inference (which this model is sized for) is the appropriate
deployment, and raw traces should not be uploaded without consent.

## Reproduction

`README.md` gives the full command sequence. `scripts/run_checks.py` verifies the
pipeline invariants — causality, split integrity, normalisation conditioning —
that would otherwise fail silently.
