# Stage 12 — offline GNSS + IMU position fusion

Stage 12 adds a causal positioning module. It neither edits nor retrains
`G2_OFFLINE_V1`, and it does not modify the Stage-11 map core. See
[measured results](../results/stage12/REPORT.md) and
[per-seed metrics](../results/stage12/metrics.json). Verification is simulation
and interface testing; real-world navigation accuracy has not been established.

## Architecture and contracts

```text
raw accelerometer/gyro ── existing BiasEstimate ── SensorAdapter
                                      │                 │
                                      │        calibrated body IMU + mag
                                      ▼                 │
                         frozen InferencePipeline       │
                                      │                 │
                            existing PipelineOutput     │
                            quality/flags/timestamps ───┤
GNSS LocationFix (position/speed/bearing/accuracy/time) ──┤
                                                       ▼
                                                PositionFusion
                                                       │
                                          FusionOutput + LocationFix
                                                       │
                                             MapPositionAdapter
                                                       │
                                     Stage-11 LocationEngine / map consumers
```

`fusion.pipeline.OfflinePositionPipeline` composes these stages. It accepts an
existing inference instance and existing `data.preprocessing.BiasEstimate`.
It applies the existing gyro bias once. Raw accelerometer plus corrected gyro
still go to G2, preserving Stage 9's input contract. Fusion additionally applies
the existing scalar acceleration magnitude offset. No calibration estimator,
stationary detector, gate, normaliser, network, or model is duplicated.
`PositionFusion.push_imu` also accepts already-calibrated samples directly.
Do not calibrate gyro data twice.

The existing pipeline has **no magnetometer calibration/quality output**.
The platform must supply calibrated µT readings, explicit magnetic trust, and
local declination; the default is untrusted. The existing G2 reliability verdict
cannot certify the magnetometer. The adapter requires explicit
`common_frame_verified=True`: accelerometer, gyro, and magnetometer must refer
to the same right-handed body frame. The recorded IO-VNBD loader/alignment
notes describe different accelerometer/gyro frames; those raw channels must
not be asserted to meet this contract without a verified transform. No such
transform or magnetic calibration was invented for the recorded dataset.

All timestamps are positive UTC seconds in one clock domain. The caller must
convert hardware monotonic timestamps upstream, deliver nondecreasing events,
and tick the engine while sensors are silent. IMU duplicates/backward times
raise without changing filter state. GNSS is at most one second old, has positive
accuracy, valid coordinates and source GNSS; duplicate, future and stale fixes
are rejected with diagnostics. Accuracy above 50 m is rejected; 15–50 m can
update position weakly but cannot initialise an anchor or refresh trust age.
Trustworthy accuracy (≤15 m) is necessary but not sufficient after startup:
the innovation must also pass the gate.

## Fusion and orientation method

A spherical local ENU frame is anchored at the first trustworthy GNSS fix.
There are no default or fallback coordinates. The frame is limited to 100 km
from the anchor and latitude ±85°. Antimeridian differences are wrapped.
No map matching feeds back into the estimator.

The Kalman state is `[east, north, velocity_east, velocity_north, bias_east,
bias_north]`. For accepted IMU:

- `p_next = p + v*dt + 0.5*(a_horizontal - bias)*dt²`
- `v_next = v + (a_horizontal - bias)*dt`
- Bias follows a random walk.

Rejected/absent IMU produces constant-velocity coasting with larger process
noise, not a claim of stationary motion. G2 `RELIABLE`, recent quality timestamp,
valid calibration, common frame, valid finite sensor values and absence of
upstream dropped/gap/reset flags are required for inertial integration.
Degraded/unreliable/invalid G2 measurements are rejected conservatively; the
model's vehicle-speed prediction is not treated as a walking-speed measurement.

Attitude is a body-to-ENU rotation matrix. Initial tilt and magnetic north use
specific force and calibrated magnetometer, with declination applied. Gyro
rotation propagates attitude. A complementary magnetic yaw correction uses
that attitude for tilt compensation. Accelerometer tilt correction is enabled
only when recent accepted GNSS indicates standstill; applying it during driving
would confuse translational acceleration with gravity. Gyro-only heading can
continue after magnetic trust is lost, with increasing heading uncertainty.
A >0.5 s sample gap invalidates attitude; it must be initialised again from
trusted measurements. Initialisation during acceleration is a known weakness.
Body-x heading is distinct from course of travel. The map fix's `heading_deg`
is derived from velocity only when velocity exceeds its uncertainty threshold;
body heading and heading sigma are separate metadata.

GNSS position is updated with covariance weighting and a Mahalanobis innovation
cut of 13.82 (the two-dimensional 99.9% Gaussian threshold). Joseph-form
covariance updates preserve positive semidefiniteness. Speed/bearing form an EN
velocity observation, using conservative assumed errors because the existing
fix type has no speed or bearing accuracy fields. Speed without bearing can
constrain an existing velocity direction; it cannot invent one. GNSS standstill
can constrain zero velocity. Position and velocity observations are separately
gated. Fresh fixes delayed by ≤1 s are transported with predicted velocity and
additional age variance, an approximation rather than an out-of-sequence smoother.

Recovery performs this same gated update. Position correction distance is
exposed in the output and event history, and the bias state/covariance survives.
There is no silent snap to a coordinate, zero-error reset, or automatic reuse
of a rejected recovery fix. The local coordinate origin stays fixed.

## Uncertainty and states

Covariance propagates through the position/velocity/bias transition. Acceleration
spectral standard deviation is 0.8 in accepted propagation and 4.0 while coasting;
bias random-walk spectral variance is 0.0025. These are engineering settings,
not parameters fitted to a navigation ground-truth dataset. GNSS accuracy is
used conservatively as each horizontal axis's standard deviation (although the
Stage-11 interface describes a horizontal radius), with a 1 m floor.

An additional nondecreasing outage variance per axis is:

`max(previous_floor, (0.03*age²)² + (speed*age*min(1, heading_sigma_rad))²)`.

This supplements covariance for persistent acceleration and heading errors.
It is cleared only on a trustworthy accepted GNSS update, where covariance is
also measurement-updated; the correction remains explicit. Exported covariance
is `C = P_position + I*floor`. Map `accuracy_m = sqrt(trace(C))` and
`radius95_m = sqrt(5.991*lambda_max(C))`. The latter is a conservative Gaussian
ellipse-enclosing radius **conditional on model assumptions**, not a certified
95% bound in arbitrary conditions. Bias/magnetic faults outside those assumptions
can exceed it. Position NEES and empirical coverage are measured in the report;
the observed bounds are substantially conservative, not statistically calibrated.

| State | Meaning |
|---|---|
| `GNSS` | Trustworthy GNSS age ≤2 s; no currently accepted inertial contribution. |
| `FUSED` | Trustworthy GNSS age ≤2 s plus recent accepted inertial propagation. |
| `DEAD_RECKONING` | GNSS older than 2 s, good IMU, age ≤30 s and radius95 ≤200 m. |
| `DEGRADED` | Anchored estimate remains, but IMU, outage duration or uncertainty exceeds DR limits. |
| `UNAVAILABLE` | No anchor, outage >120 s, radius95 >2 km, local-frame exit, or implausible speed. Live fix is absent. |

The state is the current solution's status; reasons separately describe rejected
inputs. `GNSS` can include up to two seconds of prediction. Filtered positions
always use fused or DR provenance, never the raw-receiver source. The map adapter
preserves accepted raw GNSS separately. Consumers must use `adapter.current()`
for current state: Stage 11 retains historical fixes and does not interpret the
new state enum. `publish()` returns map acceptance/rejection, which must be
handled; a map rejection does not silently overwrite history.

## Verification and measured behavior

Run from repository root:

```bash
.venv/bin/python -m scripts.stage12_position_fusion
.venv/bin/python scripts/test_map_core.py --json results/stage12/map_regression.json
```

Tests include no-position startup, actual existing gate/stream integration,
calibration reuse, map publication, exact required transitions, tilted phone,
gyro-only heading, declination, GNSS missing fields, stale/future/duplicate
GNSS, innovation rejection, poor-accuracy down-weighting, nonfinite/invalid
IMU, stale quality, timestamp gaps, long-outage recovery, visible corrections,
covariance PSD/growth, longitude wrapping, local-frame limits, frozen-release
checksums, and map-source hashes.

Seven scenarios run with ten fixed seeds (2026–2035), 100 s each. Test coordinates
are explicitly simulated ground truth, never production fallback coordinates.
GNSS per-axis noise is 3 m (15 m in the noisy interval); that scenario also injects
a 300 m two-axis outlier advertised as nominal accuracy. IMU has residual bias
and white noise, magnetometer noise, and changing heading. Walking is 1.4 m/s;
driving speed is `12 + 3*sin(t/12)` m/s. Outage cases withhold GNSS from 25 s to
55 s. Invalid-sensor quality spans 30–50 s; the gap spans 30–35 s. IMU quality is
explicit test input for these trajectories, not a fabricated assertion about
real G2 behavior. A separate composition test exercises the real existing
preprocessor and reliability gate using a deterministic inference fixture.

No-error or zero-drift assumptions are made. Recovery metrics include first-fix
and five-second errors. CSV traces contain time, error, radius, heading error,
NEES, state and correction distance. Simulation criteria check ≥90% empirical
coverage, heading RMSE <10° and five-second recovery error <15 m for each seed;
these broad checks verify behavior and do not define a product accuracy claim.

## Limitations

- No hardware GNSS/IMU recording with verified common frames, magnetic calibration
  and independent surveyed position/heading truth was available for end-to-end
  validation. IO-VNBD's separate frame convention prevents an honest shortcut.
- Walking simulation is smooth translation, not validation of gait, handheld
  rotations, step detection, or pedestrian navigation. No stride model is used.
- Roll/pitch gyro drift, sustained acceleration at initialisation, magnetic
  disturbance, body-frame mistakes and correlated GNSS errors can produce larger
  errors than these simulations. A trusted magnetometer flag is an upstream
  obligation, not a magnetometer fault detector implemented here.
- Acceleration calibration is scalar; per-axis residual bias is only partially
  observable. The bias filter and covariance floor are not a full coupled
  inertial error-state filter with attitude/position cross-covariance.
- The existing G2 gate is vehicle-domain quality evidence, not an all-purpose
  inertial-health certificate. No navigation accuracy claim follows from it.
- Conservative uncertainty makes long DR estimates visibly degraded even where
  simulation errors are small. Field calibration is still required.
- Delayed-fix handling is approximate; no buffered repropagation, altitude fusion,
  geoid model, automatic frame rebasing, or automatic recovery from persistent
  innovation rejection is implemented.

## Files added

- `fusion/engine.py`: sensor/fusion contracts, attitude, Kalman filter, uncertainty,
  states, event handling and diagnostics.
- `fusion/adapter.py`: existing calibration and Stage-11 location adapters.
- `fusion/pipeline.py`: complete composition with existing inference pipeline.
- `fusion/__init__.py`: package exports.
- `scripts/test_position_fusion.py`: behavioral and integration tests plus truth simulation.
- `scripts/stage12_position_fusion.py`: offline verification, measurements and report generation.
- `docs/STAGE12_POSITION_FUSION.md`: architecture, contracts and limitations.
- `results/stage12/`: reports, per-seed metrics, representative traces, test logs,
  Stage-11 regression results and baseline hashes.

No pre-existing source file, model, release artifact, calibration, map core or
Stage-11 dataset was edited. Work stops at Stage 12.
