# Method

How each stage works and why it is built the way it is. Numbers quoted here come
from [`PHASE1_DATASET_REPORT.md`](PHASE1_DATASET_REPORT.md) and
[`RESULTS.md`](RESULTS.md).

---

## 1. Loading (`data/io_vnbd_loader.py`)

IO-VNBD ships two CSV families per trip — `S-*.csv` (smartphone: GNSS,
accelerometer, gravity, gyroscope, magnetometer, fused orientation) and
`V-*.csv` (vehicle logger: wheel speeds, indicated speed, yaw rate, steering,
brake, gear, …), both nominally 10 Hz.

The files are `latin-1` encoded, carry a leading space on every header after the
first, write timestamps as `YYYY-MM-DD HH:MM:SS:mmm` (a colon, not a dot, before
the milliseconds) and store the satellite count as the string `used / visible`.
Headers are matched by an ordered fuzzy matcher rather than by position, so a
column-order change in a future release is caught as a missing-field warning
instead of silently mislabelling data.

**Time base.** `TIME SINCE START (ms)` is the device uptime counter and it
*resets mid-file* when the logging app restarts — trip `M` jumps from 4,426,727
back to 10 at row 44,225. Wall-clock `DATE` is continuous across that boundary
and is used instead; the uptime counter is kept only as a cross-check, and a
disagreement raises a warning.

## 2. Segmentation, lag and coupling QC (`data/synchronization.py`)

The archive is labelled "synchronised". An inertial cross-check shows that is
only partly true, so three things happen before any window is cut.

**Gap segmentation.** Any sample interval above 1.5× nominal ends a span.
Windows never straddle a gap, because the samples either side are not `dt` apart
and a causal model would silently see a jump.

**Per-span lag.** The residual phone/vehicle offset is estimated by FFT
cross-correlation between a mount-agnostic gyro yaw proxy (the principal
component of the gyroscope, since a road vehicle's angular motion is dominated
by yaw) and the CAN yaw rate. Crucially the lag is estimated **per span, not per
trip**: a gap usually means the app restarted, and the offset can differ across
restarts. On trip `M` that lifts all three spans from mixed quality to *good*
(yaw coupling 0.91 / 0.99 / 0.98); on `S4` the first span goes from a yaw
coupling of 0.005 to 0.932.

**Coupling QC.** Three orientation-agnostic statistics decide whether the phone
is really observing *this* vehicle:

| statistic | what it measures | why it is needed |
|---|---|---|
| yaw coupling | correlation between the best linear combination of the three gyro axes and CAN yaw rate | orientation-agnostic, so a low value means decoupling, not an odd mount |
| speed coupling | rank correlation between windowed accelerometer-magnitude variability and CAN speed | survives a loose mount, where yaw coupling degrades |
| mount gain | fraction of the vehicle's longitudinal acceleration reaching the handset | predicts how hard speed estimation will be |

Spans in which the vehicle never moves cannot produce either correlation, so they
are graded `stationary` rather than rejected — their speed label of zero is
trivially correct and they are the natural source of stationary examples. Of 30 h
of raw recording, **22.9 h survive** (10.3 h *good*, 12.0 h *marginal*, 0.7 h
*stationary*); 6.5 h are discarded as decoupled.

## 3. Phone-to-vehicle frame (`data/alignment.py`)

Write the vehicle frame as right-handed `(forward, left, up)`.

- `up` is the direction of the long-run mean specific force: over minutes of
  driving the vehicle's own acceleration averages out and only gravity remains.
- The vehicle's vertical axis **in the gyroscope's frame** is the principal axis
  of the gyro covariance, tracked by a damped power iteration rather than a
  per-sample eigendecomposition. Taking `eigh` independently at each sample gives
  an eigenvector whose sign — and, when the top two eigenvalues are close, whose
  identity — jumps around; chaining those signs locks in whatever the first noisy
  samples suggested. Power iteration inherits the sign from the previous estimate
  instead of re-deriving it.
- Cornering supplies the remaining degree of freedom. The lateral specific force
  obeys `a_left = v · ω_up` with `v ≥ 0`, so regressing horizontal specific force
  on the vertical angular rate recovers `left` up to a sign, and
  `forward = left × up` closes the triad.
- The forward/backward sign is fixed by correlating the candidate longitudinal
  axis with the **time derivative of vibration energy**, which rises with road
  speed and is therefore a label-free proxy for longitudinal acceleration. The
  more obvious braking-skew heuristic gets the sign right only 46% of the time on
  this corpus — chance — because the compliant mount attenuates longitudinal
  acceleration to ~10–30%. The vibration cue reaches **79%**. The decision is
  latched per mount epoch and reopened when a mount change is detected, mirroring
  how a deployment would calibrate once and hold.

**Two frames, not one.** On IO-VNBD the accelerometer's gravity direction and the
gyroscope's yaw axis are ~43° apart on the median trip. The most likely cause is
that the logging app reports accelerometer and gravity already rotated into a
levelled frame while leaving the gyroscope in the raw device frame. Either way,
`a_vehicle = R a_phone` and `ω_vehicle = R ω_phone` with one shared `R` is
**invalid on this data**, so the two triads are estimated independently and their
disagreement is exposed to the reliability head as a feature.

**Alignment confidence** multiplies five factors, all causal: warm-up progress,
yaw-rate excitation (the lateral axis is unidentifiable on a perfectly straight
road), gravity stability, the eigenvalue gap of the gyro covariance, and how far
the vertical-axis estimate has moved over the last 30 s. The last term matters:
the causal tracker needs time to settle, and until it has, the alignment is not
trustworthy however steady the gravity vector looks.

**Causality is enforced, not assumed.** Every statistic is an
exponentially-weighted or expanding function of past samples, and
`scripts/run_checks.py` verifies it by *prefix invariance* — truncating the input
must leave every earlier output bit-identical. That test caught two real bugs: an
eigenvector track anchored to the final sample, and a power-iteration seed that
read 20 s ahead during warm-up.

## 4. Preprocessing (`data/preprocessing.py`)

Stationary detection (low accelerometer variability and low angular rate) locates
a calibration run in the **first 120 s** of each span; the gyroscope reads its own
bias directly when at rest. The accelerometer's per-axis bias is not separable
from gravity without rotating the device, so only the magnitude offset is
estimated. Calibration is deliberately restricted to the opening of a span so it
is a genuine start-up estimate and not something that has seen the data it will
later correct.

Causal features are cheap statistics a phone can maintain in constant memory:
vibration energy (which scales with road speed), low-frequency magnitudes, jerk
and the rate of change of vibration.

**No resampling is performed.** Both loggers are already uniform at 10 Hz (median
interval 0.1000 s, jitter IQR well under a millisecond), so there is nothing to
regularise. Interpolating onto a finer grid would manufacture samples that carry
no information the sensor produced — the model would see a 20 Hz stream with 10 Hz
of content and could easily learn features of the interpolator. Gaps are handled
by *cutting* the recording, never by filling it. Duplicate and non-monotonic
timestamps are likewise treated as span boundaries rather than repaired; Phase 1
found none in this corpus, but the guard costs nothing and a future dataset may
need it.

**Normalisation** uses median and a scaled IQR, with a guard that turned out to
matter more than anything else in this stage. `dt_norm` is exactly 1.0 except on
the rare dropped sample, so its IQR is zero; dividing by a small absolute floor
turned a single dropout into a feature of order 1e6 and drove the input condition
number to 1e28. Closed-form ridge regression absorbs that — which is why a linear
probe looked fine — but gradient descent does not. The scale now falls back to the
standard deviation for degenerate channels and the transform clips at ±20 σ.
Fixing it moved every architecture's first-epoch validation RMSE from ~8.8 to
~4.3 m/s.

## 5. Labels (`data/labels.py`)

**Speed** is the CAN `Indicated Vehicle Speed`. It is present on essentially every
row and agrees with a one-parameter model of the four wheel-speed sensors to a
few cm/s. Samples where the two disagree by more than 1.5 m/s — wheel spin,
lock-up, a dropped CAN frame — are masked out. No finite-differenced GNSS position
is used anywhere.

**Motion classes** are rule-based and documented as such: the dataset carries no
manual motion annotation, so the rules *define* the task rather than approximate a
human label. Priority order, highest first: `phone_movement` (the reading cannot
be trusted at all), `pothole_bump`, `stationary`, `turning`, `braking`,
`acceleration`, `rough_road`, `normal_driving`. Turning outranks the longitudinal
classes because a filter needs the heading cue more urgently; braking outranks
acceleration because brake state is directly observed on the CAN bus while
acceleration is inferred from a threshold.

**Attitude correction** is the rotation taking the causal estimate to a
non-causal, CAN-sign-corrected reference over the whole span, expressed as a
rotation vector in the vehicle frame. On this corpus **97% of that residual is
heading**: yaw ~58° median, tilt ~1.8°. Gravity nails roll and pitch; the in-plane
angle is the hard part, and that is exactly what gives this head a well-posed job.

**Reliability** has no annotation in IO-VNBD, so `C_phone` is built from the six
factors that *cause* a smartphone motion estimate to go wrong — sensor noise and
saturation, sampling regularity, true alignment error, mount transmission, handset
motion, and a per-device baseline — combined by a weighted geometric mean so the
score reaches 1 only when every factor is healthy and one bad factor cannot be
averaged away by five good ones. `C_align` uses the *true* alignment error rather
than the estimator's own optimism, which is what makes this supervision rather
than a restatement of the input.

## 6. Windows and splits (`data/windowing.py`, `data/splits.py`)

A window ending at `t` contains `X[t-W+1 … t]` and every target is read at `t`.
Windows are stored as *indices* into one concatenated per-sample array rather than
materialised, which is ~30× cheaper in memory and makes the window-length sweep
free.

Splitting is at **trip** level, never at row level — windows overlap, so a random
row split leaks a window's own neighbourhood into the test set. Within a group,
trips are balanced by **duration** rather than count: IO-VNBD trip lengths span
three orders of magnitude, and counting trips put 39% of all windows into a
nominally 15% test set.

**Driver and vehicle are perfectly confounded** — each driver recorded with
exactly one car — so a held-out-driver result is simultaneously a held-out-vehicle
result. There is one handset in the corpus, so no held-out-device protocol exists.

## 7. Model (`models/`)

A causal Conv1d stem compresses the 10 Hz stream into short-range motion
primitives; dilated causal residual blocks widen the receptive field; a
unidirectional GRU carries the slow state those primitives modulate. Every head
reads the same embedding, so the multi-task model costs barely more than the
single-task one and the ablation isolates each head's *contribution* rather than
its parameter budget.

Choices that are not cosmetic:

- **Left-only padding.** `nn.Conv1d(padding=k//2)` pads both sides, letting output
  `t` see input `t + k//2`; that both leaks and makes a streaming implementation
  disagree with the batched one.
- **GroupNorm, not BatchNorm.** Inference runs at batch size 1, where BatchNorm
  either needs running statistics that drift from the training distribution or
  degenerates outright.
- **Softplus on speed, initialised at the dataset prior.** Softplus saturates
  towards zero on the left, where its gradient vanishes too, so a head starting
  there can lock onto a constant zero and never recover — which is exactly what
  the MLP baseline did before the fix, sitting at a training RMSE of `sqrt(E[v²])`
  for every epoch.
- **Rotation vector, not quaternion, for attitude.** Three numbers, no
  normalisation constraint, and the loss is applied on SO(3) so Euler
  discontinuities never enter.

## 8. Losses (`training/losses.py`)

Speed uses a Gaussian NLL in log-variance form. Plain NLL has a well-known failure
mode — the cheapest way to reduce it on a hard sample is to inflate the variance
and stop fitting the mean — so each sample's gradient is rescaled by a detached
`σ^(2β)` (β-NLL, Seitzer et al. 2022), recovering MSE-like mean fitting at β = 1
and pure NLL at β = 0; β = 0.5 is the default. An initial warm-up trains plain MSE
so `μ` is sane before the variance term is allowed to act.

Attitude is compared on SO(3) by chordal distance `‖R_pred − R_gt‖²_F`, which is
smooth everywhere, unlike the geodesic whose `arccos` has unbounded gradient at 0
and π. Motion uses inverse-frequency class weights with a cap, because the pothole
class is two orders of magnitude rarer than cruising. Reliability is trained on
both the aggregate and its five parts, so the head stays diagnosable.

## 9. Augmentation and stress testing (`data/corruption.py`)

One implementation serves both. Corruption acts on the **raw six axes**, and every
derived channel is recomputed from the corrupted stream over a left context —
never on the window alone, because the derived features are exponentially weighted
with time constants longer than the window. A window must never mix a corrupted
raw channel with a clean statistic of that same channel; that would leak an
uncorrupted view of the signal and make robustness look better than it is.

Targets move with the corruption only where physics says they should. Speed does
not change — degrading the handset does not slow the car, and that is precisely
the invariance being probed. Motion becomes `phone_movement` wherever a handling
event was injected. The attitude correction is **invariant to a static remount**:
rotating both triads by `R` maps the reference to `R_ref Rᵀ` and the equivariant
causal estimate to `R_on Rᵀ`, leaving the residual unchanged. Reliability is scaled
by the sub-score factors the corruption reports.

## 10. Evaluation (`evaluation/`)

Pooled speed error is close to meaningless here — the distribution is bimodal
(urban crawl and motorway cruise) — so every table is also stratified by speed band
and by motion state.

Uncertainty is *evaluated*, not merely emitted. Calibration is measured on the
standardised residual (`E[z²] = 1` when calibrated) and by empirical coverage at
nominal levels; sharpness is reported alongside so calibration cannot be bought
with useless width; and discrimination is measured by the rank correlation between
σ and realised error. All of it is compared against a **constant-σ reference set
to the global RMSE**, which is calibrated by construction and carries no
information — the bar a heteroscedastic head must clear.

Reliability is judged by whether it *orders* error, not by whether it reproduces
its own training proxy: speed RMSE per `C_phone` bin, a rank correlation, and a
filter-consistency check that the reliability-inflated variance actually explains
the realised squared error.
