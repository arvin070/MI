# Smartphone Vehicle Dead-Reckoning — Model Development Pipeline

A lightweight causal temporal neural network that turns a smartphone's IMU into a
**learned virtual motion sensor** for GNSS-degraded and GNSS-denied driving. The
model estimates vehicle forward speed with calibrated uncertainty, a
phone-to-vehicle attitude correction, the vehicle's motion state, and a dynamic
smartphone-reliability score that a downstream ESKF/InEKF can use to scale its
measurement covariance.

This repository is **model development only**. There is no Android app, no map
integration, no navigation filter, no backend and no LLM component. The
deliverable is the trained model, the evidence for it, and an ONNX artefact ready
to be consumed by a filter.

---

## What the model does

```
6-axis IMU window (causal, no future samples)
        ↓  robust normalisation (train-split statistics)
        ↓  causal Conv1d stem  →  dilated causal residual blocks
        ↓  GRU  →  shared temporal embedding
        ↓
   ┌────┴─────┬──────────┬──────────┬───────────┬──────────┐
 speed   log-variance  attitude   motion    reliability  (bias)
  μ_v      log σ²_v    Δrotvec    8 classes   C_phone      Δb
```

```c
struct ModelOutput {          // scripts/export_onnx.py emits exactly this order
    float speed_mps;          // μ_v,  forward speed
    float speed_sigma;        // σ_v,  heteroscedastic, calibration-checked
    float attitude_correction[3];   // rotation vector (roll, pitch, yaw) in the
                                    // vehicle frame, radians
    float motion_probabilities[8];  // stationary, normal_driving, acceleration,
                                    // braking, turning, rough_road,
                                    // pothole_bump, phone_movement
    float phone_reliability;        // C_phone in [0,1]
    float alignment_confidence;     // C_align in [0,1]
};
```

The reliability output is designed to be consumed as a covariance scale:

```
R_eff = R_ai * (1 + λ (1 - C_phone)^p)
```

strictly positive and monotonically decreasing in `C_phone`, so a filter can only
become *more* conservative when the phone is untrustworthy. `λ` is **fitted** to
the measured error ratio between reliability bins rather than being left as a
free knob (`models/reliability.py`).

---

## Findings that shaped the design

These came out of Phase 1 and are documented with evidence in
[`docs/PHASE1_DATASET_REPORT.md`](docs/PHASE1_DATASET_REPORT.md).

1. **The device uptime counter resets mid-file.** The logging app restarts inside
   a single trip. Wall-clock `DATE` is the only safe time base.
2. **The accelerometer and gyroscope are not in a common body frame.** Their
   respective "vertical" axes disagree by ~43° on the median trip, so a single
   `R_phone_to_vehicle` applied to both vectors is invalid on this data. The two
   triads are aligned independently and their disagreement becomes a feature.
3. **The fused ORIENTATION channel does not track the vehicle** (its yaw
   derivative correlates ≈ −0.01 with CAN yaw rate), so alignment is estimated
   from raw accelerometer and gyroscope only.
4. **The mount is compliant** — only ~11% of the vehicle's longitudinal
   acceleration reaches the handset on the median segment. Speed cannot be
   obtained by integrating acceleration; it is learned, largely from vibration
   and dynamics cues.
5. **"Synchronised" is only partly true.** A residual offset survives, it differs
   between recording sessions *within* one trip, and on some spans the phone is
   decoupled from the vehicle entirely. Per-span lag correction plus a coupling
   gate are mandatory; 6.5 h of the 30 h corpus is rejected as decoupled.
6. **97% of the alignment error is heading**, not tilt (yaw residual ~58°, tilt
   ~1.8°). That is what gives the attitude head a well-posed job.

---

## Repository layout

```
data/
  io_vnbd_loader.py     trip discovery, latin-1 CSVs, canonical SI schema
  synchronization.py    gap segmentation, per-span lag, phone↔vehicle coupling QC
  alignment.py          causal + batch phone-to-vehicle frame, C_align, mount change
  preprocessing.py      stationary detection, bias calibration, causal features, scaling
  labels.py             speed / motion / attitude / reliability targets
  corruption.py         sensor degradation primitives (augmentation + stress tests)
  windowing.py          causal window index and slicing
  splits.py             trip-level split protocols
  dataset.py            prepared-dataset loading, augmented torch views
models/
  blocks.py             causal conv, residual block, causal instance norm
  mlp_baseline.py cnn_speed.py gru_speed.py tcn.py transformer_baseline.py
  cnn_gru_multitask.py  the proposed shared-encoder model
  heads.py              speed / uncertainty / attitude / motion / reliability / bias
  reliability.py        covariance mapping and isotonic recalibration
training/
  losses.py trainer.py callbacks.py
evaluation/
  speed_metrics.py attitude_metrics.py motion_metrics.py
  uncertainty_metrics.py reliability_metrics.py robustness_tests.py
maps/
  extents.py            route corridor -> map tiles (routes are lines, not areas)
  osm_source.py         Overpass client with tile caching and backoff
  road_network.py       OSM ways -> indexed segment arrays + query API
  spatial_index.py      uniform grid index over road segments
  organic_maps.py       Organic Maps region resolution and .mwm locations
configs/    data.yaml  baseline.yaml  multitask.yaml  maps.yaml
scripts/    inspect_dataset.py prepare_data.py prepare_maps.py train.py
            run_experiments.py evaluate.py run_evaluations.py export_onnx.py
            make_report.py run_checks.py
docs/       PHASE1_DATASET_REPORT.md  METHOD.md  MODEL_CARD.md  RESULTS.md
```

`data/splits.py`, `data/dataset.py`, `data/corruption.py`, `models/blocks.py`,
`scripts/run_experiments.py` and `scripts/make_report.py` are additions to the
originally sketched layout; each exists because the alternative was duplicating
logic across scripts.

---

## Reproducing

### 1. Environment

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install numpy pandas scipy scikit-learn matplotlib onnx onnxruntime \
    onnxconverter-common tqdm pyarrow pyyaml
```

### 2. Data

IO-VNBD is stored with Git-LFS. Without `git-lfs` installed, fetch the archive
through the media endpoint:

```bash
mkdir -p raw && curl -sSL -o raw/sync.zip "https://media.githubusercontent.com/media/onyekpeu/IO-VNBD/master/Synchronised%20V%20abd%20S%20datasets.zip"
```

```bash
cd raw && python -c "import zipfile; zipfile.ZipFile('sync.zip').extractall('.')" && cd ..
```

### 3. Pipeline

```bash
.venv/bin/python scripts/inspect_dataset.py --root raw
```

```bash
.venv/bin/python scripts/prepare_data.py --config configs/data.yaml
```

```bash
.venv/bin/python scripts/run_experiments.py --matrix all --jobs 4
```

```bash
.venv/bin/python scripts/evaluate.py --run checkpoints/A7_full --stress --plots
```

```bash
.venv/bin/python scripts/export_onnx.py --run checkpoints/A7_full --benchmark
```

```bash
.venv/bin/python scripts/make_report.py
```

Every run writes `checkpoints/<tag>/` with `best.pt`, `last.pt`, `config.json`,
`normaliser.json` and `metrics.jsonl` — enough to rebuild the model and its exact
input transform without reading any script.

---

## Offline map resource

`maps/` builds a queryable road network covering the routes the model trains on.
It is a **map-data pipeline**, not a navigation app: the brief excludes app
integration, and this stays on the data side.

```bash
.venv/bin/python scripts/prepare_maps.py --config configs/maps.yaml
```

```python
from maps import RoadNetwork
net = RoadNetwork.load("datasets/maps/road_network.npz")
net.nearest(lat, lon, radius_m=60)   # candidate segments, closest first
net.heading_at(lat, lon)             # bearing of the closest road, degrees
net.snap(lats, lons)                 # per-point snap along a trajectory
```

Design points worth knowing:

- **Routes are corridors, not areas.** The corpus spans a 21,579 km² bounding
  box but the vehicle only occupies a thin ribbon inside it. Only the tiles the
  GNSS track actually enters are fetched — 79 tiles, 33% of the box — each grown
  by a 400 m margin so a road running alongside a tile edge is still available.
- **`service` roads are excluded.** Driveways and car-park aisles are more than
  half of every urban tile by count and a road vehicle almost never needs them
  for matching.
- **Tiles are cached on disk**, so a rerun is free and an interrupted run
  resumes. Overpass is a free shared service; re-downloading it is rude.
- **`snap` is deliberately memoryless.** It reports what is nearby, which is the
  honest primitive for a downstream matcher to build on. The hard part of map
  matching is temporal consistency across a whole track, and calling per-point
  snapping "map matching" would overstate what this provides.

### Relationship to Organic Maps

Organic Maps renders and routes from `.mwm` files that its `generator_tool`
compiles from OpenStreetMap. `.mwm` is a private binary format read by the app's
own C++ code, so a Python pipeline cannot query it and there is no value in
pretending otherwise. This package therefore works from the **same upstream
data** — OSM — and `maps/organic_maps.py` resolves which Organic Maps regions
cover the routes, with their sizes and download mirrors, so a deployment that
embeds Organic Maps knows exactly which map files to ship and a reviewer can
check that the network used for evaluation describes the same ground.

Regions are resolved from the **route**, not from its bounding box: sampling the
box returned six regions totalling 945 MB, four of which the vehicle never
enters; sampling the track returns the four it does, totalling 633 MB.

---

## Method notes

**Causality is enforced, not assumed.** Convolutions pad on the left only; the
GRU is unidirectional; the Transformer carries an explicit causal mask. Both the
models and the causal alignment estimator are checked by a *prefix-invariance
test*: truncating the input stream must leave every earlier output bit-identical.
Two real bugs were caught this way — an eigenvector track anchored to the last
sample, and a power-iteration seed that read 20 s ahead during warm-up.

**Splitting is at trip level, never at row level**, and balanced by *duration*
rather than trip count: IO-VNBD trip lengths span three orders of magnitude, and
counting trips put 39% of all windows into a nominally 15% test set.

**Labels come from the CAN bus**, never from finite-differenced GNSS position.
The CAN speed is cross-validated against four wheel-speed sensors to a few cm/s;
samples where they disagree are masked out. Motion classes are *rule-based* and
documented as such — the dataset carries no manual motion annotation, so the
rules define the task rather than approximating a human label.

**Augmentation and stress tests share one implementation.** Corruption is applied
to the raw six axes and every derived channel is recomputed from the corrupted
stream, so no window ever mixes a corrupted raw channel with a clean statistic of
that same channel. Reliability targets move with the corruption; speed targets do
not, which is precisely the invariance being probed.

**Uncertainty is evaluated, not just emitted.** Calibration (E[z²], coverage,
ECE), sharpness and discrimination (ρ between σ and realised error) are reported
against a constant-σ reference that is calibrated by construction and carries no
information — the bar a heteroscedastic head has to clear.

---

## Honest limitations

- **No unseen-device test is possible.** IO-VNBD contains one handset. Device
  generalisation is a *simulated* sensitivity study over published MEMS error
  characteristics, and is labelled as such everywhere it appears.
- **Driver and vehicle are perfectly confounded** — each driver recorded with one
  car — so a held-out-driver result is simultaneously a held-out-vehicle result
  and cannot be attributed to either factor alone.
- **No cross-domain (Indian road) evaluation is run**, because no such dataset is
  present. The loader and split machinery are written so one can be added without
  touching the model or evaluation code.
- **Motion labels are heuristic**, so classification metrics measure agreement
  with documented rules, not with human judgement.
- **The `phone_movement` class on clean data is unverified** — the handset barely
  moves in this corpus. Detection is therefore scored against *injected* events,
  where ground truth is exact.
- **Only the smartphone half of IO-VNBD's 58 h is usable here**, because the
  synchronised subset is what carries vehicle ground truth; after coupling QC
  that leaves 22.9 h.

## Source

Onyekpe et al., *IO-VNBD: Inertial and Odometry Benchmark Dataset for Ground
Vehicle Positioning* — https://github.com/onyekpeu/IO-VNBD
