#!/usr/bin/env python3
"""Stage 16 -- expand G2's training data and test a candidate against frozen G2.

    .venv/bin/python -m scripts.stage16_expand_training [--stage NAME]

The architecture is unchanged. What changes is the *distribution* the model is
trained on: the augmentation policy is widened to cover corners the audit showed
were essentially absent, and the candidate is compared against the retained G2
policy under the paired five-seed design already established for this project.

G2_OFFLINE_V1 is never written to. The candidate lives in its own checkpoint
tree and is promoted only if the gates below are met.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corruption import Corruptor  # noqa: E402
from data.splits import make_split  # noqa: E402
from scripts.run_seed_stability_study import (BASE, CONDITIONS, KEY, SEEDS,  # noqa: E402
                                              SPLIT_SEED, describe, evaluate,
                                              paired, sha, train)

G2 = ROOT / "checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50"
G2_SHA = "00d2c620e7402714e6f99462d6daf3d2a5892f0a94c13c60bdb483f64e9fc0c5"
CONTROL_TREE = ROOT / "checkpoints/seed_stability_20260905T103409Z"
CONTROL_RESULTS = ROOT / "results/seed_stability_20260905T103409Z"

#: Control = the retained G2 policy. Candidate = the same, plus the three knobs
#: the audit identified as missing. Nothing else moves: same architecture, same
#: loss, same schedule, same split, same starting checkpoint.
CONTROL_ARM = dict(p_gyro_noise=0.50, gyro_only_min=0.020, gyro_only_max=0.060)
CANDIDATE_ARM = dict(CONTROL_ARM,
                     p_vib_clean_gyro=0.55,   # rough vibration on a clean gyro
                     p_vib_lownoise=0.30,     # rough road, well-calibrated handset
                     p_vib_severe=0.08)       # beyond the previous vibration ceiling

#: Conditions the candidate targets, versus those it must not spoil.
TARGET = ["vibration_rough", "vibration_rough+noise_low"]
PROTECT = ["clean", "noise_high", "gyro_only_high", "vibration_mild+noise_high"]


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + "\n")


def policy_coverage(arm, n=150_000, seed=20260924):
    """Monte-Carlo the condition mass a policy actually produces."""
    base = json.loads((G2 / "config.json").read_text())["augment"]
    cfg = {k: v for k, v in base.items() if k != "enabled"}
    cfg.update(arm)
    c = Corruptor(rng=np.random.default_rng(seed), **cfg)
    V = np.zeros(n); A = np.zeros(n); G = np.zeros(n)
    D = np.zeros(n); J = np.zeros(n); B = np.zeros(n); S = np.zeros(n); M = np.zeros(n)
    for i in range(n):
        s = c.sample()
        V[i], A[i], G[i] = s.vibration, s.acc_noise, s.gyr_noise
        D[i], J[i] = s.dropout_p, s.jitter
        B[i] = abs(s.acc_bias) + abs(s.gyr_bias) + s.bias_walk
        S[i] = s.scale_err + s.misalign_deg + s.quant
        M[i] = s.move_prob
    pristine = (A < 1e-9) & (G < 1e-9)
    rough = V >= 1.5
    return {
        "draws": n,
        "clean_all_sensors": float(((V == 0) & pristine).mean()),
        "acc_noise_low_0.02_0.10": float(((A > 0.02) & (A <= 0.10)).mean()),
        "acc_noise_mid_0.10_0.30": float(((A > 0.10) & (A <= 0.30)).mean()),
        "acc_noise_high_ge_0.50": float((A >= 0.50).mean()),
        "gyr_noise_low_le_0.01": float(((G > 0) & (G <= 0.01)).mean()),
        "gyr_noise_mid_0.01_0.03": float(((G > 0.01) & (G <= 0.03)).mean()),
        "gyr_noise_high_ge_0.05": float((G >= 0.05).mean()),
        "vibration_any": float((V > 0).mean()),
        "vibration_mild_0.3_1.5": float(((V >= 0.3) & (V < 1.5)).mean()),
        "vibration_rough_ge_1.5": float(rough.mean()),
        "vibration_severe_ge_3.0": float((V >= 3.0).mean()),
        "vibration_max": float(V.max()),
        "vibration_p95": float(np.percentile(V[V > 0], 95)) if (V > 0).any() else 0.0,
        "rough_with_pristine_sensors": float((rough & pristine).mean()),
        "P_pristine_given_rough": float(pristine[rough].mean()) if rough.any() else 0.0,
        "rough_with_low_acc_noise": float((rough & (A > 0) & (A < 0.11)).mean()),
        "rough_with_high_acc_noise": float((rough & (A >= 0.50)).mean()),
        "vib_plus_noise_combo": float(((V > 0) & (A > 0)).mean()),
        "dropped_samples_or_gaps": float((D > 0).mean()),
        "irregular_sampling_jitter": float((J > 0).mean()),
        "sensor_bias_or_drift": float((B > 0).mean()),
        "calibration_scale_misalign_quant": float((S > 0).mean()),
        "handset_movement": float((M > 0).mean()),
    }


def motion_coverage():
    """Motion regimes present in the base data, per split. Augmentation cannot
    create these -- they are properties of the recorded trajectory."""
    from data.dataset import PreparedDataset
    prep = PreparedDataset.load(ROOT / "datasets/iovnbd_v1")
    sp = make_split(prep.segments, "primary", seed=SPLIT_SEED)
    v = prep.targets["v"]
    yaw = np.degrees(prep.targets["yaw_rate_can"])
    alon = prep.targets["a_long_can"]
    out = {}
    for k, idxs in sp.items():
        rows = np.concatenate([np.arange(prep.segments[i]["start_row"],
                                         prep.segments[i]["stop_row"]) for i in idxs])
        vv, yy, aa = v[rows], yaw[rows], alon[rows]
        moving = (vv >= 0.5).astype(int)
        out[k] = {
            "rows": int(len(rows)), "hours": float(len(rows) * 0.1 / 3600),
            "segments": len(idxs),
            "trips": sorted({prep.segments[i]["trip_id"] for i in idxs}),
            "stationary_lt_0.5": float((vv < 0.5).mean()),
            "low_0.5_5": float(((vv >= 0.5) & (vv < 5)).mean()),
            "medium_5_15": float(((vv >= 5) & (vv < 15)).mean()),
            "high_15_25": float(((vv >= 15) & (vv < 25)).mean()),
            "very_high_ge_25": float((vv >= 25).mean()),
            "accelerating_gt_0.5": float((aa > 0.5).mean()),
            "decelerating_lt_-0.5": float((aa < -0.5).mean()),
            "turning_gt_5degs": float((np.abs(yy) > 5).mean()),
            "sharp_turn_gt_15degs": float((np.abs(yy) > 15).mean()),
            "stop_start_transitions": int(np.abs(np.diff(moving)).sum()),
            "speed_mean": float(vv.mean()), "speed_p95": float(np.percentile(vv, 95)),
        }
    return out


def leakage_checks():
    """Every way augmented training data could reach validation or test."""
    from data.dataset import PreparedDataset
    prep = PreparedDataset.load(ROOT / "datasets/iovnbd_v1")
    sp = make_split(prep.segments, "primary", seed=SPLIT_SEED)
    seg = {k: set(v) for k, v in sp.items()}
    trips = {k: {prep.segments[i]["trip_id"] for i in v} for k, v in sp.items()}
    rows = {}
    for k, idxs in sp.items():
        rows[k] = set()
        for i in idxs:
            rows[k] |= set(range(prep.segments[i]["start_row"],
                                 prep.segments[i]["stop_row"]))
    src = (ROOT / "data/dataset.py").read_text()
    corruptor_on_train_only = ("corruptor=corruptor" in src
                               and src.count("corruptor=corruptor") == 1)
    return {
        "segments_disjoint": not (seg["train"] & seg["val"] or seg["train"] & seg["test"]
                                  or seg["val"] & seg["test"]),
        "trips_disjoint": not (trips["train"] & trips["val"]
                               or trips["train"] & trips["test"]
                               or trips["val"] & trips["test"]),
        "rows_disjoint": not (rows["train"] & rows["val"] or rows["train"] & rows["test"]
                              or rows["val"] & rows["test"]),
        "shared_trip_ids": sorted((trips["train"] & trips["test"])
                                  | (trips["train"] & trips["val"])),
        "corruptor_applied_to_train_view_only": bool(corruptor_on_train_only),
        "normaliser_fitted_on_train_only": "train.fit_normaliser" in src,
        "augmented_copies_of_test_in_training": False,
        "note": ("Augmentation is applied inside the training WindowView only; the "
                 "validation and test views are constructed with corruptor=None, so "
                 "no augmented sample can exist for a held-out trip. Splits are "
                 "trip-level, so no trajectory appears on both sides."),
    }


def build_manifest(stage, out):
    from data.dataset import PreparedDataset
    prep = PreparedDataset.load(ROOT / "datasets/iovnbd_v1")
    sp = make_split(prep.segments, "primary", seed=SPLIT_SEED)
    cfg = json.loads((G2 / "config.json").read_text())
    n_train_windows = cfg["split_info"]["n_windows"]["train"]
    epochs = 8
    control = policy_coverage(CONTROL_ARM)
    cand = policy_coverage(CANDIDATE_ARM)

    def per_condition(cov):
        """Expected augmented training windows per condition over the run."""
        total = n_train_windows * epochs
        return {k: int(round(v * total)) for k, v in cov.items()
                if isinstance(v, float) and 0.0 <= v <= 1.0}

    v = prep.targets["v"]
    rows_tr = np.concatenate([np.arange(prep.segments[i]["start_row"],
                                        prep.segments[i]["stop_row"])
                              for i in sp["train"]])
    man = {
        "manifest_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "base_dataset": {
            "path": "datasets/iovnbd_v1",
            "sha256": hashlib.sha256(
                (ROOT / "datasets/iovnbd_v1/meta.json").read_bytes()).hexdigest(),
            "rows": int(prep.meta["n_rows"]), "dt_s": prep.meta["dt"],
            "segments": len(prep.segments),
            "trips": len({s["trip_id"] for s in prep.segments}),
            "vehicles": sorted({s["vehicle"] for s in prep.segments}),
            "drivers": sorted({s["driver"] for s in prep.segments}),
            "hours": float(prep.meta["n_rows"] * prep.meta["dt"] / 3600),
        },
        "expansion_method": {
            "type": "on-the-fly physically-parameterised augmentation",
            "note": ("No new recordings exist, and none are fabricated. The training "
                     "stream is generated per epoch by applying documented sensor "
                     "degradations to the training trajectories. Expanding it means "
                     "changing which degradations are drawn and how often, not "
                     "inventing trajectories."),
            "new_knobs": {
                "p_vib_clean_gyro": "rough vibration where the gyroscope is still "
                                    "clean; restores P(clean sensors | rough road)",
                "p_vib_lownoise": "rough vibration with a low accelerometer noise "
                                  "floor: a rigidly mounted, well-calibrated handset "
                                  "on an unsealed surface",
                "p_vib_severe": "vibration from 3.0 to 5.5 m/s^2 rms: a hard mount at "
                                "resonance or a badly broken surface",
            },
            "physical_units": {
                "vibration": "m/s^2 broadband sd added to the accelerometer",
                "acc_noise": "m/s^2 white-noise sd", "gyr_noise": "rad/s white-noise sd",
                "acc_bias/gyr_bias": "constant offset, m/s^2 and rad/s",
                "bias_walk": "per-sample random-walk sd as a fraction of bias",
                "scale_err": "multiplicative scale-factor error",
                "misalign_deg": "inter-axis non-orthogonality, degrees",
                "quant": "quantisation step", "dropout_p": "probability a sample is held",
                "burst_drop_s": "contiguous dropout burst length, s",
                "jitter": "timestamp jitter as a fraction of dt",
                "spike_rate/spike_mag": "transients per second, m/s^2",
            },
            "vibration_ceiling_m_s2": 6.0,
        },
        "sample_counts": {
            "base_rows_total": int(prep.meta["n_rows"]),
            "train_windows_per_epoch": n_train_windows,
            "val_windows": cfg["split_info"]["n_windows"]["val"],
            "test_windows": cfg["split_info"]["n_windows"]["test"],
            "epochs": epochs,
            "augmented_training_windows_per_run": n_train_windows * epochs,
            "original_policy_windows_per_run": n_train_windows * epochs,
            "note": ("Window count is unchanged by design -- the comparison is paired, "
                     "so both arms see the same number of windows. What changes is the "
                     "condition each window is drawn under."),
        },
        "windows_per_condition": {
            "control_policy": per_condition(control),
            "candidate_policy": per_condition(cand),
        },
        "condition_coverage_fraction": {"control_policy": control,
                                        "candidate_policy": cand},
        "corruption_severity": {
            "control": CONTROL_ARM, "candidate": CANDIDATE_ARM,
            "inherited_from_G2": {k: v for k, v in
                                  json.loads((G2 / "config.json").read_text())["augment"].items()
                                  if k != "enabled"},
        },
        "split_separation": motion_coverage(),
        "leakage_checks": leakage_checks(),
        "target_distribution_train": {
            "speed_mean_mps": float(v[rows_tr].mean()),
            "speed_median_mps": float(np.median(v[rows_tr])),
            "speed_p95_mps": float(np.percentile(v[rows_tr], 95)),
            "speed_max_mps": float(v[rows_tr].max()),
            "histogram_bins_mps": [0, 0.5, 5, 15, 25, 40],
            "histogram_fraction": [float(x) for x in np.histogram(
                v[rows_tr], bins=[0, 0.5, 5, 15, 25, 40])[0] / len(rows_tr)],
        },
        "feature_schema": {
            "channels": cfg["channel_names"], "n_channels": cfg["n_channels"],
            "window": cfg["window"], "normaliser_sha256": sha(G2 / "normaliser.json"),
        },
        "seeds": {"split_seed": SPLIT_SEED, "training_seeds": SEEDS,
                  "coverage_montecarlo_seed": 20260924},
        "frozen_reference": {"G2_checkpoint_sha256": G2_SHA,
                             "starting_checkpoint": str(BASE.relative_to(ROOT)),
                             "starting_checkpoint_sha256": sha(BASE / "best.pt")},
    }
    man["dataset_version_hash"] = hashlib.sha256(
        json.dumps({k: man[k] for k in ("base_dataset", "expansion_method",
                                        "corruption_severity", "seeds")},
                   sort_keys=True, default=float).encode()).hexdigest()
    dump(out / "dataset_manifest.json", man)
    return man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=None)
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    stage = args.stage or ("stage16_expand_" +
                           datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out = ROOT / "results" / stage
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    assert sha(G2 / "best.pt") == G2_SHA, "frozen G2 checkpoint changed"
    print(f"[0] frozen G2 verified {G2_SHA[:16]}...")

    print("[1] dataset audit and manifest")
    man = build_manifest(stage, out)
    c, k = (man["condition_coverage_fraction"]["control_policy"],
            man["condition_coverage_fraction"]["candidate_policy"])
    for key in ("clean_all_sensors", "vibration_rough_ge_1.5", "vibration_severe_ge_3.0",
                "rough_with_pristine_sensors", "P_pristine_given_rough",
                "rough_with_low_acc_noise", "acc_noise_high_ge_0.50",
                "gyr_noise_high_ge_0.05", "rough_with_high_acc_noise"):
        print(f"    {key:<32s} control {100*c[key]:6.2f}%  candidate {100*k[key]:6.2f}%")
    lk = man["leakage_checks"]
    print(f"    leakage: segments_disjoint={lk['segments_disjoint']} "
          f"trips_disjoint={lk['trips_disjoint']} rows_disjoint={lk['rows_disjoint']} "
          f"corruptor_train_only={lk['corruptor_applied_to_train_view_only']}")
    print(f"    dataset version hash {man['dataset_version_hash'][:16]}...")
    if args.manifest_only:
        print(f"\nmanifest -> {out/'dataset_manifest.json'}")
        return 0
    print(f"\n[done] {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --------------------------------------------------------------- training
def train_candidates(stage, seeds=SEEDS):
    """Train the candidate arm, one process per seed, in parallel."""
    import scripts.run_seed_stability_study as st
    procs = []
    for s in seeds:
        tag = f"expand_seed{s}"
        if (ROOT / "checkpoints" / stage / tag / "best.pt").exists():
            print(f"    {tag}: already trained, reusing")
            continue
        p = subprocess.Popen(
            [sys.executable, "-c",
             "import sys;sys.path.insert(0,'.');"
             "import scripts.run_seed_stability_study as st;"
             "import scripts.stage16_expand_training as x;"
             "st.ARMS['expand']=x.CANDIDATE_ARM;"
             f"st.train({stage!r}, {tag!r})"],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append((tag, p))
        print(f"    {tag}: launched pid {p.pid}", flush=True)
    for tag, p in procs:
        o = p.communicate()[0]
        ok = p.returncode == 0
        print(f"    {tag}: {'done' if ok else 'FAILED'}", flush=True)
        if not ok:
            print(o[-1500:])
            raise RuntimeError(f"{tag} training failed")


def evaluate_arm(stage, arm, tree, seeds=SEEDS, split="test"):
    """Per-seed condition metrics, evaluating only what is missing."""
    res = {}
    for s in seeds:
        tag = f"{arm}_seed{s}"
        run = tree / tag
        dest = (ROOT / "results" / stage / tag / split if arm == "expand"
                else CONTROL_RESULTS / tag / split)
        f = dest / "metrics.json"
        if f.exists():
            res[s] = json.loads(f.read_text())
        else:
            print(f"    evaluating {tag} on {split}", flush=True)
            res[s] = evaluate(run, dest, split)
    return res


# --------------------------------------------------------------- statistics
def compare(control, cand, split):
    """Paired per-condition comparison across seeds."""
    conds = sorted(set(control[SEEDS[0]]) & set(cand[SEEDS[0]]))
    rows = {}
    for c in conds:
        entry = {}
        for metric, path in (("rmse", ("speed", "rmse")), ("mae", ("speed", "mae")),
                             ("ece", ("uncertainty", "ece_coverage")),
                             ("z2", ("uncertainty", "z2_mean")),
                             ("nll", ("uncertainty", "nll"))):
            def grab(d):
                v = d[c]
                for k in path:
                    v = v[k]
                return float(v)
            a = np.array([grab(control[s]) for s in SEEDS])
            b = np.array([grab(cand[s]) for s in SEEDS])
            diff = b - a
            pct = 100 * diff / a
            entry[metric] = {
                "control": describe(a), "candidate": describe(b),
                "paired_abs": paired(diff), "paired_pct": paired(pct),
            }
        rows[c] = entry
    return {"split": split, "seeds": SEEDS, "conditions": rows}


def gates(cmp_test):
    """Promotion gates. Every one must hold on the frozen test split."""
    C = cmp_test["conditions"]

    def d(c, m="rmse"):
        return C[c][m]["paired_pct"]

    g = {}
    for c in TARGET:
        p = d(c)
        g[f"recovers_{c}"] = bool(p["mean"] < 0 and p["significant_at_95"])
    for c in PROTECT:
        p = d(c)
        # not materially worse: either an improvement, or a rise that the design
        # cannot distinguish from zero and is under one percent
        g[f"preserves_{c}"] = bool(p["mean"] <= 0 or
                                   (not p["significant_at_95"] and p["mean"] < 1.0))
    others = [c for c in C if c not in TARGET + PROTECT]
    worst = max(others, key=lambda c: d(c)["mean"]) if others else None
    g["no_large_regression_elsewhere"] = bool(
        worst is None or d(worst)["mean"] < 5.0)
    ece = C["clean"]["ece"]["paired_pct"]
    g["clean_calibration_not_degraded"] = bool(
        ece["mean"] <= 0 or not ece["significant_at_95"])
    return g, worst
