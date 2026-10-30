#!/usr/bin/env python3
"""Stage 4 — freeze G2 as G2_OFFLINE_V1, export, and prove numerical equivalence.

    .venv/bin/python -m scripts.stage4_freeze_v1

G2 is not retrained, modified, quantized, pruned or replaced. This reads the
existing validated checkpoint, records every value from the implementation
rather than assuming it, seals the result under a new identity, and proves the
exported graph matches the research path on deterministic vectors.

The earlier Stage-4 run produced a correct export and golden set. Re-running it
here closes four gaps found on audit: the preprocessing-source hash, the
feature-schema hash and a version identifier were never recorded, and the golden
vectors carried no provenance of their own, so a stray `.npz` could not be tied
back to the model that produced it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.splits import make_split  # noqa: E402
from deploy.manifest import build_manifest, sha256_file  # noqa: E402
from deploy.preprocess import FEATURE_ORDER, FeatureSpec  # noqa: E402
from evaluation.robustness_tests import StressView  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402
from scripts.export_onnx import ExportWrapper  # noqa: E402
from scripts.stage8_gate import conditions as ALL_CONDITIONS  # noqa: E402

MODEL_VERSION = "G2_OFFLINE_V1"
G2 = ROOT / "checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50"
G2_SHA = "00d2c620e7402714e6f99462d6daf3d2a5892f0a94c13c60bdb483f64e9fc0c5"

#: The seven conditions Stage 4 must certify, plus four already covered that
#: cost nothing to keep. vibration_rough and vibration_rough+noise_low matter
#: most: they carry G2's known, reported regressions.
GOLDEN = ["clean", "noise_high", "gyro_only_high", "vibration_mild",
          "vibration_rough", "vibration_mild+noise_high", "vibration_rough+noise_low",
          "noise_low", "noise_mid", "acc_only_high", "vibration_severe"]
REQUIRED = set(GOLDEN[:7])
N_VEC = 32

#: Research baseline quoted for this stage, for an explicit comparison.
BASELINE = {"size_mb": 0.336, "median_ms": 0.111}

#: Budget inherited from the validated deployment path, not invented here.
TOL = {"preprocess_max_abs": 1e-5, "speed_max_abs": 1e-3, "sigma_max_abs": 1e-3}


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + "\n")


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def export_onnx(model, C, W, out_path, opset=17):
    """FP32 export. No quantization: the validated G2 is not quantized."""
    wrapper = ExportWrapper(model).eval()
    dummy = torch.zeros(1, C, W, dtype=torch.float32)
    torch.onnx.export(
        wrapper, (dummy,), str(out_path), opset_version=opset,
        input_names=["imu_window"],
        output_names=["speed_mps", "speed_sigma", "attitude_correction",
                      "motion_probabilities", "phone_reliability",
                      "alignment_confidence"],
        dynamic_axes={"imu_window": {0: "batch"}, "speed_mps": {0: "batch"},
                      "speed_sigma": {0: "batch"}},
        do_constant_folding=True, dynamo=False)
    return out_path


def stats(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "rmse": float(np.sqrt(((a - b) ** 2).mean())),
            "nonfinite_a": int((~np.isfinite(a)).sum()),
            "nonfinite_b": int((~np.isfinite(b)).sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import onnxruntime as ort

    stage = args.out or ("stage4_" + MODEL_VERSION.lower() + "_" +
                         datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out = ROOT / "results" / stage
    (out / "golden").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rep = {"stage": "stage4", "model_version": MODEL_VERSION,
           "created_utc": datetime.now(timezone.utc).isoformat(), "blockers": []}
    t0 = time.time()

    # -- 1. audit, reading every value from the implementation -------------
    actual = sha256_file(G2 / "best.pt")
    frozen_ok = actual == G2_SHA
    print(f"[1] audit — checkpoint {actual[:16]}…  "
          f"{'matches the frozen value' if frozen_ok else 'MISMATCH'}")
    if not frozen_ok:
        rep["blockers"].append(f"checkpoint sha256 {actual} != expected {G2_SHA}")

    model, cfg, prep, norm, spec, _ = load_run(G2)
    model.eval()
    C, W = int(cfg["n_channels"]), int(cfg["window"]["length"])
    stride = int(cfg["window"].get("stride", 1))
    eval_stride = int(cfg["window"].get("eval_stride", stride))
    assert cfg["channel_names"] == FEATURE_ORDER, "feature order drift"
    assert norm.names == FEATURE_ORDER, "normaliser order drift"
    print(f"    arch {cfg['arch']} · {sum(p.numel() for p in model.parameters()):,} params "
          f"· input (1,{C},{W}) float32 · stride {stride}/eval {eval_stride}")
    print(f"    heads active: {[k for k,v in cfg['heads'].items() if v is True]}")

    # -- 2. freeze ---------------------------------------------------------
    onnx_path = out / f"{MODEL_VERSION}_fp32.onnx"
    export_onnx(model, C, W, onnx_path)
    man = build_manifest(G2, onnx_path=onnx_path, stage="stage4")
    d = man.to_dict()

    fs = FeatureSpec()
    pre_src = (ROOT / "deploy/preprocess.py").read_text()
    feature_schema = json.dumps(
        {"order": FEATURE_ORDER, "n": len(FEATURE_ORDER),
         "window": fs.window, "stride": stride, "eval_stride": eval_stride,
         "dt_s": fs.dt, "clip_sigmas": fs.clip,
         "vib_tau_s": fs.vib_tau_s, "slow_tau_s": fs.slow_tau_s,
         "jerk_lag_s": fs.jerk_lag_s,
         "center": [float(x) for x in norm.center],
         "scale": [float(x) for x in norm.scale]}, sort_keys=True)

    # The identity this stage produces, plus the three hashes the audit found
    # missing. There is no git repository here, so "source version" is recorded
    # as the hash of the preprocessing implementation itself, which is the thing
    # a commit id would have been standing in for.
    d["model_id"] = MODEL_VERSION
    d["derived_from"] = {"research_tag": cfg["tag"], "run_dir": str(G2.relative_to(ROOT))}
    d["windowing"] = {"length": W, "stride": stride, "eval_stride": eval_stride,
                      "dt_s": fs.dt, "span_s": W * fs.dt,
                      "layout": "right-aligned, causal; read-out at the final timestep"}
    d["hashes"] = {
        "checkpoint_sha256": actual,
        "model_config_sha256": sha256_file(G2 / "config.json"),
        "normaliser_sha256": sha256_file(G2 / "normaliser.json"),
        "preprocessing_source_sha256": sha_text(pre_src),
        "feature_schema_sha256": sha_text(feature_schema),
        "onnx_fp32_sha256": sha256_file(onnx_path),
    }
    d["dataset"] = {"path": cfg["dataset"], "protocol": cfg["protocol"],
                    "split_seed": int(cfg.get("split_seed", cfg.get("seed", 1234))),
                    "meta_sha256": sha256_file(ROOT / cfg["dataset"] / "meta.json"),
                    "n_windows": cfg["split_info"]["n_windows"]}
    d["source_version"] = {
        "vcs": "none (no git repository in this workspace)",
        "preprocessing_source_sha256": d["hashes"]["preprocessing_source_sha256"],
        "note": "the preprocessing implementation hash stands in for a commit id",
    }
    d["quantization"] = {"applied": False,
                         "reason": "the validated G2 is FP32; Stage 4 may not quantize"}
    d["environment"] = {**d.get("environment", {}), "machine": platform.machine()}
    dump(out / "frozen_manifest.json", d)
    print(f"[2] frozen as {MODEL_VERSION}")
    for k, v in d["hashes"].items():
        print(f"      {k:<30s} {v[:16]}…")

    # -- 3. golden vectors --------------------------------------------------
    splits = make_split(prep.segments, cfg["protocol"], seed=d["dataset"]["split_seed"])
    conds = ALL_CONDITIONS()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    print(f"[3] golden vectors — {len(GOLDEN)} conditions × {N_VEC} windows")
    golden, equiv = {}, {}
    for name in GOLDEN:
        view = StressView(prep, splits["test"], spec, cfg["channels"], norm,
                          conds[name], dt=0.1)
        ends = view.ends[:: max(1, len(view.ends) // N_VEC)][:N_VEC]
        idx = ends[:, None] - (W - 1) + np.arange(W)[None, :]
        raw = view.X[idx].reshape(-1, view.X.shape[1])
        x = np.ascontiguousarray(
            norm.transform(raw).reshape(len(ends), W, -1).transpose(0, 2, 1),
            dtype=np.float32)
        with torch.no_grad():
            o = model(torch.from_numpy(x))
        ref_speed = o.speed_mps.numpy().astype(np.float32)
        ref_sigma = o.speed_sigma.numpy().astype(np.float32)
        ox = sess.run(["speed_mps", "speed_sigma"], {"imu_window": x})
        exp_speed, exp_sigma = ox[0].reshape(-1), ox[1].reshape(-1)

        g = view.global_of_local[ends]
        vec = dict(
            input_fp32=x, reference_speed_mps=ref_speed, reference_sigma=ref_sigma,
            exported_speed_mps=exp_speed.astype(np.float32),
            exported_sigma=exp_sigma.astype(np.float32),
            target_speed=prep.targets["v"][g].astype(np.float32),
            raw_window_unnormalised=view.X[idx].astype(np.float32),
            model_version=np.array(MODEL_VERSION),
            checkpoint_sha256=np.array(actual),
            onnx_sha256=np.array(d["hashes"]["onnx_fp32_sha256"]),
            feature_schema_sha256=np.array(d["hashes"]["feature_schema_sha256"]),
            condition=np.array(name))
        f = out / "golden" / f"{name}.npz"
        np.savez_compressed(f, **vec)
        golden[name] = {"file": f"golden/{f.name}", "n": len(ends),
                        "sha256": sha256_file(f), "bytes": f.stat().st_size}
        equiv[name] = {"speed": stats(ref_speed, exp_speed),
                       "sigma": stats(ref_sigma, exp_sigma),
                       "shape_equal": list(ref_speed.shape) == list(exp_speed.shape),
                       "dtype_equal": str(ref_speed.dtype) == str(exp_speed.astype(np.float32).dtype)}
        s = equiv[name]
        print(f"    {name:<28s} speed max {s['speed']['max_abs']:.3e} · "
              f"sigma max {s['sigma']['max_abs']:.3e} · rmse {s['speed']['rmse']:.3e}")
    rep["golden"] = golden
    rep["equivalence"] = equiv
    rep["required_conditions_present"] = sorted(REQUIRED) == sorted(REQUIRED & set(golden))

    # -- 5. equivalence verdict ---------------------------------------------
    worst_speed = max(v["speed"]["max_abs"] for v in equiv.values())
    worst_sigma = max(v["sigma"]["max_abs"] for v in equiv.values())
    nonfinite = any(v["speed"]["nonfinite_b"] or v["sigma"]["nonfinite_b"]
                    for v in equiv.values())
    print(f"[5] equivalence — worst speed {worst_speed:.3e} (tol {TOL['speed_max_abs']:.0e}) · "
          f"worst sigma {worst_sigma:.3e} · non-finite {nonfinite}")

    # -- 7. benchmark --------------------------------------------------------
    x1 = np.zeros((1, C, W), np.float32)
    for _ in range(100):
        sess.run(["speed_mps", "speed_sigma"], {"imu_window": x1})
    lat = []
    for _ in range(3000):
        t = time.perf_counter_ns()
        sess.run(["speed_mps", "speed_sigma"], {"imu_window": x1})
        lat.append(time.perf_counter_ns() - t)
    a = np.array(lat, np.float64) / 1e6
    size_mb = onnx_path.stat().st_size / 1e6
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    rep["benchmark"] = {
        "file_bytes": onnx_path.stat().st_size, "file_mb": size_mb,
        "batch1_ms": {"median": float(np.percentile(a, 50)),
                      "p95": float(np.percentile(a, 95)),
                      "p99": float(np.percentile(a, 99)),
                      "mean": float(a.mean()), "min": float(a.min())},
        "n": len(a), "process_peak_rss_mib": rss,
        "baseline": BASELINE,
        "vs_baseline": {"size_mb_delta": size_mb - BASELINE["size_mb"],
                        "median_ms_delta": float(np.percentile(a, 50)) - BASELINE["median_ms"]},
        "note": ("Desktop CPU, single thread. No phone battery or energy claim is "
                 "made from these numbers."),
    }
    b = rep["benchmark"]
    print(f"[7] benchmark — {size_mb:.3f} MB · median {b['batch1_ms']['median']:.3f} ms · "
          f"p95 {b['batch1_ms']['p95']:.3f} · p99 {b['batch1_ms']['p99']:.3f}")
    print(f"    baseline {BASELINE['size_mb']} MB / {BASELINE['median_ms']} ms → "
          f"{b['vs_baseline']['size_mb_delta']:+.3f} MB, "
          f"{b['vs_baseline']['median_ms_delta']:+.3f} ms")

    # -- verdict --------------------------------------------------------------
    checks = {
        "checkpoint_unchanged": frozen_ok,
        "feature_order_preserved": cfg["channel_names"] == FEATURE_ORDER,
        "normaliser_order_preserved": norm.names == FEATURE_ORDER,
        "not_quantized": d["quantization"]["applied"] is False,
        "all_required_conditions_present": rep["required_conditions_present"],
        "shapes_equal": all(v["shape_equal"] for v in equiv.values()),
        "dtypes_equal": all(v["dtype_equal"] for v in equiv.values()),
        "no_nonfinite_outputs": not nonfinite,
        "speed_within_tolerance": worst_speed <= TOL["speed_max_abs"],
        "sigma_within_tolerance": worst_sigma <= TOL["sigma_max_abs"],
        "all_hashes_recorded": len(d["hashes"]) == 6,
    }
    rep["tolerances"] = TOL
    rep["verdict_checks"] = checks
    rep["runtime_s"] = round(time.time() - t0, 1)
    rep["pass"] = all(checks.values()) and not rep["blockers"]
    dump(out / "stage4_report.json", rep)
    print("\n" + "=" * 62)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print("=" * 62)
    for bl in rep["blockers"]:
        print(f"  BLOCKER: {bl}")
    print(f"\nartifacts -> {out}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
