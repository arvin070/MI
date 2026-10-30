#!/usr/bin/env python3
"""Run the cross-platform conformance suite against an implementation.

    .venv/bin/python -m scripts.run_conformance            # the Python reference
    .venv/bin/python -m scripts.run_conformance --report results/<dir>

This is the test a Kotlin, Swift, C++ or Rust port must pass before it may be
called equivalent. The Python core runs it here so the suite is proven to be
satisfiable and so any later divergence is attributable to the port rather than
to a bad vector.

A port runs the same checks in its own language: read `conformance/manifest.json`
and `conformance/vectors/*.json`, feed `input.acc_mps2` / `input.gyro_rads` /
`input.dt_s` one sample at a time, and compare against `expected`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy.gate import GateConfig, ReliabilityGate  # noqa: E402
from deploy.pipeline import InferencePipeline, StreamConfig, onnx_infer  # noqa: E402
from deploy.preprocess import FeatureSpec, StreamingPreprocessor  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402
from system.build import G2_DIR, frozen_paths  # noqa: E402

SUITE = ROOT / "conformance"


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    return bool(ok)


def run(verbose=True):
    man = json.loads((SUITE / "manifest.json").read_text())
    tol = man["spec"]["tolerances"]
    model, cfg, prep, norm, spec, _ = load_run(G2_DIR)
    import onnxruntime as ort
    p = frozen_paths()
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(p["onnx"]), so, providers=["CPUExecutionProvider"])
    gate = ReliabilityGate(GateConfig.load(p["gate"]), cfg["channel_names"])

    results, failures = [], []
    for entry in man["vectors"]:
        v = json.loads((SUITE / entry["file"]).read_text())
        acc = np.asarray(v["input"]["acc_mps2"], float)
        gyr = np.asarray(v["input"]["gyro_rads"], float)
        dts = np.asarray(v["input"]["dt_s"], float)

        pre = StreamingPreprocessor(center=norm.center, scale=norm.scale,
                                    spec=FeatureSpec())
        pipe = InferencePipeline(onnx_infer(sess), norm.center, norm.scale, gate,
                                 FeatureSpec(), StreamConfig())
        rows, outs, t = [], {}, 0.0
        for i in range(v["n_samples"]):
            t += float(dts[i])
            rows.append(pre.update(acc[i], gyr[i], float(dts[i])))
            o = pipe.push(t, acc[i], gyr[i])
            if o is not None:
                outs[i] = o

        exp_rows = np.asarray(v["expected"]["feature_rows"], float)
        d_rows = float(np.max(np.abs(np.asarray(rows) - exp_rows)))

        exp_win = np.asarray(v["expected"]["normalised_window_last"], float)
        d_win = float(np.max(np.abs(pre.window()[0] - exp_win)))

        ds, dg, nstate = [], [], 0
        for e in v["expected"]["predictions"]:
            o = outs.get(e["i"])
            if o is None:
                failures.append(f"{v['name']}: no prediction at sample {e['i']}")
                continue
            ds.append(abs(o.speed_mps - e["speed_mps"]))
            dg.append(abs(o.sigma - e["sigma"]))
            if o.state != e["state"] or o.gate_state != e["gate_state"]:
                nstate += 1
        d_speed, d_sigma = (max(ds) if ds else 0.0), (max(dg) if dg else 0.0)

        ok = (d_rows <= tol["feature_row_max_abs"]
              and d_win <= tol["normalised_window_max_abs"]
              and d_speed <= tol["speed_mps_max_abs"]
              and d_sigma <= tol["sigma_max_abs"] and nstate == 0)
        results.append({"name": v["name"], "pass": ok,
                        "feature_rows_max_abs": d_rows,
                        "window_max_abs": d_win,
                        "speed_max_abs": d_speed, "sigma_max_abs": d_sigma,
                        "state_mismatches": nstate,
                        "predictions": len(v["expected"]["predictions"])})
        if verbose:
            check(f"{v['name']:<28s}", ok,
                  f"features {d_rows:.2e} · window {d_win:.2e} · "
                  f"speed {d_speed:.2e} · sigma {d_sigma:.2e} · states {nstate}")
        if not ok:
            failures.append(v["name"])

    return {"manifest_version": man["suite_version"], "tolerances": tol,
            "results": results, "failures": failures,
            "pass": not failures}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    print(f"conformance suite -> reference implementation (Python core)\n")
    r = run()
    print()
    for k, v in r["tolerances"].items():
        if k != "rationale":
            print(f"    tolerance {k}: {v}")
    print()
    if args.report:
        d = Path(args.report); d.mkdir(parents=True, exist_ok=True)
        (d / "conformance.json").write_text(json.dumps(r, indent=2, default=float) + "\n")
        print(f"report -> {d/'conformance.json'}")
    print("CONFORMANCE PASS" if r["pass"] else f"CONFORMANCE FAIL: {r['failures']}")
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
