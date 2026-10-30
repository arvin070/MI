#!/usr/bin/env python3
"""Build the cross-platform conformance suite.

    .venv/bin/python -m scripts.build_conformance_suite

The Stage-4 golden vectors pin the *model* boundary: a (15, 30) input tensor in,
speed and sigma out. That is enough to validate an ONNX runtime swap, but not a
port -- it carries only the last raw sample of each window, so it cannot tell a
re-implemented streaming preprocessor from a broken one.

This writes vectors for the whole chain a platform must reproduce: raw IMU in,
every derived feature row, the normalised window, the model outputs, and the gate
verdict. Any implementation in any language can be checked against them without
numpy, pandas or Python -- the format is plain JSON.

Nothing here is generated. The sequences are recorded IO-VNBD samples, degraded
by the same corruption specifications the evaluation uses, and the expected
values come from the frozen pipeline itself.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.splits import make_split  # noqa: E402
from deploy.gate import GateConfig, ReliabilityGate  # noqa: E402
from deploy.pipeline import InferencePipeline, StreamConfig, onnx_infer  # noqa: E402
from deploy.preprocess import FEATURE_ORDER, FeatureSpec, StreamingPreprocessor  # noqa: E402
from evaluation.robustness_tests import StressView  # noqa: E402
from scripts.stage8_gate import conditions as ALL_CONDITIONS  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402
from system.build import G2_DIR, frozen_paths  # noqa: E402

OUT = ROOT / "conformance"
CONDITIONS = ["clean", "noise_low", "noise_mid", "noise_high",
              "vibration_mild", "vibration_rough", "gyro_only_high",
              "vibration_mild+noise_high"]
N_SAMPLES = 400          # 40 s at 10 Hz: well past the 30-sample warm-up
ROUND = 12               # decimal places kept in JSON; far below any tolerance


def spec_block(cfg, norm):
    """The contract itself, so a port does not have to read Python to find it."""
    fs = FeatureSpec()
    sc = StreamConfig()
    return {
        "feature_order": FEATURE_ORDER,
        "n_channels": len(FEATURE_ORDER),
        "window": fs.window,
        "dt_s": fs.dt,
        "window_span_s": fs.window * fs.dt,
        "vib_tau_s": fs.vib_tau_s,
        "slow_tau_s": fs.slow_tau_s,
        "jerk_lag_s": fs.jerk_lag_s,
        "jerk_lag_samples": fs.jerk_lag,
        "clip_sigmas": fs.clip,
        "ewm_semantics": ("pandas.Series.ewm(span, adjust=False); the running "
                          "variance is renormalised every step. A naive EW "
                          "standard deviation does not match."),
        "alpha_vib": fs.alpha(fs.vib_tau_s),
        "alpha_slow": fs.alpha(fs.slow_tau_s),
        "normaliser": {"center": [float(x) for x in norm.center],
                       "scale": [float(x) for x in norm.scale],
                       "transform": "clip((x - center) / scale, -clip, +clip)"},
        "stream_limits": sc.to_dict(),
        "model": {"id": "G2_OFFLINE_V1", "input": "float32 (1, 15, 30) channel-first",
                  "outputs": ["speed_mps", "speed_sigma"],
                  "read_out": "final timestep only; no future sample may be used"},
        "tolerances": {
            "feature_row_max_abs": 1e-5,
            "normalised_window_max_abs": 1e-5,
            "speed_mps_max_abs": 1e-3,
            "sigma_max_abs": 1e-3,
            "gate_state": "exact string match",
            "rationale": ("Inherited from the Stage-4 deployment-equivalence "
                          "budget, which the streaming Python path meets at "
                          "3.83e-06 against the research path."),
        },
    }


def build():
    model, cfg, prep, norm, spec, _ = load_run(G2_DIR)
    import onnxruntime as ort
    p = frozen_paths()
    gate_cfg = GateConfig.load(p["gate"])
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(p["onnx"]), so, providers=["CPUExecutionProvider"])
    gate = ReliabilityGate(gate_cfg, cfg["channel_names"])

    splits = make_split(prep.segments, cfg["protocol"],
                        seed=int(cfg.get("split_seed", cfg.get("seed", 1234))))
    dt_idx = FEATURE_ORDER.index("dt_norm")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vectors").mkdir(exist_ok=True)

    manifest = {"suite_version": 1,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "model_sha256": hashlib.sha256((G2_DIR / "best.pt").read_bytes()).hexdigest(),
                "onnx_sha256": hashlib.sha256(p["onnx"].read_bytes()).hexdigest(),
                "gate_config": gate_cfg.to_dict(),
                "spec": spec_block(cfg, norm),
                "vectors": []}

    for name in CONDITIONS:
        # The same 22 definitions every evaluation stage has used, so a
        # conformance failure maps onto a condition already characterised.
        corr = ALL_CONDITIONS()[name]
        view = StressView(prep, splits["test"], spec, cfg["channels"], norm, corr, dt=0.1)
        a = int(view.local_starts[0])
        blk = np.asarray(view.X[a:a + N_SAMPLES], np.float64)
        acc, gyr = blk[:, 0:3], blk[:, 3:6]
        dts = blk[:, dt_idx] * 0.1

        # Reference run through the frozen streaming path.
        pre = StreamingPreprocessor(center=norm.center, scale=norm.scale,
                                    spec=FeatureSpec())
        pipe = InferencePipeline(onnx_infer(sess), norm.center, norm.scale, gate,
                                 FeatureSpec(), StreamConfig())
        t = float(np.cumsum(dts)[0])
        rows, outs = [], []
        tt = 0.0
        for i in range(N_SAMPLES):
            tt += float(dts[i])
            raw_row = pre.update(acc[i], gyr[i], float(dts[i]))
            rows.append([round(float(x), ROUND) for x in raw_row])
            o = pipe.push(tt, acc[i], gyr[i])
            if o is not None and i >= FeatureSpec().window - 1:
                outs.append({
                    "i": i,
                    "speed_mps": round(float(o.speed_mps), ROUND),
                    "sigma": round(float(o.sigma), ROUND),
                    "state": o.state, "gate_state": o.gate_state,
                    "stream_state": o.stream_state,
                })

        # One fully normalised window, so a port can check the clip and layout.
        win = pre.window()
        vec = {
            "name": name,
            "corruption": {k: (v if not isinstance(v, float) else round(v, 10))
                           for k, v in corr.__dict__.items() if v not in (0.0, "", 0)},
            "n_samples": N_SAMPLES,
            "input": {
                "dt_s": [round(float(x), ROUND) for x in dts],
                "acc_mps2": [[round(float(v), ROUND) for v in r] for r in acc],
                "gyro_rads": [[round(float(v), ROUND) for v in r] for r in gyr],
            },
            "expected": {
                "feature_rows": rows,
                "normalised_window_last": [[round(float(v), ROUND) for v in ch]
                                           for ch in win[0]],
                "predictions": outs,
            },
        }
        f = OUT / "vectors" / f"{name.replace('+', '_plus_')}.json"
        f.write_text(json.dumps(vec, separators=(",", ":")) + "\n")
        manifest["vectors"].append({
            "name": name, "file": f"vectors/{f.name}",
            "samples": N_SAMPLES, "predictions": len(outs),
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            "bytes": f.stat().st_size,
        })
        print(f"    {name:<28s} {N_SAMPLES} samples, {len(outs):>3d} predictions, "
              f"{f.stat().st_size/1024:6.0f} KB")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n    manifest.json  ({(OUT/'manifest.json').stat().st_size/1024:.0f} KB)")
    return manifest


if __name__ == "__main__":
    print("building cross-platform conformance vectors")
    build()
    print("done ->", OUT)
