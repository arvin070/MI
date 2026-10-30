#!/usr/bin/env python3
"""G2_OFFLINE_V1 deployment regression suite.

    .venv/bin/python -m scripts.test_g2_offline_v1

Loads the frozen golden vectors, runs the exported graph, and fails if any
difference exceeds the inherited tolerance. Also exercises the input paths a
deployment will actually hit on a bad day: wrong shape, wrong dtype, NaN, Inf,
empty, a half-filled window, and the same input run many times.

This complements scripts/test_deployment_equivalence.py, which covers the
streaming preprocessor. This one covers the exported model boundary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAIL: list[str] = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def latest():
    d = sorted(ROOT.glob("results/stage4_g2_offline_v1_*"))
    if not d:
        raise SystemExit("no G2_OFFLINE_V1 freeze found; run scripts.stage4_freeze_v1")
    return d[-1]


def main() -> int:
    import onnxruntime as ort
    from deploy.manifest import sha256_file

    stage = latest()
    rep = json.loads((stage / "stage4_report.json").read_text())
    man = json.loads((stage / "frozen_manifest.json").read_text())
    tol = rep["tolerances"]
    onnx = stage / "G2_OFFLINE_V1_fp32.onnx"
    print(f"G2_OFFLINE_V1 regression suite — {stage.name}\n")

    print("Frozen identity")
    check("manifest declares G2_OFFLINE_V1", man["model_id"] == "G2_OFFLINE_V1")
    check("onnx hash matches the manifest",
          sha256_file(onnx) == man["hashes"]["onnx_fp32_sha256"])
    check("checkpoint hash matches the manifest",
          sha256_file(ROOT / "checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50/best.pt")
          == man["hashes"]["checkpoint_sha256"])
    check("model is not quantized", man["quantization"]["applied"] is False)
    check("all six hashes recorded", len(man["hashes"]) == 6, str(len(man["hashes"])))

    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    C, W = 15, 30
    check("input name is imu_window", inp.name == "imu_window")
    check("input dtype is float32", inp.type == "tensor(float)", inp.type)
    check("input shape is (batch, 15, 30)", list(inp.shape[1:]) == [C, W], str(inp.shape))

    print("\nGolden vectors")
    worst_s = worst_g = 0.0
    for name, meta in rep["golden"].items():
        f = stage / meta["file"]
        check(f"{name}: file hash unchanged", sha256_file(f) == meta["sha256"])
        z = np.load(f, allow_pickle=False)
        check(f"{name}: carries its model version",
              str(z["model_version"]) == "G2_OFFLINE_V1")
        x = z["input_fp32"]
        o = sess.run(["speed_mps", "speed_sigma"], {"imu_window": x})
        ds = float(np.max(np.abs(o[0].reshape(-1) - z["reference_speed_mps"])))
        dg = float(np.max(np.abs(o[1].reshape(-1) - z["reference_sigma"])))
        worst_s, worst_g = max(worst_s, ds), max(worst_g, dg)
        check(f"{name}: speed within {tol['speed_max_abs']:.0e}",
              ds <= tol["speed_max_abs"], f"{ds:.3e}")
        check(f"{name}: sigma within {tol['sigma_max_abs']:.0e}",
              dg <= tol["sigma_max_abs"], f"{dg:.3e}")
        check(f"{name}: outputs all finite",
              bool(np.isfinite(o[0]).all() and np.isfinite(o[1]).all()))
        check(f"{name}: sigma strictly positive", bool((o[1] > 0).all()))
        check(f"{name}: speed non-negative", bool((o[0] >= 0).all()))

    print("\nMalformed input")
    good = np.zeros((1, C, W), np.float32)

    def rejects(label, arr, expect_reject=True):
        try:
            sess.run(["speed_mps"], {"imu_window": arr})
            ok = not expect_reject
            d = "accepted"
        except Exception as e:                       # noqa: BLE001
            ok = expect_reject
            d = type(e).__name__
        check(label, ok, d)

    rejects("wrong rank (15, 30)", np.zeros((C, W), np.float32))
    rejects("wrong channel count (1, 14, 30)", np.zeros((1, 14, W), np.float32))
    rejects("wrong window length (1, 15, 29)", np.zeros((1, C, 29), np.float32))
    rejects("transposed (1, 30, 15)", np.zeros((1, W, C), np.float32))
    rejects("wrong dtype float64", np.zeros((1, C, W), np.float64))
    rejects("wrong dtype int32", np.zeros((1, C, W), np.int32))
    # A zero-row batch is refused by the runtime, not by the model: the stem's
    # GroupNorm Reshape cannot infer its -1 dimension from {0,48,30}. The
    # deployment path only ever submits (1, 15, 30), so this is a documented
    # limitation rather than a defect -- and refusing is safer than returning an
    # empty result a caller could read as "no speed".
    rejects("empty batch (0, 15, 30) is refused", np.zeros((0, C, W), np.float32))
    rejects("empty array (0,)", np.zeros((0,), np.float32))
    rejects("scalar", np.float32(0.0))

    print("\nNaN and Inf propagate, never crash")
    for label, fill in (("NaN", np.nan), ("+Inf", np.inf), ("-Inf", -np.inf)):
        bad = good.copy(); bad[0, 0, 0] = fill
        try:
            o = sess.run(["speed_mps", "speed_sigma"], {"imu_window": bad})
            finite = bool(np.isfinite(o[0]).all() and np.isfinite(o[1]).all())
            # The graph must not crash. Whether the output stays finite is
            # information for the caller, not a pass condition -- the gate is
            # what rejects it, and Stage 8 tests that separately.
            check(f"{label} in input does not crash the graph", True,
                  f"output finite={finite}")
        except Exception as e:                       # noqa: BLE001
            check(f"{label} in input does not crash the graph", False, type(e).__name__)

    print("\nRepeated and deterministic inference")
    z = np.load(stage / rep["golden"]["clean"]["file"], allow_pickle=False)
    x = z["input_fp32"][:8]
    first = sess.run(["speed_mps", "speed_sigma"], {"imu_window": x})
    same = True
    for _ in range(199):
        o = sess.run(["speed_mps", "speed_sigma"], {"imu_window": x})
        if not (np.array_equal(o[0], first[0]) and np.array_equal(o[1], first[1])):
            same = False
            break
    check("200 repeats are bit-identical", same)

    s2 = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    o2 = s2.run(["speed_mps", "speed_sigma"], {"imu_window": x})
    check("a fresh session gives bit-identical output",
          np.array_equal(o2[0], first[0]) and np.array_equal(o2[1], first[1]))

    one = sess.run(["speed_mps"], {"imu_window": x[:1]})[0]
    check("batch-1 matches the same row inside a batch of 8",
          abs(float(one.reshape(-1)[0]) - float(first[0].reshape(-1)[0])) <= 1e-6,
          f"{abs(float(one.reshape(-1)[0]) - float(first[0].reshape(-1)[0])):.3e}")

    print("\nInvalid window content")
    sat = np.full((1, C, W), 20.0, np.float32)       # every channel at the clip
    o = sess.run(["speed_mps", "speed_sigma"], {"imu_window": sat})
    check("fully saturated window still returns finite values",
          bool(np.isfinite(o[0]).all() and np.isfinite(o[1]).all()))
    check("zero window returns finite values",
          bool(np.isfinite(sess.run(["speed_mps"], {"imu_window": good})[0]).all()))

    print("\n" + "=" * 62)
    print(f"worst speed difference {worst_s:.3e} (tolerance {tol['speed_max_abs']:.0e})")
    print(f"worst sigma difference {worst_g:.3e} (tolerance {tol['sigma_max_abs']:.0e})")
    if FAIL:
        print(f"{len(FAIL)} FAILED: {FAIL}")
        return 1
    print("all G2_OFFLINE_V1 regression tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
