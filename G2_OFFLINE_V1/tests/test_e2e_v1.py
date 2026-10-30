#!/usr/bin/env python3
"""Stage 9 integration tests for the end-to-end offline AI pipeline.

    .venv/bin/python -m scripts.test_e2e_v1

Drives the whole path — Modules 1-3, preprocessing, G2, reliability — as a
stream, the way a device would. Everything here is reproducible: recorded
samples, a fixed split seed, and the frozen configuration on disk.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.preprocessing import BiasEstimate, estimate_bias  # noqa: E402
from data.splits import make_split  # noqa: E402
from deploy.e2e import AIReading, EndToEndPipeline  # noqa: E402
from deploy.gate import GateState  # noqa: E402
from deploy.pipeline import StreamConfig, onnx_infer  # noqa: E402
from deploy.preprocess import FEATURE_ORDER, FeatureSpec  # noqa: E402
from deploy.reliability import QUALITY_CHANNELS, ReliabilityConfig  # noqa: E402
from evaluation.robustness_tests import StressView  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402
from scripts.stage7_envelope_v1 import G2  # noqa: E402
from scripts.stage8_gate import conditions as ALL_CONDITIONS  # noqa: E402

FAIL: list[str] = []
_C = {}


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def setup():
    if _C:
        return _C
    import onnxruntime as ort
    torch.set_num_threads(4)
    frz = sorted(ROOT.glob("results/stage4_g2_offline_v1_*/frozen_manifest.json"))[-1]
    rc = sorted(ROOT.glob("results/stage8_reliability_v1_*/reliability_config.json"))[-1]
    model, cfg, prep, norm, spec, _ = load_run(G2)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(frz.parent / "G2_OFFLINE_V1_fp32.onnx"), so,
                                providers=["CPUExecutionProvider"])
    splits = make_split(prep.segments, cfg["protocol"], seed=1234)
    _C.update(sess=sess, cfg=cfg, prep=prep, norm=norm, spec=spec,
              splits=splits, rcfg=ReliabilityConfig.load(rc), frz=frz)
    return _C


def stream(cond="clean", n=None, split="test"):
    c = setup()
    view = StressView(c["prep"], c["splits"][split], c["spec"], c["cfg"]["channels"],
                      c["norm"], ALL_CONDITIONS()[cond], dt=0.1)
    a, b = int(view.local_starts[0]), int(view.local_stops[0])
    blk = np.asarray(view.X[a:b], np.float64)
    if n:
        blk = blk[:n]
    dts = blk[:, FEATURE_ORDER.index("dt_norm")] * 0.1
    g = view.global_of_local[a:a + len(blk)]
    return np.cumsum(dts), blk[:, 0:3].copy(), blk[:, 3:6].copy(), g


def build(cal=None):
    c = setup()
    return EndToEndPipeline(onnx_infer(c["sess"]), c["norm"].center, c["norm"].scale,
                            cal or BiasEstimate(np.zeros(3), 0.0, 30, True),
                            c["rcfg"], FeatureSpec(), StreamConfig())


def replay(p, t, a, g, n=None, **kw):
    out = []
    for i in range(n or len(t)):
        r = p.push(float(t[i]), a[i], g[i], **kw)
        if r is not None:
            out.append(r)
    return out


def main() -> int:
    c = setup()
    W = c["spec"].length
    print(f"end-to-end integration tests — reliability v{c['rcfg'].version}\n")

    print("Clean replay")
    t, a, g, gg = stream("clean", 1200)
    rs = replay(build(), t, a, g)
    check("emits one reading per sample", len(rs) == 1200, str(len(rs)))
    check("every reading carries the contract",
          all(set(r.to_dict()) >= {"timestamp", "prediction_mps", "uncertainty_mps",
                                   "reliability_state", "reliability_reason",
                                   "model_version"} for r in rs))
    warm = rs[W:]
    check("predictions are finite after warm-up",
          all(np.isfinite(r.prediction_mps) and np.isfinite(r.uncertainty_mps)
              for r in warm))
    check("uncertainty is strictly positive after warm-up",
          all(r.uncertainty_mps > 0 for r in warm))
    check("the first window is INVALID, not a fabricated zero",
          all(r.reliability_state == GateState.INVALID for r in rs[:W - 1]))
    check("clean data reaches RELIABLE",
          any(r.reliability_state == GateState.RELIABLE for r in warm))
    check("timestamps are preserved exactly",
          all(r.timestamp == float(t[i]) for i, r in enumerate(rs)))

    print("\nCorrupted replays")
    base_cov = np.mean([r.reliability_state == GateState.RELIABLE for r in warm])
    for cond in ("noise_high", "vibration_rough", "gyro_only_high",
                 "vibration_mild+noise_high"):
        tt, aa, gy, _ = stream(cond, 1200)
        rr = replay(build(), tt, aa, gy)[W:]
        cov = np.mean([r.reliability_state == GateState.RELIABLE for r in rr])
        check(f"{cond}: accepted less often than clean", cov < base_cov,
              f"{100*cov:.1f}% vs {100*base_cov:.1f}%")
        check(f"{cond}: no non-finite prediction escapes",
              all(np.isfinite(r.prediction_mps) for r in rr
                  if r.reliability_state != GateState.INVALID))

    print("\nModule 3 is carried, not used for the decision")
    tt, aa, gy, gg3 = stream("clean", 400)
    q = {k: c["prep"].targets[k][gg3] for k in QUALITY_CHANNELS}
    p = build()
    r = None
    for i in range(400):
        r = p.push(float(tt[i]), aa[i], gy[i],
                   quality={k: float(v[i]) for k, v in q.items()})
    check("module 3 appears in the evidence", "module3" in r.evidence)
    check("module 3 is flagged as not deciding",
          r.evidence.get("module3_used_for_decision") is False)
    p2 = build()
    r2 = None
    for i in range(400):
        r2 = p2.push(float(tt[i]), aa[i], gy[i])       # same stream, no quality
    check("the decision is identical with and without module 3",
          r.reliability_state == r2.reliability_state
          and r.prediction_mps == r2.prediction_mps)

    print("\nModule 2 calibration is applied")
    tt, aa, gy, _ = stream("clean", 600)
    cal = estimate_bias(aa, gy)
    check("calibration is estimated from the recording", cal.valid and cal.n_calib > 0,
          f"n={cal.n_calib}")
    rc_ = replay(build(cal), tt, aa, gy)[-1]
    ri_ = replay(build(), tt, aa, gy)[-1]
    check("calibration changes the prediction",
          rc_.prediction_mps != ri_.prediction_mps,
          f"{rc_.prediction_mps:.4f} vs {ri_.prediction_mps:.4f}")
    check("calibration state is reported",
          rc_.evidence.get("calibration_valid") is True)

    print("\nAlignment and causality")
    tt, aa, gy, _ = stream("clean", 400)
    p = build()
    for i in range(200):
        p.push(float(tt[i]), aa[i], gy[i], emit=False)
    win = p.inference.pre.window()
    raw = win[0].T * p.inference.pre.scale + p.inference.pre.center
    check("window holds exactly the last 30 raw samples",
          float(np.max(np.abs(raw[:, 0:3] - aa[200 - W:200]))) < 1e-5)
    p.reset()
    b = [p.push(float(tt[i]), aa[i], gy[i], emit=(i == 199)) for i in range(200)]
    base_pred = [x for x in b if x][0].prediction_mps
    a2, g2 = aa.copy(), gy.copy()
    a2[200:210] += 40.0
    p.reset()
    o = [p.push(float(tt[i]), a2[i], g2[i], emit=(i == 199)) for i in range(210)]
    check("a future sample cannot change the prediction",
          [x for x in o if x][0].prediction_mps == base_pred)

    print("\nFault injection")
    tt, aa, gy, _ = stream("clean", 400)

    def after_fault(mutate, at=250):
        p = build()
        out = []
        for i in range(400):
            t_i, a_i, g_i = float(tt[i]), aa[i].copy(), gy[i].copy()
            if i == at:
                t_i, a_i, g_i = mutate(t_i, a_i, g_i)
            r = p.push(t_i, a_i, g_i)
            if r is not None:
                out.append(r)
        return out

    faults = {
        "NaN sample": lambda t_, a_, g_: (t_, np.array([np.nan, 0, 9.81]), g_),
        "Inf sample": lambda t_, a_, g_: (t_, np.array([np.inf, 0, 9.81]), g_),
        "out-of-range accelerometer": lambda t_, a_, g_: (t_, np.array([500.0, 0, 9.81]), g_),
        "out-of-range gyroscope": lambda t_, a_, g_: (t_, a_, np.array([99.0, 0, 0])),
        "duplicate timestamp": lambda t_, a_, g_: (float(tt[249]), a_, g_),
        "timestamp going backwards": lambda t_, a_, g_: (float(tt[200]), a_, g_),
    }
    for label, fn in faults.items():
        rs2 = after_fault(fn)
        near = [r for r in rs2 if 250 <= rs2.index(r) < 250 + W]
        check(f"{label} is not silently accepted",
              all(r.reliability_state != GateState.RELIABLE for r in near[:3]),
              near[0].reliability_state if near else "no reading")
        check(f"{label}: pipeline recovers afterwards",
              any(r.reliability_state in (GateState.RELIABLE, GateState.DEGRADED)
                  for r in rs2[300:]))

    print("\nTimestamp gaps and irregular sampling")
    p = build()
    out = []
    for i in range(400):
        t_i = float(tt[i]) + (3.0 if i >= 250 else 0.0)   # a 3 s hole at 250
        r = p.push(t_i, aa[i], gy[i])
        if r is not None:
            out.append(r)
    check("a long gap is not accepted as RELIABLE",
          out[250].reliability_state != GateState.RELIABLE,
          out[250].reliability_state)
    check("the gap is named in the reasons",
          any("gap" in s or "reset" in s for s in out[250].reliability_reason),
          ",".join(out[250].reliability_reason))
    check("the pipeline recovers after the gap",
          any(r.reliability_state in (GateState.RELIABLE, GateState.DEGRADED)
              for r in out[300:]))
    rng = np.random.default_rng(3)
    jt = np.cumsum(np.abs(rng.normal(0.1, 0.04, 400)))
    rs3 = replay(build(), jt, aa, gy)[W:]
    check("jittered sampling never yields a non-finite prediction",
          all(np.isfinite(r.prediction_mps) for r in rs3
              if r.reliability_state != GateState.INVALID))

    print("\nState transitions")
    tt2, aa2, gy2, _ = stream("clean", 900)
    p = build()
    seq = []
    for i in range(900):
        a_i = aa2[i].copy()
        if 300 <= i < 450:                       # shake it, then stop
            a_i = a_i + 35.0 * ((-1) ** i)
        r = p.push(float(tt2[i]), a_i, gy2[i])
        if r is not None:
            seq.append(r.reliability_state)
    states = [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]
    check("the stream passes through several states", len(set(seq)) >= 3, str(set(seq)))
    check("it degrades when shaken",
          any(s != GateState.RELIABLE for s in seq[320:440]))
    check("it recovers once the input is clean again",
          GateState.RELIABLE in seq[600:])
    check("recovery is not instantaneous",
          seq[451] != GateState.RELIABLE)
    check("transitions are recorded", len(p.reliability.transitions) > 0,
          f"{len(p.reliability.transitions)}")

    print("\nRestart and reinitialisation")
    p = build()
    first = replay(p, tt, aa, gy, 300)[-1]
    p.reset()
    second = replay(p, tt, aa, gy, 300)[-1]
    check("a reset pipeline reproduces the same reading bit-for-bit",
          first.prediction_mps == second.prediction_mps
          and first.uncertainty_mps == second.uncertainty_mps
          and first.reliability_state == second.reliability_state)
    fresh = replay(build(), tt, aa, gy, 300)[-1]
    check("a fresh pipeline matches a reset one",
          fresh.prediction_mps == first.prediction_mps)
    check("state is cleared on reset", p.n_pushed == 300)

    print("\nLong replay")
    p = build()
    n = 20_000
    nonfin = exc = 0
    for i in range(n):
        j = i % 400
        try:
            r = p.push(1.7e9 + i * 0.1, aa[j], gy[j])
            if r and r.reliability_state != GateState.INVALID and \
                    not np.isfinite(r.prediction_mps):
                nonfin += 1
        except Exception:                        # noqa: BLE001
            exc += 1
    check("no exceptions over 20,000 samples", exc == 0)
    check("no non-finite prediction escapes", nonfin == 0)
    check("state stays bounded", p.state_bytes() < 10_000, f"{p.state_bytes()} B")
    check("transitions are capped", len(p.reliability.transitions) <= 200)

    print("\nGolden-vector equivalence")
    tol = 1e-3
    worst = 0.0
    for f in sorted((c["frz"].parent / "golden").glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        o = c["sess"].run(["speed_mps", "speed_sigma"], {"imu_window": z["input_fp32"]})
        worst = max(worst, float(np.max(np.abs(o[0].reshape(-1) - z["reference_speed_mps"]))))
    check(f"all Stage-4 vectors reproduce within {tol:.0e}", worst <= tol, f"{worst:.3e}")

    print("\n" + "=" * 62)
    if FAIL:
        print(f"{len(FAIL)} FAILED: {FAIL}")
        return 1
    print("all end-to-end integration tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
