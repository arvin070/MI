#!/usr/bin/env python3
"""Stage 8 safety and transition tests for the reliability layer.

    .venv/bin/python -m scripts.test_reliability_v1

Two kinds of check. The transition tests drive the evaluator as a stream and
assert the state machine behaves — including that recovery needs evidence and
that the gate does not oscillate. The safety tests feed it everything a broken
sensor stack can produce and assert it fails closed: the layer must never answer
RELIABLE to something it cannot justify.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy.gate import GateState  # noqa: E402
from deploy.preprocess import FEATURE_ORDER  # noqa: E402
from deploy.reliability import (RANK, ReliabilityConfig,  # noqa: E402
                                ReliabilityEvaluator, ReliabilityInput)

FAIL: list[str] = []
W = np.zeros((1, 15, 30), np.float32)


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def latest_cfg():
    d = sorted(ROOT.glob("results/stage8_reliability_v1_*/reliability_config.json"))
    if not d:
        raise SystemExit("no Stage-8 config; run scripts.stage8_reliability_v1")
    return ReliabilityConfig.load(d[-1]), d[-1]


def mk(cfg):
    return ReliabilityEvaluator(cfg, FEATURE_ORDER)


def feed(ev, n, **kw):
    s = None
    for i in range(n):
        s = ev.evaluate(ReliabilityInput(timestamp=1.0 + i * 0.1, window=W,
                                         warm=True, **kw)).reliability_state
    return s


def warm_to(ev, cfg, state_sigma):
    """Settle the machine into whatever state that sigma implies."""
    feed(ev, cfg.promote_after + 2, speed_mps=10.0, sigma=state_sigma)
    return ev.state


def main() -> int:
    cfg, path = latest_cfg()
    rel, deg = cfg.sigma_reliable, cfg.sigma_degraded
    good, mid, bad = rel * 0.4, (rel + deg) / 2, deg * 1.6
    print(f"reliability layer v{cfg.version} (gate v{cfg.gate_version})")
    print(f"config {path.parent.name}  σ_rel {rel:.3f}  σ_deg {deg:.3f}\n")

    print("Configuration")
    check("four states ordered", list(RANK) == [GateState.RELIABLE, GateState.DEGRADED,
                                                GateState.UNRELIABLE, GateState.INVALID])
    check("thresholds ordered", 0 < rel < deg)
    check("module 3 excluded from the decision", cfg.use_module3_for_decision is False)
    check("promotion is slower than demotion", cfg.promote_after > cfg.demote_after)
    check("config round-trips", ReliabilityConfig.load(path).to_dict() == cfg.to_dict())

    print("\nDeterminism")
    a = mk(cfg); b = mk(cfg)
    sa = [feed(a, 1, speed_mps=10.0, sigma=s) for s in (good, mid, bad, good)]
    sb = [feed(b, 1, speed_mps=10.0, sigma=s) for s in (good, mid, bad, good)]
    check("same inputs give the same states", sa == sb, str(sa))

    print("\nState transitions")
    ev = mk(cfg); warm_to(ev, cfg, good)
    check("reaches RELIABLE on sustained good evidence", ev.state == GateState.RELIABLE)
    s = feed(ev, 1, speed_mps=10.0, sigma=mid)
    check("RELIABLE → DEGRADED on one degraded sample", s == GateState.DEGRADED)
    s = feed(ev, cfg.promote_after, speed_mps=10.0, sigma=good)
    check("DEGRADED → RELIABLE after sustained good evidence", s == GateState.RELIABLE)
    s = feed(ev, 1, speed_mps=10.0, sigma=bad)
    check("RELIABLE → UNRELIABLE immediately", s == GateState.UNRELIABLE)
    ev2 = mk(cfg); warm_to(ev2, cfg, mid)
    check("settles at DEGRADED", ev2.state == GateState.DEGRADED)
    check("DEGRADED → UNRELIABLE on one bad sample",
          feed(ev2, 1, speed_mps=10.0, sigma=bad) == GateState.UNRELIABLE)
    ev3 = mk(cfg); warm_to(ev3, cfg, bad)
    check("UNRELIABLE does not promote on a single good sample",
          feed(ev3, 1, speed_mps=10.0, sigma=good) != GateState.RELIABLE)
    check("UNRELIABLE → RELIABLE only after sustained evidence",
          feed(ev3, cfg.promote_after, speed_mps=10.0, sigma=good) == GateState.RELIABLE)
    ev4 = mk(cfg); warm_to(ev4, cfg, good)
    check("UNRELIABLE → INVALID on structural failure",
          feed(ev4, 1, speed_mps=float("nan"), sigma=good) == GateState.INVALID)
    check("INVALID does not return to RELIABLE in one step",
          feed(ev4, 1, speed_mps=10.0, sigma=good) != GateState.RELIABLE)
    check("INVALID → RELIABLE after sustained valid evidence",
          feed(ev4, cfg.promote_after + 1, speed_mps=10.0, sigma=good) == GateState.RELIABLE)

    print("\nOscillation control")
    ev5 = mk(cfg); warm_to(ev5, cfg, good)
    seq = []
    for i in range(40):                       # alternate across the boundary
        seq.append(feed(ev5, 1, speed_mps=10.0, sigma=good if i % 2 else mid))
    flips = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
    check("alternating input does not flip the state every sample", flips < 8,
          f"{flips} transitions over 40 alternating samples")
    check("an alternating stream settles on the cautious side",
          seq[-1] == GateState.DEGRADED, seq[-1])

    print("\nSafety — structural")
    ev6 = mk(cfg)
    cases = {
        "NaN prediction": dict(speed_mps=float("nan"), sigma=good),
        "Inf prediction": dict(speed_mps=float("inf"), sigma=good),
        "NaN sigma": dict(speed_mps=10.0, sigma=float("nan")),
        "Inf sigma": dict(speed_mps=10.0, sigma=float("inf")),
        "zero sigma": dict(speed_mps=10.0, sigma=0.0),
        "negative sigma": dict(speed_mps=10.0, sigma=-1.0),
        "absurd sigma": dict(speed_mps=10.0, sigma=cfg.sigma_max_valid + 1),
        "negative speed": dict(speed_mps=-0.1, sigma=good),
        "speed above maximum": dict(speed_mps=cfg.speed_max + 1, sigma=good),
    }
    for label, kw in cases.items():
        ev6.reset(); warm_to(ev6, cfg, good)
        r = ev6.evaluate(ReliabilityInput(timestamp=1.0, window=W, warm=True, **kw))
        check(f"{label} → INVALID", r.reliability_state == GateState.INVALID,
              ",".join(r.reliability_reason[:2]))

    ev6.reset(); warm_to(ev6, cfg, good)
    nan_w = W.copy(); nan_w[0, 0, 0] = np.nan
    r = ev6.evaluate(ReliabilityInput(timestamp=1.0, window=nan_w, warm=True,
                                      speed_mps=10.0, sigma=good))
    check("NaN inside the input window → INVALID",
          r.reliability_state == GateState.INVALID)
    ev6.reset(); warm_to(ev6, cfg, good)
    r = ev6.evaluate(ReliabilityInput(timestamp=1.0, window=None, warm=False,
                                      speed_mps=10.0, sigma=good))
    check("cold buffer → INVALID", r.reliability_state == GateState.INVALID
          and "cold_buffer" in r.reliability_reason)
    ev6.reset(); warm_to(ev6, cfg, good)
    r = ev6.evaluate(ReliabilityInput(timestamp=1.0, window=W, warm=True,
                                      speed_mps=10.0, sigma=good,
                                      input_out_of_range=True))
    check("out-of-range sensor input → INVALID",
          r.reliability_state == GateState.INVALID)

    print("\nSafety — stream faults demote, never silently accept")
    for label, kw, worst in (
            ("dropped sample", dict(sample_dropped=True), GateState.DEGRADED),
            ("duplicate timestamp", dict(duplicate_timestamp=True), GateState.DEGRADED),
            ("out-of-order timestamp", dict(out_of_order=True), GateState.DEGRADED),
            ("irregular sampling", dict(dt_s=0.5), GateState.DEGRADED),
            ("sample gap", dict(gap_s=0.5), GateState.UNRELIABLE),
            ("long gap", dict(gap_s=5.0), GateState.INVALID)):
        ev7 = mk(cfg); warm_to(ev7, cfg, good)
        r = ev7.evaluate(ReliabilityInput(timestamp=1.0, window=W, warm=True,
                                          speed_mps=10.0, sigma=good, **kw))
        ok = RANK[r.reliability_state] >= RANK[worst]
        check(f"{label} demotes to at least {worst}", ok,
              f"{r.reliability_state}: {','.join(r.reliability_reason[:2])}")

    print("\nSafety — malformed shapes are refused, not guessed at")
    for label, win in (("wrong rank (15,30)", np.zeros((15, 30), np.float32)),
                       ("wrong channels (1,14,30)", np.zeros((1, 14, 30), np.float32)),
                       ("empty (0,15,30)", np.zeros((0, 15, 30), np.float32))):
        ev8 = mk(cfg); warm_to(ev8, cfg, good)
        try:
            r = ev8.evaluate(ReliabilityInput(timestamp=1.0, window=win, warm=True,
                                              speed_mps=10.0, sigma=good))
            ok = r.reliability_state != GateState.RELIABLE
            d = r.reliability_state
        except Exception as e:                        # noqa: BLE001
            ok, d = True, type(e).__name__
        check(f"{label} is never RELIABLE", ok, str(d))

    print("\nNavigation contract")
    ev9 = mk(cfg); warm_to(ev9, cfg, good)
    r = ev9.evaluate(ReliabilityInput(timestamp=12.5, window=W, warm=True,
                                      speed_mps=10.0, sigma=good,
                                      quality={"c_sensor": 0.9, "c_motion": 0.8}))
    d = r.to_dict()
    for f in ("prediction_mps", "uncertainty_mps", "reliability_state",
              "reliability_reason", "timestamp", "model_version"):
        check(f"contract carries {f}", f in d)
    check("prediction is passed through unaltered", d["prediction_mps"] == 10.0)
    check("uncertainty is passed through unaltered", d["uncertainty_mps"] == good)
    check("timestamp is preserved", d["timestamp"] == 12.5)
    check("model version is reported", d["model_version"] == "G2_OFFLINE_V1")
    check("module 3 is reported as evidence",
          "module3" in d["evidence"] and
          d["evidence"]["module3_used_for_decision"] is False)
    check("RELIABLE is trustworthy", d["is_trustworthy"] and d["may_be_consumed"])
    ev9.reset(); warm_to(ev9, cfg, bad)
    u = ev9.evaluate(ReliabilityInput(timestamp=1.0, window=W, warm=True,
                                      speed_mps=10.0, sigma=bad)).to_dict()
    check("UNRELIABLE is not trustworthy and not consumable",
          not u["is_trustworthy"] and not u["may_be_consumed"])
    ev9.reset(); warm_to(ev9, cfg, mid)
    g = ev9.evaluate(ReliabilityInput(timestamp=1.0, window=W, warm=True,
                                      speed_mps=10.0, sigma=mid)).to_dict()
    check("DEGRADED is consumable but not trustworthy",
          g["may_be_consumed"] and not g["is_trustworthy"])
    check("every decision carries at least one reason when not RELIABLE",
          len(u["reliability_reason"]) > 0)

    print("\nRecovery after failure")
    ev10 = mk(cfg); warm_to(ev10, cfg, good)
    feed(ev10, 3, speed_mps=float("nan"), sigma=good)
    check("stays INVALID while the fault persists", ev10.state == GateState.INVALID)
    s = feed(ev10, cfg.promote_after + 1, speed_mps=10.0, sigma=good)
    check("recovers once valid evidence returns", s == GateState.RELIABLE)
    check("the recovery is recorded as a transition",
          any(t["kind"] == "promote" for t in ev10.transitions))

    print("\n" + "=" * 62)
    if FAIL:
        print(f"{len(FAIL)} FAILED: {FAIL}")
        return 1
    print("all reliability-layer tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
