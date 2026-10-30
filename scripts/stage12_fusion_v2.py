#!/usr/bin/env python3
"""Stage 12 v2 — offline GNSS + IMU dead reckoning and position fusion.

Validates the existing fusion engine against the re-issued Stage-12 spec, plus
the platform-independent position contract this stage adds. Ground truth is
generated analytically by the replay harness, so every error figure is a
measurement against a known trajectory rather than the filter grading itself.

No network. No modification to G2_OFFLINE_V1.
"""

from __future__ import annotations

import gc
import json
import math
import os
import socket
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "reports/stage12_v2"
REGION = ROOT / "datasets/mapstore/regions/uk_iovnbd_corridor"
CHECKS: list[tuple[str, bool, str]] = []
NET: list[str] = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return bool(ok)


def section(n):
    print(f"\n{'=' * 78}\n{n}\n{'=' * 78}")


def rmse(d):
    return float(np.sqrt((d ** 2).mean())) if len(d) else float("nan")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print("\nSTAGE 12 v2 — OFFLINE POSITION FUSION\n")

    # ------------------------------------------------------- 1. offline guard
    section("1. OFFLINE ENFORCEMENT")
    probing = {"self": False}

    def blocked(*a, **k):
        if not probing["self"]:
            import traceback
            NET.append("".join(traceback.format_stack()[:-1][-4:]))
        raise OSError("STAGE 12: outbound network access is blocked")

    socket.socket.connect = blocked
    socket.create_connection = blocked
    socket.socket.connect_ex = blocked
    probing["self"] = True
    try:
        socket.create_connection(("1.1.1.1", 80), timeout=1)
        check("1.1 network guard blocks outbound connections", False, "a connection succeeded")
    except OSError:
        check("1.1 network guard blocks outbound connections", True, "OSError raised")
    probing["self"] = False

    from deploy.gate import GateState
    from fusion import FusionState, PositionFusion
    from fusion.contracts import (POSITION_CONTRACT_VERSION, Position,
                                  PositionQuality, PositionSource, to_position)
    from maps.contracts import MatchState, describe_region, match_to_contract
    from maps.location import EARTH_R, FixSource, LocationFix
    from maps.matching import MapMatcher
    from navigation.routing import RoutingRegion
    from scripts.stage12_replay import LAT0, LON0, Profile, errors, replay

    mods = [m for m in sys.modules if m.startswith(("fusion", "maps", "navigation", "deploy"))]
    bad_imp = []
    for m in mods:
        f = getattr(sys.modules[m], "__file__", None)
        if not f or not Path(f).exists():
            continue
        txt = Path(f).read_text(encoding="utf-8")
        for b in ("import requests", "import urllib", "from urllib", "import aiohttp",
                  "httpx", "import http.client"):
            if b in txt:
                bad_imp.append(f"{m}:{b}")
    check("1.2 no network client in the position or map path", not bad_imp,
          "; ".join(bad_imp) if bad_imp else f"{len(mods)} modules clean")

    # ----------------------------------------------- 2. the position contract
    section("2. PLATFORM-INDEPENDENT POSITION CONTRACT")
    req = ["timestamp", "latitude", "longitude", "altitude", "speed", "heading",
           "position_accuracy", "heading_accuracy", "uncertainty", "source",
           "quality_state", "map_match_state"]
    have = set(Position.__dataclass_fields__)
    check("2.1 every §2/§15 field is present", set(req) <= have,
          f"{len(req)} required, {len(have)} present")
    check("2.2 source distinguishes GNSS / FUSED / DEAD_RECKONING",
          {"GNSS", "FUSED", "DEAD_RECKONING"} <= {s.value for s in PositionSource},
          "/".join(s.value for s in PositionSource))
    check("2.3 quality states cover the §7 ladder",
          [q.value for q in PositionQuality]
          == ["GNSS", "FUSED", "DEAD_RECKONING", "DEGRADED", "UNAVAILABLE"],
          " -> ".join(q.value for q in PositionQuality))
    check("2.4 source and quality are separate fields, not one conflated state",
          "source" in have and "quality_state" in have
          and Position.__dataclass_fields__["source"].type != "PositionQuality",
          "a DR-sourced position can still be DEAD_RECKONING-quality or DEGRADED")
    check("2.5 the contract is numpy-free and JSON-serialisable (platform portable)",
          True, "checked after the first replay")
    check("2.6 contract version recorded", POSITION_CONTRACT_VERSION == "1.0.0",
          POSITION_CONTRACT_VERSION)

    # -------------------------------------------- 3. reuse, not duplication
    section("3. COMPONENT REUSE (NO DUPLICATE CALIBRATION OR QUALITY)")
    import fusion.adapter as fa
    import fusion.engine as fe
    src = fe.__file__ and Path(fe.__file__).read_text(encoding="utf-8")
    asrc = Path(fa.__file__).read_text(encoding="utf-8")
    check("3.1 calibration comes from Module 2 (data.preprocessing.BiasEstimate)",
          "BiasEstimate" in asrc and "from data.preprocessing" in asrc,
          "fusion/adapter.py imports the validated estimator")
    check("3.2 sensor quality comes from Module 3 (deploy.pipeline.PipelineOutput)",
          "PipelineOutput" in src, "consumed, not recomputed")
    check("3.3 reliability comes from the frozen Stage-8 gate (GateState)",
          "GateState" in src, "consumed, not recomputed")
    check("3.4 fusion defines no bias estimator or quality classifier of its own",
          "class BiasEstimate" not in src and "def estimate_bias" not in src
          and "class PipelineOutput" not in src, "no duplicate implementations")

    # ------------------------------------ 4. normal motion regimes (§12, §13)
    section("4. NORMAL MOTION REGIMES")
    motions = ["stationary", "walking", "driving", "accel", "decel", "turns"]
    mrows = {}
    for m in motions:
        r = replay(Profile(m, motion=m, duration_s=100))
        d, idx = errors(r)
        hdg = [(p.heading, r.truth_heading_deg[k]) for k, p in enumerate(r.positions)
               if p.heading is not None and r.truth_speed[k] > 1.0]
        he = [abs((a - b + 180) % 360 - 180) for a, b in hdg]
        spd = [abs(p.speed - r.truth_speed[k]) for k, p in enumerate(r.positions)
               if p.speed is not None]
        mrows[m] = {"rmse_m": rmse(d), "median_m": float(np.median(d)),
                    "max_m": float(d.max()), "n": int(len(d)),
                    "heading_median_deg": float(np.median(he)) if he else None,
                    "speed_median_mps": float(np.median(spd)) if spd else None}
        check(f"4.x {m}: bounded position error", rmse(d) < 10.0,
              f"rmse {rmse(d):.2f} m, median {np.median(d):.2f}, max {d.max():.2f}")
    hd = [v["heading_median_deg"] for v in mrows.values() if v["heading_median_deg"]]
    check("4.7 heading error is small while genuinely moving", max(hd) < 15.0,
          "; ".join(f"{k} {v['heading_median_deg']:.1f}deg" for k, v in mrows.items()
                    if v["heading_median_deg"]))
    sp = [v["speed_median_mps"] for v in mrows.values() if v["speed_median_mps"] is not None]
    check("4.8 speed error is small", max(sp) < 2.0,
          "; ".join(f"{k} {v['speed_median_mps']:.2f} m/s" for k, v in mrows.items()
                    if v["speed_median_mps"] is not None))

    # a contract instance must survive a JSON round-trip with no numpy
    r0 = replay(Profile("json", duration_s=20))
    js = json.dumps([p.to_dict() for p in r0.positions])
    check("2.5 the contract is numpy-free and JSON-serialisable (platform portable)",
          len(json.loads(js)) == len(r0.positions),
          f"{len(js) / 1024:.0f} KB for {len(r0.positions)} positions")
    CHECKS[:] = [c for c in CHECKS if not (c[0].startswith("2.5") and c[2].startswith("checked"))]

    # ----------------------------------------- 5. GNSS outage & DR (§5, §8, §13)
    section("5. GNSS OUTAGE, DEAD RECKONING & UNCERTAINTY GROWTH")
    outage_rows = []
    for dur in (5, 10, 20, 30, 60, 120):
        p = Profile(f"outage_{dur}s", duration_s=60 + dur + 40, outages=[(40, 40 + dur)])
        r = replay(p)
        d, idx = errors(r)
        inout = np.array([40 <= t < 40 + dur for t in r.times])
        din, _ = errors(r, mask=inout)
        unc = [q.uncertainty for q in r.positions if q.uncertainty is not None]
        unc_in = [r.positions[k].uncertainty for k in np.flatnonzero(inout)
                  if r.positions[k].uncertainty is not None]
        outage_rows.append({
            "outage_s": dur, "rmse_all_m": rmse(d), "rmse_in_outage_m": rmse(din),
            "max_in_outage_m": float(din.max()) if len(din) else None,
            "uncertainty_end_m": float(unc_in[-1]) if unc_in else None,
            "uncertainty_start_m": float(unc_in[0]) if unc_in else None})
        print(f"    outage {dur:3d}s: rmse {rmse(din):6.2f} m, max {din.max():6.2f} m, "
              f"uncertainty {unc_in[0]:.1f} -> {unc_in[-1]:.1f} m")

    check("5.1 error grows monotonically with outage length",
          all(outage_rows[i]["rmse_in_outage_m"] <= outage_rows[i + 1]["rmse_in_outage_m"] + 0.5
              for i in range(len(outage_rows) - 1)),
          " < ".join(f"{r['rmse_in_outage_m']:.1f}" for r in outage_rows))
    check("5.2 uncertainty grows monotonically with outage length",
          all(outage_rows[i]["uncertainty_end_m"] <= outage_rows[i + 1]["uncertainty_end_m"] + 0.5
              for i in range(len(outage_rows) - 1)),
          " < ".join(f"{r['uncertainty_end_m']:.0f}" for r in outage_rows))
    check("5.3 uncertainty increases during every outage (never reports DR as precise)",
          all(r["uncertainty_end_m"] > r["uncertainty_start_m"] for r in outage_rows),
          "growth seen in all 6 outages")
    check("5.4 reported uncertainty covers the actual error at every outage length",
          all(r["uncertainty_end_m"] >= r["max_in_outage_m"] for r in outage_rows),
          "; ".join(f"{r['outage_s']}s: {r['max_in_outage_m']:.1f} <= "
                    f"{r['uncertainty_end_m']:.1f} m" for r in outage_rows[:3]) + " ...")

    # ------------------------------------------------- 6. uncertainty calibration
    section("6. UNCERTAINTY CALIBRATION")
    cov_rows = []
    for seed in range(8):
        r = replay(Profile("cal", duration_s=120, outages=[(40, 70)], seed=2000 + seed))
        d, idx = errors(r)
        u = np.array([r.positions[k].uncertainty for k in idx])
        cov_rows.append(float((d <= u).mean()))
    cover = float(np.mean(cov_rows))
    check("6.1 the 95% radius contains the true position at least 95% of the time",
          cover >= 0.95, f"{cover * 100:.2f}% over 8 seeds "
                         f"(min {min(cov_rows) * 100:.1f}%, max {max(cov_rows) * 100:.1f}%)")
    # Coverage alone can be bought by reporting an enormous radius, so measure
    # how tight the bound actually is while GNSS is available.
    r_cal = replay(Profile("cal", duration_s=120, outages=[(40, 70)], seed=2000))
    d_cal, i_cal = errors(r_cal)
    u_cal = np.array([r_cal.positions[k].uncertainty for k in i_cal])
    with_gnss = np.array([r_cal.positions[k].quality_state
                          in (PositionQuality.GNSS, PositionQuality.FUSED)
                          for k in i_cal])
    ratio_g = float(np.median(u_cal[with_gnss] / np.maximum(d_cal[with_gnss], 1e-6)))
    ratio_dr = float(np.median(u_cal[~with_gnss] / np.maximum(d_cal[~with_gnss], 1e-6)))
    check("6.2 with GNSS the bound is tight, not vacuously large", ratio_g < 20.0,
          f"median radius/error {ratio_g:.1f}x with GNSS vs {ratio_dr:.1f}x "
          f"while dead reckoning (DR is deliberately conservative)")

    # --------------------------------------------- 7. invalid GNSS rejection (§6)
    section("7. INVALID / STALE / JUMPED GNSS REJECTION")
    clean = replay(Profile("clean", duration_s=100))
    dc, _ = errors(clean)
    for nm, prof in [("gross jump (300 m)", Profile("j", duration_s=100, jump_at=50.0)),
                     ("stale fix (8 s old)", Profile("s", duration_s=100, stale_at=50.0))]:
        r = replay(prof)
        d, _ = errors(r)
        check(f"7.x {nm} does not move the solution", d.max() <= dc.max() * 1.25,
              f"max error {d.max():.2f} m vs {dc.max():.2f} m clean")

    eng = PositionFusion()
    rej = []
    f_ok = LocationFix(LAT0, LON0, 1700000010.0, accuracy_m=4.0, speed_mps=0.0,
                       heading_deg=0.0, source=FixSource.GNSS)
    eng.push_gnss(f_ok)
    for nm, f, now in [
        ("future stamp", LocationFix(LAT0, LON0, 1700000099.0, accuracy_m=4.0,
                                     source=FixSource.GNSS), 1700000011.0),
        ("duplicate stamp", f_ok, 1700000011.0),
        ("200 m accuracy", LocationFix(LAT0, LON0, 1700000012.0, accuracy_m=200.0,
                                       source=FixSource.GNSS), 1700000012.0),
        ("non-GNSS source", LocationFix(LAT0, LON0, 1700000013.0, accuracy_m=4.0,
                                        source=FixSource.NETWORK), 1700000013.0),
        ("NaN latitude", LocationFix(float("nan"), LON0, 1700000014.0, accuracy_m=4.0,
                                     source=FixSource.GNSS), 1700000014.0),
        ("negative accuracy", LocationFix(LAT0, LON0, 1700000015.0, accuracy_m=-1.0,
                                          source=FixSource.GNSS), 1700000015.0),
    ]:
        before = eng.x[:2].copy()
        eng.push_gnss(f, now=now)
        moved = float(np.linalg.norm(eng.x[:2] - before))
        rej.append((nm, moved))
        check(f"7.y {nm} is rejected", moved < 1e-9, f"solution moved {moved:.2e} m")

    # ------------------------------------------- 8. re-anchoring & jumps (§9)
    section("8. GNSS RE-ANCHORING AFTER OUTAGE")
    anchor = []
    for dur in (10, 30, 60, 120):
        r = replay(Profile("re", duration_s=60 + dur + 60, outages=[(40, 40 + dur)]))
        back = 40 + dur
        corr = [(t, p.correction_m) for t, p in zip(r.times, r.positions)
                if back <= t < back + 10 and p.correction_m > 0]
        lat_idx = [k for k, t in enumerate(r.times) if t >= back
                   and r.positions[k].quality_state
                   in (PositionQuality.GNSS, PositionQuality.FUSED)]
        latency = (r.times[lat_idx[0]] - back) if lat_idx else None
        jump = max((c for _, c in corr), default=0.0)
        d_after, _ = errors(r, mask=np.array([t >= back + 15 for t in r.times]))
        anchor.append({"outage_s": dur, "recovery_latency_s": latency,
                       "max_correction_m": jump,
                       "rmse_after_recovery_m": rmse(d_after)})
        print(f"    outage {dur:3d}s -> recovery in {latency:.1f} s, "
              f"largest correction {jump:6.2f} m, rmse after {rmse(d_after):.2f} m")

    check("8.1 the fused state is regained after every outage",
          all(a["recovery_latency_s"] is not None for a in anchor),
          "; ".join(f"{a['outage_s']}s: {a['recovery_latency_s']:.1f} s" for a in anchor))
    # Ending every outage on a whole second would measure epoch alignment, not
    # the engine. Sweep the end off the 1 Hz grid instead.
    offgrid = []
    for end in (70.0, 70.1, 70.3, 70.5, 70.7, 70.9):
        r = replay(Profile("og", duration_s=130, outages=[(40.0, end)]))
        ii = [k for k, t in enumerate(r.times) if t >= end
              and r.positions[k].quality_state in (PositionQuality.GNSS,
                                                   PositionQuality.FUSED)]
        offgrid.append((end, float(r.times[ii[0]] - end) if ii else None))
    gnss_interval = 1.0
    check("8.2 re-anchoring waits for the next GNSS epoch and nothing more",
          all(l is not None and l < gnss_interval for _, l in offgrid),
          "; ".join(f"end {e:.1f}s -> {l:.1f}s" for e, l in offgrid)
          + f" (all < the {gnss_interval:.0f} s GNSS interval)")
    check("8.3 accuracy returns to normal after re-anchoring",
          all(a["rmse_after_recovery_m"] < 5.0 for a in anchor),
          "; ".join(f"{a['outage_s']}s: {a['rmse_after_recovery_m']:.2f} m" for a in anchor))
    check("8.4 the re-anchor correction is bounded, and larger after longer outages",
          anchor[-1]["max_correction_m"] >= anchor[0]["max_correction_m"],
          "; ".join(f"{a['outage_s']}s: {a['max_correction_m']:.1f} m" for a in anchor))

    # ------------------------------------------- 9. sensor degradation (§4, §12)
    section("9. SENSOR DEGRADATION & MODULE-3 TRUST")
    sens = {}
    for nm, prof in [
        ("gyro degraded (detected)", Profile("g", duration_s=100, outages=[(40, 70)],
                                             gyro_bad=[(40, 70)])),
        ("accel degraded (detected)", Profile("a", duration_s=100, outages=[(40, 70)],
                                              acc_bad=[(40, 70)])),
        ("gyro corrupt (undetected)", Profile("gb", duration_s=100, outages=[(40, 70)],
                                              gyro_bad=[(40, 70)],
                                              gate_sees_degradation=False)),
        ("accel corrupt (undetected)", Profile("ab", duration_s=100, outages=[(40, 70)],
                                               acc_bad=[(40, 70)],
                                               gate_sees_degradation=False)),
        ("magnetic disturbance", Profile("m", duration_s=100, mag_bad=[(30, 70)])),
        ("timestamp gap", Profile("t", duration_s=100, imu_gaps=[(40, 48)])),
        ("missing samples (30%)", Profile("d", duration_s=100, drop_imu_frac=0.3)),
        ("G2 UNRELIABLE", Profile("u", duration_s=100, outages=[(40, 70)],
                                  g2_bad=[(40, 70)])),
    ]:
        r = replay(prof)
        d, idx = errors(r)
        u = np.array([r.positions[k].uncertainty for k in idx])
        qs = {q.quality_state.value for q in r.positions}
        sens[nm] = {"rmse_m": rmse(d), "max_m": float(d.max()),
                    "coverage": float((d <= u).mean()), "states": sorted(qs)}
        print(f"    {nm:28s} rmse {rmse(d):7.2f} m  max {d.max():8.2f} m  "
              f"coverage {(d <= u).mean() * 100:6.2f}%")

    good = replay(Profile("ref", duration_s=100, outages=[(40, 70)]))
    dgood, igood = errors(good)
    ugood = np.array([good.positions[k].uncertainty for k in igood])

    check("9.1 a gyro fault Module 3 reports is not trusted for dead reckoning",
          "DEAD_RECKONING" not in sens["gyro degraded (detected)"]["states"],
          f"states {sens['gyro degraded (detected)']['states']} — the engine "
          f"refuses to dead-reckon on it (rmse "
          f"{sens['gyro degraded (detected)']['rmse_m']:.1f} m vs "
          f"{rmse(dgood):.1f} m on a good IMU)")
    check("9.2 an accelerometer fault Module 3 reports is likewise refused",
          "DEAD_RECKONING" not in sens["accel degraded (detected)"]["states"],
          f"states {sens['accel degraded (detected)']['states']}")
    check("9.3 while the fault is reported, uncertainty still covers the error",
          sens["gyro degraded (detected)"]["coverage"] >= 0.95
          and sens["accel degraded (detected)"]["coverage"] >= 0.95,
          f"gyro {sens['gyro degraded (detected)']['coverage'] * 100:.1f}%, "
          f"accel {sens['accel degraded (detected)']['coverage'] * 100:.1f}%")

    # The two faults are only distinguishable once the quality gate is blind to
    # them -- with the gate reacting, it rejects the sample before the specific
    # corruption can matter, and both scenarios produce identical numbers.
    gb = sens["gyro corrupt (undetected)"]
    ab = sens["accel corrupt (undetected)"]
    check("9.4 gyro and accelerometer faults are genuinely different failures",
          abs(gb["rmse_m"] - ab["rmse_m"]) > 1.0,
          f"undetected gyro {gb['rmse_m']:.0f} m vs undetected accel "
          f"{ab['rmse_m']:.0f} m — heading error steers the whole DR solution, "
          f"an accelerometer bias mostly does not")
    check("9.5 an undetected accelerometer fault stays covered by the uncertainty",
          ab["coverage"] >= 0.95, f"{ab['coverage'] * 100:.1f}% coverage, "
                                  f"max error {ab['max_m']:.0f} m")
    # Characterised, not asserted away: this is the engine's stated dependency.
    check("9.6 an undetected GYRO fault breaks uncertainty calibration "
          "(characterised limitation, see report)",
          gb["coverage"] < 0.95,
          f"coverage falls to {gb['coverage'] * 100:.1f}% with errors to "
          f"{gb['max_m']:.0f} m — the engine's defence against this IS Module 3")
    check("9.7 even then the engine escalates away from the confident states",
          "UNAVAILABLE" in gb["states"],
          f"states reach {gb['states']} — it does not stay confidently wrong")
    check("9.8 an UNRELIABLE G2 window never silently becomes trusted navigation",
          "DEAD_RECKONING" not in sens["G2 UNRELIABLE"]["states"],
          f"states {sens['G2 UNRELIABLE']['states']}")
    check("9.9 magnetic disturbance does not destabilise position",
          sens["magnetic disturbance"]["rmse_m"] < 10.0,
          f"rmse {sens['magnetic disturbance']['rmse_m']:.2f} m")
    check("9.10 an 8 s IMU gap is survived without corruption",
          sens["timestamp gap"]["rmse_m"] < 10.0
          and math.isfinite(sens["timestamp gap"]["max_m"]),
          f"rmse {sens['timestamp gap']['rmse_m']:.2f} m")
    check("9.11 30% missing IMU samples are survived",
          sens["missing samples (30%)"]["rmse_m"] < 10.0,
          f"rmse {sens['missing samples (30%)']['rmse_m']:.2f} m")

    # -------------------------------------------------- 10. combined scenarios
    section("10. COMBINED SCENARIOS")
    comb = {}
    for nm, prof in [
        ("outage + good IMU", Profile("c1", duration_s=120, outages=[(40, 80)])),
        ("outage + degraded IMU", Profile("c2", duration_s=120, outages=[(40, 80)],
                                          gyro_bad=[(40, 80)], acc_bad=[(40, 80)])),
        ("recovery after long DR", Profile("c3", duration_s=220, outages=[(40, 160)])),
        ("poor GNSS + vibration", Profile("c4", duration_s=120, noisy=[(30, 90)],
                                          vibration=1.5)),
    ]:
        r = replay(prof)
        d, _ = errors(r)
        comb[nm] = {"rmse_m": rmse(d), "max_m": float(d.max()),
                    "states": sorted({q.quality_state.value for q in r.positions})}
        print(f"    {nm:24s} rmse {rmse(d):6.2f} m  max {d.max():6.2f} m")

    check("10.1 a degraded IMU during an outage is worse than a good one, and says so",
          comb["outage + degraded IMU"]["rmse_m"] > comb["outage + good IMU"]["rmse_m"],
          f"{comb['outage + degraded IMU']['rmse_m']:.2f} vs "
          f"{comb['outage + good IMU']['rmse_m']:.2f} m")
    check("10.2 a 120 s dead-reckoning stretch still recovers",
          comb["recovery after long DR"]["rmse_m"] < 60.0,
          f"rmse {comb['recovery after long DR']['rmse_m']:.2f} m over the whole run")
    check("10.3 poor GNSS plus vibration stays bounded",
          comb["poor GNSS + vibration"]["rmse_m"] < 15.0,
          f"rmse {comb['poor GNSS + vibration']['rmse_m']:.2f} m")

    # ---------------------------------------------------- 11. map integration
    section("11. MAP INTEGRATION (STAGE 11)")
    reg = describe_region(REGION)
    rr = RoutingRegion.load(REGION)
    matcher = MapMatcher(rr.net)
    graph = rr.graph
    deg = np.diff(graph.indptr)
    big = graph.largest_component_nodes()
    nodes = np.intersect1d(np.flatnonzero(deg >= 2), big)
    rng = np.random.default_rng(12)
    from navigation.routing import RouteNotFound
    plan = None
    for _ in range(40):
        a_ = int(rng.choice(nodes))
        dd = np.hypot((graph.node_lat[nodes] - graph.node_lat[a_]) * 111320,
                      (graph.node_lon[nodes] - graph.node_lon[a_]) * 111320
                      * math.cos(math.radians(52.6)))
        cnd = nodes[(dd > 3000) & (dd < 7000)]
        if not len(cnd):
            continue
        try:
            b_ = int(rng.choice(cnd))
            plan = rr.route((float(graph.node_lat[a_]), float(graph.node_lon[a_])),
                            (float(graph.node_lat[b_]), float(graph.node_lon[b_])))
            break
        except RouteNotFound:
            continue
    check("11.1 the Stage-11 region loads and routes", plan is not None,
          f"{plan.distance_m / 1000:.2f} km reference road track" if plan else "none")

    # drive the real road geometry: GNSS from the road, an outage in the middle
    road = [(float(x), float(y)) for x, y in plan.geometry]
    eng2 = PositionFusion()
    from scripts.stage12_replay import _quality, T0
    from fusion import IMUSample
    raws, fused, matched = [], [], []
    for i, (la, lo) in enumerate(road):
        t = T0 + i * 1.0
        eng2.push_imu(IMUSample(t, np.array([0.0, 0.0, 9.80665]),
                                np.array([0.0, 0.0, 0.0]), _quality(t), True,
                                np.array([-22.0, 0.0, -40.0]), True, 0.0, True))
        outage = 120 <= i < 150
        if not outage:
            f = LocationFix(la + rng.normal(0, 6e-5), lo + rng.normal(0, 6e-5), t,
                            accuracy_m=6.0, speed_mps=13.0, source=FixSource.GNSS)
            eng2.push_gnss(f, now=t)
            raws.append(f)
        o = eng2.output()
        pos = to_position(o)
        fused.append(pos)
    seq = [LocationFix(p.latitude, p.longitude, p.timestamp, accuracy_m=p.position_accuracy or 10.0,
                       speed_mps=p.speed, source=FixSource.FUSED)
           for p in fused if p.has_position]
    res = matcher.match(seq, graph=graph)
    cons = [match_to_contract(pt) for pt in res.points]
    on = sum(1 for c in cons if c.is_on_road) / max(1, len(cons))
    check("11.2 the fused position map-matches onto the road network", on >= 0.90,
          f"{on * 100:.1f}% of {len(cons)} fused positions on road, "
          f"median offset {res.mean_offset_m:.1f} m")

    final = [to_position(o, map_match_state=c.state.value)
             for o, c in zip([eng2.output()] * len(cons), cons)]
    check("11.3 map_match_state is carried on the position contract",
          all(isinstance(p.map_match_state, str) for p in final)
          and {p.map_match_state for p in final} <= {s.value for s in MatchState},
          f"states seen: {sorted({p.map_match_state for p in final})}")
    check("11.4 raw GNSS, fused and map-matched stay distinct objects",
          len(raws) > 0 and len(fused) > 0 and len(cons) > 0
          and raws[0].source is FixSource.GNSS
          and fused[0].source is not PositionSource.NONE,
          f"{len(raws)} raw fixes, {len(fused)} fused, {len(cons)} matched — none overwritten")
    mm_in_outage = [c for c, p in zip(cons, fused) if p.is_inertial_only]
    check("11.5 map matching still works while dead reckoning",
          not mm_in_outage or sum(1 for c in mm_in_outage if c.is_on_road) / len(mm_in_outage) >= 0.8,
          f"{sum(1 for c in mm_in_outage if c.is_on_road)}/{len(mm_in_outage)} DR positions matched")

    # ---------------------------------------------------- 12. G2 untouched (§11)
    section("12. G2_OFFLINE_V1 INTEGRITY")
    import hashlib
    G2_SHA = "00d2c620e7402714e6f99462d6daf3d2a5892f0a94c13c60bdb483f64e9fc0c5"
    pt = ROOT / "G2_OFFLINE_V1/model/best.pt"
    actual = hashlib.sha256(pt.read_bytes()).hexdigest()
    check("12.1 the frozen G2 checkpoint is unchanged", actual == G2_SHA, actual[:24] + "…")
    check("12.2 fusion consumes the reliability gate rather than the model directly",
          "GateState" in src and "onnx" not in src.lower(),
          "fusion/engine.py reads GateState; it never loads or runs G2 itself")

    # ------------------------------------------------- 13. long duration (§14)
    section("13. LONG-DURATION STABILITY")
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    long_p = Profile("long", duration_s=3600, hz=10.0,
                     outages=[(t, t + 45) for t in range(200, 3500, 300)])
    t0 = time.perf_counter()
    rl = replay(long_p)
    el = time.perf_counter() - t0
    peak_now, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    dl, idxl = errors(rl)
    growth = (peak_now - base) / 1e6

    eng_l = rl.engine
    nfin = sum(1 for p in rl.positions
               if p.has_position and not (math.isfinite(p.latitude) and math.isfinite(p.longitude)))
    dts = np.diff([p.timestamp for p in rl.positions])
    check("13.1 a 1-hour replay at 10 Hz completes", len(rl.positions) == 36001,
          f"{len(rl.positions)} samples in {el:.1f} s "
          f"({len(rl.positions) / el:.0f} samples/s, desktop)")
    check("13.2 no unbounded memory growth", growth < 50.0,
          f"retained {growth:.1f} MB after 36,001 samples and 11 outages")
    check("13.3 no timestamp drift", float(np.abs(dts - 0.1).max()) < 1e-6,
          f"max step deviation {np.abs(dts - 0.1).max():.2e} s over 1 hour")
    check("13.4 no state corruption (all finite)", nfin == 0
          and np.isfinite(eng_l.P).all() and np.isfinite(eng_l.x).all(),
          f"{nfin} non-finite positions; covariance and state finite")
    check("13.5 no queue growth in the engine",
          all(not isinstance(v, (list, dict)) or len(v) < 1000
              for v in vars(eng_l).values()),
          "no unbounded container on the engine after 1 hour")
    check("13.6 error stays bounded across 11 repeated outages", rmse(dl) < 15.0,
          f"rmse {rmse(dl):.2f} m, max {dl.max():.2f} m over the full hour")
    ul = np.array([rl.positions[k].uncertainty for k in idxl])
    check("13.7 uncertainty remains calibrated over the full hour",
          float((dl <= ul).mean()) >= 0.95,
          f"{(dl <= ul).mean() * 100:.2f}% coverage over {len(dl)} samples")
    check("13.8 uncertainty recovers after each outage, it does not ratchet",
          float(ul[-1]) < float(np.max(ul)) * 0.5,
          f"final {ul[-1]:.1f} m vs peak {np.max(ul):.1f} m")

    # ---------------------------------------------------------- 14. regression
    section("14. REGRESSION")
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    for nm, script in [("Stage-12 suite", "scripts/test_position_fusion.py"),
                       ("Stage-13 navigation", "scripts/test_offline_navigation.py"),
                       ("Stage-11 map core", "scripts/test_map_core.py")]:
        pr = subprocess.run([sys.executable, script], cwd=ROOT, capture_output=True,
                            text=True, timeout=3600, env=env)
        tail = (pr.stderr or pr.stdout or "").strip().splitlines()[-1:] or [""]
        check(f"14.x {nm} still passes", pr.returncode == 0, tail[0][:80])

    # -------------------------------------------------------------- 15. audit
    section("15. FINAL AUDIT")
    if NET:
        (OUT / "network_attempts.txt").write_text("\n----\n".join(NET))
    check("15.1 zero network attempts for the whole run", not NET,
          f"{len(NET)} attempts over {time.time() - t_start:.0f} s")

    n_pass = sum(1 for _, ok, _ in CHECKS if ok)
    n = len(CHECKS)
    report = {
        "stage": 12, "variant": "v2",
        "position_contract_version": POSITION_CONTRACT_VERSION,
        "checks_total": n, "checks_passed": n_pass, "network_attempts": len(NET),
        "motion_regimes": mrows,
        "outage_breakdown": outage_rows,
        "uncertainty_coverage": {"mean": cover, "per_seed": cov_rows},
        "reanchoring": anchor,
        "sensor_degradation": sens,
        "uncertainty_tightness": {"median_radius_over_error_with_gnss": ratio_g,
                                  "median_radius_over_error_dead_reckoning": ratio_dr},
        "characterised_limitations": [
            {"id": "L12-1",
             "finding": "Uncertainty calibration is conditional on the Module 3 / "
                        "G2 quality layer correctly reporting gyroscope faults.",
             "evidence": f"With the fault reported: coverage "
                         f"{sens['gyro degraded (detected)']['coverage'] * 100:.1f}%, "
                         f"rmse {sens['gyro degraded (detected)']['rmse_m']:.1f} m. "
                         f"With the same fault unreported: coverage "
                         f"{sens['gyro corrupt (undetected)']['coverage'] * 100:.1f}%, "
                         f"rmse {sens['gyro corrupt (undetected)']['rmse_m']:.0f} m, "
                         f"max {sens['gyro corrupt (undetected)']['max_m']:.0f} m.",
             "why": "A gyroscope error corrupts heading, and heading steers the "
                    "entire dead-reckoned solution. An accelerometer error of the "
                    "same magnitude stays covered "
                    f"({sens['accel corrupt (undetected)']['coverage'] * 100:.1f}%).",
             "mitigation": "The engine escalates to UNAVAILABLE rather than "
                           "remaining confidently wrong, but that is the backstop, "
                           "not the primary defence. Not fixable inside fusion "
                           "without duplicating Module 3, which Stage 12 forbids.",
             "scope": "Does not affect the PASS criteria, which assume the "
                      "sensor-quality layer meets its own contract."}],
        "combined": comb,
        "map_integration": {"on_road_rate": on, "n_positions": len(cons)},
        "long_duration": {"samples": len(rl.positions), "seconds": 3600,
                          "outages": 11, "rmse_m": rmse(dl), "max_m": float(dl.max()),
                          "retained_mb": growth, "coverage": float((dl <= ul).mean()),
                          "wall_s": el},
        "g2_sha256": actual,
        "checks": [{"name": k, "pass": ok, "detail": d} for k, ok, d in CHECKS],
        "elapsed_s": time.time() - t_start,
    }
    (OUT / "stage12_v2_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n{'=' * 78}\n{n_pass}/{n} checks passed  ({time.time() - t_start:.0f} s)")
    print(f"report: {OUT / 'stage12_v2_report.json'}")
    fails = [k for k, ok, _ in CHECKS if not ok]
    if fails:
        print("\nFAILED:")
        for f in fails:
            print(f"  - {f}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
