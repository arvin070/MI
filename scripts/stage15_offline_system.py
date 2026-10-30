#!/usr/bin/env python3
"""Stage 15 -- complete offline system: integration, long replay, resources.

    .venv/bin/python -m scripts.stage15_offline_system

Runs the integration suite and a long end-to-end replay of *recorded* IO-VNBD
sensor data -- real accelerometer, gyroscope, magnetometer and GNSS -- through
the whole stack, with the socket layer disabled for the entire process. Measures
latency, CPU, memory, storage growth and timing drift, and checks for sample
loss and database corruption.

Power methodology is inherited from Stage 6 unchanged: this host exposes no
usable RAPL or battery counter, so CPU-seconds per sample are reported and no
joule figure is invented.
"""
from __future__ import annotations

import json
import os
import resource
import socket
import sqlite3
import subprocess
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results/stage15"
TRIP = "Vta1a"
TARGET_SAMPLES = 108_000          # 3 hours at 10 Hz
PAGE = os.sysconf("SC_PAGE_SIZE")


def disable_network():
    """Block the socket layer for this process, as Stage 11 does."""
    def deny(*a, **k):
        raise OSError("network access is disabled for the Stage 15 run")
    socket.socket.connect = deny
    socket.socket.connect_ex = deny
    socket.socket.sendto = deny
    socket.create_connection = deny
    socket.getaddrinfo = deny
    socket.gethostbyname = deny


def rss_mib():
    return int(Path("/proc/self/statm").read_text().split()[1]) * PAGE / 2**20


def cpu_seconds():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def load_trip():
    """Recorded sensors for one trip: IMU at 10 Hz, GNSS where the fix changes."""
    from data.io_vnbd_loader import discover_trips, load_phone_csv
    from maps.location import haversine_m
    ref = [x for x in discover_trips("raw") if x.trip_id == TRIP][0]
    ph, _ = load_phone_csv(ref.phone_csv)
    c = {k: ph[k].to_numpy(float) for k in
         ("t", "lat", "lon", "ax", "ay", "az", "gx", "gy", "gz",
          "mx", "my", "mz", "gnss_speed", "gnss_acc", "gnss_bearing")}
    ok = np.isfinite(c["t"]) & np.isfinite(c["ax"]) & np.isfinite(c["gx"])
    c = {k: v[ok] for k, v in c.items()}
    # A fix is a fix only when the receiver reported a new position; the log
    # holds the previous one at the IMU rate in between (Stage 11 finding).
    moved = np.r_[True, [haversine_m(c["lat"][i], c["lon"][i], c["lat"][i + 1],
                                     c["lon"][i + 1]) > 1e-9
                         for i in range(len(c["lat"]) - 1)]]
    c["new_fix"] = moved & np.isfinite(c["lat"]) & (np.abs(c["lat"]) > 1e-6)
    mag = np.sqrt(c["mx"] ** 2 + c["my"] ** 2 + c["mz"] ** 2)
    c["mag_norm"] = mag
    # The platform owns magnetometer trust; a plausible field magnitude is the
    # only evidence available offline, so that is the gate used here.
    c["mag_trusted"] = np.isfinite(mag) & (mag > 10) & (mag < 100)
    return c


def replay(metrics):
    from data.preprocessing import BiasEstimate
    from maps.location import FixSource, LocationFix
    from system.build import build_system

    d = load_trip()
    n_src = len(d["t"])
    t0_src = d["t"][0]
    OUT.mkdir(parents=True, exist_ok=True)
    db = OUT / "replay.sqlite"
    if db.exists():
        for p in (db, db.with_suffix(".sqlite-wal"), db.with_suffix(".sqlite-shm")):
            p.unlink(missing_ok=True)

    cal = BiasEstimate(np.zeros(3), 0.0, 30, True)
    sysm = build_system(db, cal, batch_size=50, flush_interval_s=2.0)
    sysm.startup()
    T0 = 1_700_000_000.0
    trip = sysm.start_trip(T0)

    lat_ns, rss, store = [], [], []
    cpu0, wall0 = cpu_seconds(), time.perf_counter()
    gnss_in = 0
    passes = int(np.ceil(TARGET_SAMPLES / n_src))
    i = 0
    for p in range(passes):
        base = p * n_src * 0.1
        for k in range(n_src):
            if i >= TARGET_SAMPLES:
                break
            t = T0 + base + (d["t"][k] - t0_src)
            if d["new_fix"][k]:
                acc = d["gnss_acc"][k]
                spd = d["gnss_speed"][k]
                brg = d["gnss_bearing"][k]
                sysm.push_gnss(LocationFix(
                    float(d["lat"][k]), float(d["lon"][k]), float(t),
                    accuracy_m=float(acc) if np.isfinite(acc) and 0 <= acc < 1e6 else None,
                    speed_mps=float(spd) if np.isfinite(spd) and 0 <= spd <= 150 else None,
                    heading_deg=float(brg % 360.0) if np.isfinite(brg) else None,
                    source=FixSource.GNSS), now=float(t))
                gnss_in += 1
            s = time.perf_counter_ns()
            sysm.push_imu(float(t), [d["ax"][k], d["ay"][k], d["az"][k]],
                          [d["gx"][k], d["gy"][k], d["gz"][k]],
                          calibrated_mag=[d["mx"][k], d["my"][k], d["mz"][k]],
                          mag_trusted=bool(d["mag_trusted"][k]),
                          declination_deg=0.0)
            lat_ns.append(time.perf_counter_ns() - s)
            i += 1
            if i % 27_000 == 0 or i == 10:
                rss.append({"samples": i, "mib": rss_mib()})
                store.append({"samples": i, "db_bytes": db.stat().st_size,
                              "wal_bytes": db.with_suffix(".sqlite-wal").stat().st_size
                              if db.with_suffix(".sqlite-wal").exists() else 0})
                print(json.dumps({"progress": i, "rss_mib": round(rss[-1]["mib"], 1)}),
                      flush=True)
        if i >= TARGET_SAMPLES:
            break
    end_t = T0 + (i - 1) * 0.1
    sysm.complete(end_t + 0.1)
    wall = time.perf_counter() - wall0
    cpu = cpu_seconds() - cpu0

    st = sysm.status()
    summary = sysm.summary(trip)
    con = sqlite3.connect(db)
    durable = con.execute("select count(*) from samples where trip_id=?",
                          (trip,)).fetchone()[0]
    preds = con.execute("select count(*) from predictions where trip_id=?",
                        (trip,)).fetchone()[0]
    integrity = con.execute("pragma integrity_check").fetchone()[0]
    span = con.execute("select min(timestamp_us),max(timestamp_us) from samples "
                       "where trip_id=?", (trip,)).fetchone()
    con.close()
    audit = sysm.recorder.audit(trip)
    sysm.shutdown()

    a = np.array(lat_ns, float) / 1e6
    expected_span_us = round((i - 1) * 0.1 * 1e6)
    metrics["replay"] = {
        "source_trip": TRIP, "source_rows": int(n_src), "passes": passes,
        "input_samples": i, "durable_samples": int(durable),
        "sample_loss": int(i - durable),
        "predictions_recorded": int(preds),
        "gnss_fixes_in": gnss_in,
        "simulated_hours": i * 0.1 / 3600,
        "wall_seconds": wall, "cpu_seconds": cpu,
        "cpu_seconds_per_sample": cpu / max(i, 1),
        "throughput_samples_per_s": i / wall,
        "realtime_factor": (i * 0.1) / wall,
        "latency_ms": {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
                       "p95": float(np.percentile(a, 95)),
                       "p99": float(np.percentile(a, 99)), "max": float(a.max())},
        "rss_checkpoints": rss, "rss_growth_mib": rss[-1]["mib"] - rss[0]["mib"],
        "process_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "storage_checkpoints": store,
        "database_bytes": db.stat().st_size,
        "bytes_per_sample": db.stat().st_size / max(i, 1),
        "integrity_check": integrity,
        "audit": {"ok": audit["ok"], "scanned": audit["scanned_samples"],
                  "errors": audit["error_count"]},
        "timing_drift_us": int(abs((span[1] - span[0]) - expected_span_us)),
        "summary": summary, "status": st,
    }
    return metrics["replay"]


def fusion_states(metrics):
    """Positioning-mode coverage, and where dead reckoning is actually available.

    Fusion will only dead-reckon while G2's reliability gate certifies the IMU
    stream as RELIABLE. On recorded driving that is a minority of samples, so the
    outage is placed inside a window where the precondition holds -- and the
    fraction of the trip where it holds is reported, because that is the number
    that decides how much of a real outage this leg can cover.
    """
    from collections import Counter
    from data.preprocessing import BiasEstimate
    from maps.location import FixSource, LocationFix
    from system.build import build_system
    import tempfile

    d = load_trip()
    n = min(len(d["t"]), 25_000)
    T0 = 1_700_000_000.0
    t0 = d["t"][0]
    tmp = Path(tempfile.mkdtemp(prefix="states_", dir=OUT))

    def run(outage=None, limit=n, collect=True):
        import math
        sysm = build_system(tmp / f"s{outage}.sqlite",
                            BiasEstimate(np.zeros(3), 0.0, 30, True),
                            region_id="__none__")
        sysm.startup()
        c, gate, good = Counter(), Counter(), np.zeros(limit, bool)
        track = {"age": [None] * limit, "radius": [float("inf")] * limit,
                 "state": [None] * limit}
        for k in range(limit):
            t = T0 + (d["t"][k] - t0)
            inside = outage is not None and outage[0] <= k < outage[1]
            if d["new_fix"][k] and not inside:
                sysm.push_gnss(LocationFix(float(d["lat"][k]), float(d["lon"][k]),
                                           float(t), accuracy_m=5.0,
                                           source=FixSource.GNSS), now=float(t))
            sysm.push_imu(float(t), [d["ax"][k], d["ay"][k], d["az"][k]],
                          [d["gx"][k], d["gy"][k], d["gz"][k]],
                          calibrated_mag=[d["mx"][k], d["my"][k], d["mz"][k]],
                          mag_trusted=bool(d["mag_trusted"][k]), declination_deg=0.0)
            f = sysm.position.fusion
            good[k] = f.imu_good
            q = sysm.tap.last
            if q is not None:
                gate[q.state] += 1
            o = sysm.position.map.current()
            if o is not None:
                track["state"][k] = str(getattr(o.state, "value", o.state))
                track["age"][k] = o.gnss_age_s
                C = f.P[:2, :2] + np.eye(2) * f.outage_floor
                track["radius"][k] = math.sqrt(5.991 * float(np.linalg.eigvalsh(C)[-1]))
                if collect:
                    phase = "outage" if inside else "gnss"
                    c[f"{phase}:{track['state'][k]}"] += 1
        sysm.shutdown()
        return c, gate, good, track

    # 1. survey: when is the stream certified, and when is the filter fresh
    #    enough that dead reckoning is even permitted? Both must hold, and the
    #    second is the binding one: uncertainty must still be under the 200 m
    #    limit when the fix is lost.
    _, gate, good, track = run(outage=None, collect=False)
    runs, cur = [], 0
    for v in good:
        cur = cur + 1 if v else 0
        runs.append(cur)
    runs = np.array(runs)
    end = int(np.argmax(runs))
    longest = int(runs[end])

    ready = [k for k in range(len(good))
             if good[k] and track["age"][k] is not None
             and track["age"][k] <= 0.5 and track["radius"][k] <= 60.0]
    o_start = ready[len(ready) // 2] if ready else end - longest + 1
    outage = (o_start, o_start + 200)
    counts, _, _, otrack = run(outage=outage,
                               limit=min(n, outage[1] + 600))

    # how long dead reckoning actually holds once the fix is lost
    dr = [k - o_start for k in range(o_start, min(outage[1], len(otrack["state"])))
          if otrack["state"][k] == "DEAD_RECKONING"]
    dr_horizon_s = (max(dr) - min(dr) + 1) * 0.1 if dr else 0.0

    total_gate = sum(gate.values()) or 1
    metrics["fusion_states"] = {
        "samples_surveyed": int(n),
        "gate_states": {str(k): int(v) for k, v in gate.items()},
        "gate_reliable_fraction": gate.get("RELIABLE", 0) / total_gate,
        "imu_good_fraction": float(good.mean()),
        "longest_dr_capable_window_samples": longest,
        "longest_dr_capable_window_s": longest * 0.1,
        "mag_trusted_fraction": float(np.mean(d["mag_trusted"][:n])),
        "outage": {"start_sample": int(outage[0]),
                   "length_samples": outage[1] - outage[0],
                   "length_s": (outage[1] - outage[0]) * 0.1,
                   "started_from_fresh_fix": bool(ready)},
        "dead_reckoning_horizon_s": dr_horizon_s,
        "counts": dict(counts),
        "dead_reckoning_during_outage": counts.get("outage:DEAD_RECKONING", 0),
    }
    return metrics["fusion_states"]


def main() -> int:
    disable_network()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    metrics = {"stage": "stage15",
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "network_disabled": True}

    from system.build import verify_frozen
    metrics["frozen"] = verify_frozen()
    print(f"[0] frozen release: {metrics['frozen']['checked']} artifacts, "
          f"{len(metrics['frozen']['mismatched'])} mismatched, "
          f"checkpoint_frozen={metrics['frozen']['checkpoint_frozen']}")

    print("[1] integration tests (sockets already disabled in this process)")
    from scripts.test_offline_system import SystemTests
    buf = []

    class Stream:
        def write(self, s): buf.append(s)
        def flush(self): pass

    suite = unittest.TestLoader().loadTestsFromTestCase(SystemTests)
    res = unittest.TextTestRunner(stream=Stream(), verbosity=2).run(suite)
    (OUT / "tests.txt").write_text("".join(buf))
    metrics["tests"] = {"run": res.testsRun,
                        "failures": len(res.failures), "errors": len(res.errors),
                        "ok": res.wasSuccessful()}
    print(f"    {res.testsRun} tests, {len(res.failures)} failures, "
          f"{len(res.errors)} errors -> {'OK' if res.wasSuccessful() else 'FAILED'}")
    for t, tb in res.failures + res.errors:
        print(f"      {t}\n{tb[-500:]}")

    print("[2] positioning-mode coverage on recorded sensors")
    f = fusion_states(metrics)
    print(f"    G2 gate over {f['samples_surveyed']:,} recorded samples: "
          f"{json.dumps(f['gate_states'])}")
    print(f"    stream certified RELIABLE on {100*f['gate_reliable_fraction']:.1f}% "
          f"of samples; fusion imu_good on {100*f['imu_good_fraction']:.1f}%; "
          f"longest dead-reckoning-capable window {f['longest_dr_capable_window_s']:.1f} s")
    print(f"    {f['outage']['length_s']:.0f} s outage from a fresh fix "
          f"(sample {f['outage']['start_sample']}) -> dead reckoning on "
          f"{f['dead_reckoning_during_outage']} samples, holding for "
          f"{f['dead_reckoning_horizon_s']:.1f} s before the 200 m limit")
    print(f"    {json.dumps(f['counts'])}")

    print(f"[3] long replay: {TARGET_SAMPLES:,} recorded samples through the full stack")
    r = replay(metrics)
    print(f"    {r['input_samples']:,} in -> {r['durable_samples']:,} durable "
          f"(loss {r['sample_loss']}), {r['predictions_recorded']:,} predictions")
    print(f"    {r['simulated_hours']:.2f} h simulated in {r['wall_seconds']:.0f} s "
          f"({r['realtime_factor']:.0f}x realtime), CPU {r['cpu_seconds']:.0f} s")
    print(f"    latency p50 {r['latency_ms']['p50']:.3f} ms, p99 "
          f"{r['latency_ms']['p99']:.3f} ms, max {r['latency_ms']['max']:.1f} ms")
    print(f"    RSS {r['rss_checkpoints'][0]['mib']:.1f} -> "
          f"{r['rss_checkpoints'][-1]['mib']:.1f} MiB "
          f"(growth {r['rss_growth_mib']:+.1f}), peak {r['process_peak_mib']:.0f} MiB")
    print(f"    database {r['database_bytes']/1e6:.0f} MB "
          f"({r['bytes_per_sample']:.0f} B/sample), integrity {r['integrity_check']}, "
          f"audit ok={r['audit']['ok']} errors={r['audit']['errors']}")
    print(f"    timing drift {r['timing_drift_us']} us")

    s = r["summary"]
    checks = {
        "frozen_release_untouched": metrics["frozen"]["ok"]
        and metrics["frozen"]["checkpoint_frozen"],
        "integration_tests_pass": metrics["tests"]["ok"],
        "no_sample_loss": r["sample_loss"] == 0,
        "every_sample_has_a_prediction":
            r["predictions_recorded"] == r["input_samples"],
        "database_intact": r["integrity_check"] == "ok" and r["audit"]["ok"],
        "no_timing_drift": r["timing_drift_us"] == 0,
        "memory_growth_bounded": r["rss_growth_mib"] < 25,
        "faster_than_realtime": r["realtime_factor"] > 1.0,
        "system_not_degraded": r["status"]["health"]["degraded"] == [],
        "trip_completed": s["state"] == "COMPLETED",
        "positions_recorded": s["valid_position_count"] > 0,
        "dead_reckoning_reached_during_outage":
            metrics["fusion_states"]["dead_reckoning_during_outage"] > 0,
    }
    metrics["verdict_checks"] = checks
    metrics["runtime_s"] = round(time.time() - t0, 1)
    metrics["pass"] = all(checks.values())
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    write_report(metrics)

    print("\n" + "=" * 64)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print("=" * 64)
    print(f"\nartifacts -> {OUT}")
    print("\nSTAGE 15 PASS — COMPLETE OFFLINE SYSTEM VERIFIED" if metrics["pass"]
          else "\nSTAGE 15 FAIL — OFFLINE SYSTEM INTEGRATION NOT VERIFIED")
    return 0 if metrics["pass"] else 1


def write_report(m):
    r, s = m["replay"], m["replay"]["summary"]
    f = m["fusion_states"]
    L = ["# Stage 15 — complete offline system", "",
         "```",
         "sensors + calibration + quality -> fusion.OfflinePositionPipeline",
         "        (frozen G2 + reliability gate run inside it, per sample)",
         "offline maps + routing          -> navigation.OfflineNavigator",
         "durable persistence             -> trips.TripRecorder -> SQLite (WAL)",
         "                       all coordinated by system.OfflineSystem",
         "```", "",
         f"Replay of recorded trip `{r['source_trip']}` — real accelerometer, "
         f"gyroscope, magnetometer and GNSS — with the socket layer disabled for "
         f"the whole process.", "",
         "## End-to-end replay", "", "| | |", "|---|---:|",
         f"| samples in → durable | {r['input_samples']:,} → {r['durable_samples']:,} |",
         f"| **sample loss** | **{r['sample_loss']}** |",
         f"| predictions recorded | {r['predictions_recorded']:,} |",
         f"| GNSS fixes consumed | {r['gnss_fixes_in']:,} |",
         f"| simulated | {r['simulated_hours']:.2f} h |",
         f"| wall / CPU | {r['wall_seconds']:.0f} s / {r['cpu_seconds']:.0f} s |",
         f"| realtime factor | {r['realtime_factor']:.0f}× |",
         f"| latency p50 / p95 / p99 | {r['latency_ms']['p50']:.3f} / "
         f"{r['latency_ms']['p95']:.3f} / {r['latency_ms']['p99']:.3f} ms |",
         f"| CPU per sample | {1e3*r['cpu_seconds_per_sample']:.3f} ms |",
         f"| RSS growth | {r['rss_growth_mib']:+.1f} MiB (peak {r['process_peak_mib']:.0f}) |",
         f"| database | {r['database_bytes']/1e6:.0f} MB "
         f"({r['bytes_per_sample']:.0f} B/sample) |",
         f"| integrity / audit | {r['integrity_check']} / "
         f"{r['audit']['errors']} errors over {r['audit']['scanned']:,} samples |",
         f"| timing drift | {r['timing_drift_us']} µs |", "",
         "Power methodology is unchanged from Stage 6: this host exposes no usable "
         "RAPL or battery counter, so CPU-seconds are reported and no joule figure "
         "is invented.", "",
         "## Trip summary", "", "| | |", "|---|---:|",
         f"| state | {s['state']} |",
         f"| samples / valid positions | {s['sample_count']:,} / "
         f"{s['valid_position_count']:,} |",
         f"| distance | {s['distance_m']/1000:.1f} km |",
         f"| active duration | {s['active_duration_s']/3600:.2f} h |",
         f"| average speed | {(s['average_speed_mps'] or 0):.2f} m/s |",
         f"| predictions by gate state | {json.dumps(s['prediction_state_counts'])} |",
         f"| model mean speed / sigma | "
         f"{(s['model_mean_speed_mps'] or 0):.2f} / {(s['model_mean_sigma'] or 0):.2f} |",
         "",
         "## Positioning modes on recorded sensors", "",
         f"Magnetometer plausible on {100*f['mag_trusted_fraction']:.1f}% of samples.",
         "",
         f"**Dead reckoning is gated by G2's reliability state.** Over "
         f"{f['samples_surveyed']:,} recorded samples the gate rated "
         f"{json.dumps(f['gate_states'])}; only **"
         f"{100*f['gate_reliable_fraction']:.1f}%** were RELIABLE, and fusion only "
         f"dead-reckons while the stream is RELIABLE, so `imu_good` held on "
         f"{100*f['imu_good_fraction']:.1f}% of samples. The longest continuous "
         f"dead-reckoning-capable window in this trip was "
         f"**{f['longest_dr_capable_window_s']:.1f} s**. A "
         f"{f['outage']['length_s']:.0f} s outage starting from a fresh fix "
         f"produced the transitions below. Dead reckoning held for "
         f"**{f['dead_reckoning_horizon_s']:.1f} s** before position uncertainty "
         f"crossed the filter's 200 m limit and the state fell to DEGRADED.", "",
         "| phase:state | samples |", "|---|---:|"]
    for k, v in sorted(f["counts"].items()):
        L.append(f"| {k} | {v:,} |")
    L += ["", "## Tests", "",
          f"`scripts/test_offline_system.py` — **{m['tests']['run']} tests, "
          f"{m['tests']['failures']} failures, {m['tests']['errors']} errors**, run "
          f"inside this socket-disabled process.", ""]
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
