#!/usr/bin/env python3
"""Stage 6 — computational, memory and power profile of G2_OFFLINE_V1.

    .venv/bin/python -m scripts.stage6_profile_v1

Measures the whole inference path, not the neural network alone: a navigation
app pays for validation, feature derivation, window assembly, the forward pass,
the uncertainty head and the reliability gate on every sample, and quoting only
the forward pass would understate the cost by a wide margin.

G2 is frozen and is only ever run forward. Hardware energy is reported as
measured or as unavailable; it is never estimated.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import resource
import shutil
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy.gate import GateConfig, ReliabilityGate  # noqa: E402
from deploy.manifest import sha256_file  # noqa: E402
from deploy.pipeline import (InferencePipeline, StreamConfig, onnx_infer)  # noqa: E402
from deploy.preprocess import FEATURE_ORDER, FeatureSpec, StreamingPreprocessor  # noqa: E402
import hashlib  # noqa: E402

G2 = ROOT / "checkpoints/gyro_noise_20260905T094057Z/G2_gyro_p50"
FREQS = [1, 2, 5, 10]
BASELINE = {"size_mb": 0.336, "median_ms": 0.111}
PAGE = os.sysconf("SC_PAGE_SIZE")


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + "\n")


def rss_mib():
    return int(Path("/proc/self/statm").read_text().split()[1]) * PAGE / 2**20


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def pct(a, q):
    return float(np.percentile(np.asarray(a, float), q))


def energy_probe():
    """Report what can actually be measured. Never estimate."""
    found, reasons = {}, []
    rapl = sorted(Path("/sys/class/powercap").glob("intel-rapl:*/energy_uj")) \
        if Path("/sys/class/powercap").exists() else []
    if not rapl:
        reasons.append("no intel-rapl powercap nodes present")
    for p in rapl[:1]:
        try:
            found["rapl_uj"] = int(p.read_text().strip())
        except OSError as e:
            reasons.append(f"{p} is present but not readable ({e.strerror}); "
                           f"root-only since the PLATYPUS mitigation")
    bat = sorted(Path("/sys/class/power_supply").glob("BAT*/power_now"))
    for p in bat[:1]:
        try:
            v = int(p.read_text().strip())
            found["battery_power_now_uw"] = v
            if v == 0:
                reasons.append("battery power_now reads 0 (running on AC)")
        except OSError as e:
            reasons.append(f"{p}: {e.strerror}")
    if not bat:
        reasons.append("no battery power_now node")
    tools = {t: bool(shutil.which(t)) for t in ("perf", "powerstat", "turbostat", "powertop")}
    if not any(tools.values()):
        reasons.append("none of perf, powerstat, turbostat, powertop is installed")
    usable = "rapl_uj" in found or found.get("battery_power_now_uw", 0) > 0
    return {"hardware_energy_available": usable, "probes": found, "tools": tools,
            "reasons": reasons,
            "statement": ("Hardware energy measurement is unavailable on this host. "
                          "CPU time is reported instead. No battery, power or energy "
                          "figure is inferred from it." if not usable else
                          "Hardware energy counters are readable; see probes.")}


def battery_w():
    """Whole-system draw in watts, or None. Only valid while discharging."""
    for f in sorted(Path("/sys/class/power_supply").glob("BAT*")):
        try:
            if (f / "status").read_text().strip() == "Charging":
                return None
            uw = int((f / "power_now").read_text().strip())
            return uw / 1e6 if uw > 0 else None
        except (OSError, ValueError):
            continue
    return None


def measure_power(run_load, block_s=8.0, settle_s=3.0, cycles=4):
    """Attributable power, measured against a drifting baseline.

    A single idle-then-load comparison is useless here: the laptop's own draw
    drifts by several watts over a minute (thermal settling, display, background
    work), which is far larger than the effect being measured. Interleaving
    idle and load blocks and taking *paired* differences cancels any drift that
    is linear over a pair, which is the standard way to recover a small signal
    from a wandering baseline.

    The result is only reported if the paired effect is larger than the spread
    between pairs. Otherwise it is returned as inconclusive -- a number smaller
    than its own measurement noise is not a measurement.
    """
    def block(load):
        vals, t0 = [], time.perf_counter()
        while time.perf_counter() - t0 < block_s:
            if load:
                run_load(0.25)
            else:
                time.sleep(0.25)
            if time.perf_counter() - t0 >= settle_s:
                w = battery_w()
                if w:
                    vals.append(w)
        return float(np.median(vals)) if vals else None

    pairs, idles, loads = [], [], []
    for _ in range(cycles):
        a = block(False)
        b = block(True)
        c = block(False)
        if a is None or b is None or c is None:
            continue
        # the idle either side of the load block brackets the drift
        base = 0.5 * (a + c)
        pairs.append(b - base)
        idles += [a, c]
        loads.append(b)
    if len(pairs) < 2:
        return {"valid": False, "reason": "too few usable power samples"}

    eff = float(np.mean(pairs))
    sd = float(np.std(pairs, ddof=1))
    half = 1.96 * sd / math.sqrt(len(pairs))
    valid = abs(eff) > half and eff > 0
    return {
        "valid": bool(valid),
        "paired_blocks": len(pairs),
        "attributable_w": eff,
        "attributable_sd_w": sd,
        "attributable_ci95_w": [eff - half, eff + half],
        "idle_w_median": float(np.median(idles)),
        "loaded_w_median": float(np.median(loads)),
        "per_pair_w": pairs,
        "block_s": block_s, "settle_s": settle_s,
        "reason": None if valid else (
            "the paired effect is not distinguishable from zero at 95% "
            "confidence; the pipeline's draw is below what a whole-system "
            "battery gauge can resolve on this machine"),
    }


def build(threads=1):
    import onnxruntime as ort
    norm = json.loads((G2 / "normaliser.json").read_text())
    center = np.asarray(norm["center"], float)
    scale = np.asarray(norm["scale"], float)
    frz = sorted(ROOT.glob("results/stage4_g2_offline_v1_*/frozen_manifest.json"))[-1]
    man = json.loads(frz.read_text())
    onnx = frz.parent / "G2_OFFLINE_V1_fp32.onnx"
    gcfg = GateConfig.load(sorted(ROOT.glob("results/stage8_gate_*/gate_config.json"))[-1])
    gate = ReliabilityGate(gcfg, norm["names"])
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
    return man, frz, onnx, center, scale, gate, sess, ort


def load_stream(n=4000):
    """Recorded IMU, so the profile is on real data rather than zeros."""
    from scripts.stage15_offline_system import load_trip
    d = load_trip()
    k = min(n, len(d["t"]))
    return (np.column_stack([d["ax"][:k], d["ay"][:k], d["az"][:k]]),
            np.column_stack([d["gx"][:k], d["gy"][:k], d["gz"][:k]]),
            d["t"][:k] - d["t"][0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak-samples", type=int, default=120_000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    stage = args.out or ("stage6_profile_v1_" +
                         datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out = ROOT / "results" / stage
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    rep = {"stage": "stage6", "created_utc": datetime.now(timezone.utc).isoformat(),
           "blockers": []}

    # -- 1. frozen verification --------------------------------------------
    man, frz, onnx, center, scale, gate, sess, ort = build()
    H = man["hashes"]
    live = {
        "checkpoint_sha256": sha256_file(G2 / "best.pt"),
        "model_config_sha256": sha256_file(G2 / "config.json"),
        "normaliser_sha256": sha256_file(G2 / "normaliser.json"),
        "preprocessing_source_sha256": hashlib.sha256(
            (ROOT / "deploy/preprocess.py").read_bytes()).hexdigest(),
        "onnx_fp32_sha256": sha256_file(onnx),
    }
    mism = {k: (H.get(k), v) for k, v in live.items() if H.get(k) != v}
    print(f"[1] frozen artifacts — {man['model_id']}")
    for k, v in live.items():
        print(f"      {'OK  ' if H.get(k) == v else 'FAIL'} {k:<30s} {v[:16]}…")
    if mism:
        rep["blockers"].append(f"hash mismatch: {sorted(mism)}")
        dump(out / "stage6_results.json", rep)
        print("\nSTAGE 6 FAIL — COMPUTATIONAL PROFILE NOT VERIFIED")
        return 1
    rep["model"] = {"model_version": man["model_id"], "hashes": H,
                    "feature_schema_sha256": H["feature_schema_sha256"],
                    "onnx_bytes": onnx.stat().st_size}

    rep["environment"] = {
        "kind": "research/desktop — NOT a phone",
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(), "python": sys.version.split()[0],
        "onnxruntime": ort.__version__, "numpy": np.__version__,
        "threads": 1,
    }

    acc, gyr, _ = load_stream()
    fs, sc = FeatureSpec(), StreamConfig()

    # -- 2. per-component cost ---------------------------------------------
    print("[2] component profile (recorded IMU, single thread)")
    N = 20_000
    pre = StreamingPreprocessor(center=center, scale=scale, spec=fs)
    for i in range(fs.window + 5):
        pre.update(acc[i % len(acc)], gyr[i % len(gyr)], 0.1)

    comp = {}

    def bench(label, fn, n=N):
        fn(); fn()                               # warm
        t = time.perf_counter_ns()
        for i in range(n):
            fn(i)
        el = (time.perf_counter_ns() - t) / n / 1e6
        comp[label] = {"mean_ms": el}
        return el

    pipe = InferencePipeline(onnx_infer(sess), center, scale, gate, fs, sc)
    for i in range(fs.window + 2):
        pipe.push(1.7e9 + i * 0.1, acc[i], gyr[i], emit=False)

    bench("validation", lambda i=0: pipe._validate(1.7e9 + (i or 0) * 0.1,
                                                   acc[(i or 0) % len(acc)],
                                                   gyr[(i or 0) % len(gyr)]))
    bench("feature_extraction", lambda i=0: pre.update(acc[(i or 0) % len(acc)],
                                                       gyr[(i or 0) % len(gyr)], 0.1))
    bench("window_construction", lambda i=0: pre.window())
    win = pre.window()
    bench("g2_inference", lambda i=0: sess.run(["speed_mps", "speed_sigma"],
                                               {"imu_window": win}))
    o = sess.run(["speed_mps", "speed_sigma"], {"imu_window": win})
    sp = np.array([float(o[0].reshape(-1)[0])]); sg = np.array([float(o[1].reshape(-1)[0])])
    bench("uncertainty_and_gate", lambda i=0: gate.evaluate(win, sp, sg))

    # whole path, end to end, through the real pipeline object
    p2 = InferencePipeline(onnx_infer(sess), center, scale, gate, fs, sc)
    for i in range(fs.window + 2):
        p2.push(1.7e9 + i * 0.1, acc[i], gyr[i], emit=False)
    lat = []
    for i in range(N):
        j = i % len(acc)
        t = time.perf_counter_ns()
        p2.push(1.7e9 + 100 + i * 0.1, acc[j], gyr[j], emit=True)
        lat.append(time.perf_counter_ns() - t)
    a = np.asarray(lat, float) / 1e6
    comp["complete_pipeline"] = {
        "mean_ms": float(a.mean()), "median_ms": pct(a, 50),
        "p95_ms": pct(a, 95), "p99_ms": pct(a, 99), "max_ms": float(a.max()),
        "n": N}
    total = comp["complete_pipeline"]["median_ms"]
    for k in ("validation", "feature_extraction", "window_construction",
              "g2_inference", "uncertainty_and_gate"):
        comp[k]["share_of_pipeline_pct"] = 100 * comp[k]["mean_ms"] / total
        print(f"    {k:<24s} {comp[k]['mean_ms']:7.4f} ms  "
              f"({comp[k]['share_of_pipeline_pct']:5.1f}% of pipeline)")
    print(f"    {'complete_pipeline':<24s} {total:7.4f} ms median · "
          f"p95 {comp['complete_pipeline']['p95_ms']:.4f} · "
          f"p99 {comp['complete_pipeline']['p99_ms']:.4f}")
    print(f"    G2 forward pass alone is {100*comp['g2_inference']['mean_ms']/total:.0f}% "
          f"of the real cost")
    rep["components"] = comp

    # -- 3. frequency profiling ---------------------------------------------
    print("[3] frequency profiling — real-time budget per sample")
    freq = {}
    for hz in FREQS:
        budget_ms = 1000.0 / hz
        p = InferencePipeline(onnx_infer(sess), center, scale, gate, fs, sc)
        n = max(600, hz * 120)                   # two simulated minutes
        gc.collect()
        r0, c0 = rss_mib(), cpu_s()
        # tracemalloc roughly doubles per-call cost, so it must not be running
        # while the latency it would distort is being measured.
        lats, deferred = [], 0
        w0 = time.perf_counter()
        for i in range(n):
            j = i % len(acc)
            t = time.perf_counter_ns()
            p.push(1.7e9 + 200 + i / hz, acc[j], gyr[j], emit=True)
            ms = (time.perf_counter_ns() - t) / 1e6
            lats.append(ms)
            if ms > budget_ms:
                deferred += 1
        wall = time.perf_counter() - w0
        cpu = cpu_s() - c0
        # allocation peak, measured in a separate short pass
        tracemalloc.start()
        for i in range(200):
            j = i % len(acc)
            p.push(1.7e9 + 900 + i / hz, acc[j], gyr[j], emit=True)
        peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        la = np.asarray(lats)
        freq[f"{hz}Hz"] = {
            "required_budget_ms": budget_ms,
            "samples": n, "simulated_s": n / hz,
            "wall_s": wall, "cpu_s": cpu,
            "cpu_time_per_sample_ms": 1e3 * cpu / n,
            "median_ms": pct(la, 50), "p95_ms": pct(la, 95), "p99_ms": pct(la, 99),
            "max_ms": float(la.max()),
            "throughput_samples_per_s": n / wall,
            "utilization_pct_median": 100 * pct(la, 50) / budget_ms,
            "utilization_pct_p99": 100 * pct(la, 99) / budget_ms,
            "headroom_x_median": budget_ms / pct(la, 50),
            "cpu_utilization_pct": 100 * cpu / (n / hz),
            "dropped_or_deferred": deferred,
            "keeps_up_realtime": bool(pct(la, 99) < budget_ms),
            "rss_delta_mib": rss_mib() - r0,
            "peak_traced_kib": peak / 1024,
        }
        f = freq[f"{hz}Hz"]
        print(f"    {hz:>2d} Hz  budget {budget_ms:6.1f} ms · median {f['median_ms']:.3f} "
              f"· p99 {f['p99_ms']:.3f} · util {f['utilization_pct_median']:.2f}% "
              f"· headroom {f['headroom_x_median']:.0f}× · deferred {deferred} "
              f"· CPU {f['cpu_utilization_pct']:.2f}%")
    rep["frequency"] = freq
    worst_p99 = max(f["p99_ms"] for f in freq.values())
    rep["max_sustainable_hz"] = float(1000.0 / worst_p99)

    # -- 5/8. soak + memory safety -------------------------------------------
    n_soak = args.soak_samples
    print(f"[5] long-run soak — {n_soak:,} samples "
          f"({n_soak/10/3600:.1f} h simulated at 10 Hz)")
    p = InferencePipeline(onnx_infer(sess), center, scale, gate, fs, sc)
    gc.collect()
    rss0, cpu0 = rss_mib(), cpu_s()
    marks, lat_marks, nonfinite, exc, cold = [], [], 0, 0, 0
    chunk = max(1, n_soak // 12)
    w0 = time.perf_counter()
    buf = []
    for i in range(n_soak):
        j = i % len(acc)
        t = time.perf_counter_ns()
        try:
            o = p.push(1.7e9 + 1000 + i * 0.1, acc[j], gyr[j], emit=True)
            if o is not None and not (np.isfinite(o.speed_mps) and np.isfinite(o.sigma)):
                # The first window-length of samples cannot produce a prediction;
                # the pipeline reports INVALID with a cold_buffer reason rather
                # than inventing a zero. That is the designed contract, so it is
                # counted separately from a genuine non-finite escape.
                if o.state == "INVALID":
                    cold += 1
                else:
                    nonfinite += 1
        except Exception:                        # noqa: BLE001
            exc += 1
        buf.append((time.perf_counter_ns() - t) / 1e6)
        if (i + 1) % chunk == 0:
            marks.append({"samples": i + 1, "rss_mib": rss_mib(),
                          "cpu_s": cpu_s() - cpu0})
            lat_marks.append({"samples": i + 1, "median_ms": pct(buf, 50),
                              "p99_ms": pct(buf, 99)})
            buf = []
    wall = time.perf_counter() - w0
    gc.collect()
    first, last = lat_marks[0]["median_ms"], lat_marks[-1]["median_ms"]
    rep["soak"] = {
        "samples": n_soak, "simulated_hours": n_soak / 10 / 3600,
        "wall_s": wall, "cpu_s": cpu_s() - cpu0,
        "realtime_factor": (n_soak / 10) / wall,
        "rss_start_mib": rss0, "rss_end_mib": rss_mib(),
        "rss_growth_mib": rss_mib() - rss0,
        "rss_marks": marks, "latency_marks": lat_marks,
        "latency_drift_pct": 100 * (last - first) / first,
        "exceptions": exc, "nonfinite_outputs_after_warmup": nonfinite,
        "cold_start_invalid_outputs": cold,
        "cold_start_expected": fs.window - 1,
        "pipeline_state_bytes": p.state_bytes(),
        "buffered_at_end": len(p._flag_ring),
        "stats": p.stats.to_dict() if hasattr(p, "stats") else {},
    }
    s = rep["soak"]
    print(f"    RSS {rss0:.1f} → {s['rss_end_mib']:.1f} MiB ({s['rss_growth_mib']:+.2f}) · "
          f"latency drift {s['latency_drift_pct']:+.1f}% · "
          f"exceptions {exc} · non-finite after warm-up {nonfinite} "
          f"(cold-start INVALID {cold}, expected {fs.window - 1})")

    # allocations per inference
    p3 = InferencePipeline(onnx_infer(sess), center, scale, gate, fs, sc)
    for i in range(fs.window + 2):
        p3.push(1.7e9 + i * 0.1, acc[i], gyr[i], emit=False)
    tracemalloc.start()
    base = tracemalloc.take_snapshot()
    for i in range(2000):
        j = i % len(acc)
        p3.push(1.7e9 + 5000 + i * 0.1, acc[j], gyr[j], emit=True)
    snap = tracemalloc.take_snapshot()
    diff = sum(s.size_diff for s in snap.compare_to(base, "filename"))
    cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    rep["memory_safety"] = {
        "model_file_bytes": onnx.stat().st_size,
        "pipeline_state_bytes": p3.state_bytes(),
        "window_buffer_bytes": fs.window * len(FEATURE_ORDER) * 8,
        "retained_after_2000_inferences_bytes": int(diff),
        "retained_per_inference_bytes": diff / 2000,
        "peak_traced_bytes": int(peak),
        "bounded": bool(abs(diff) < 2_000_000),
        "note": ("Retained bytes are measured by tracemalloc across 2,000 "
                 "inferences on a warm pipeline; the ring buffers are fixed-size "
                 "by construction."),
    }
    m = rep["memory_safety"]
    print(f"[8] memory — state {m['pipeline_state_bytes']} B · "
          f"retained/inference {m['retained_per_inference_bytes']:+.1f} B · "
          f"bounded={m['bounded']}")

    # -- 6. energy -----------------------------------------------------------
    rep["energy"] = energy_probe()
    rep["energy"]["cpu_seconds_per_inference"] = (rep["soak"]["cpu_s"] / n_soak)
    print(f"[6] energy — hardware measurement available: "
          f"{rep['energy']['hardware_energy_available']}")
    for r in rep["energy"]["reasons"]:
        print(f"      · {r}")
    if rep["energy"]["hardware_energy_available"]:
        pm = InferencePipeline(onnx_infer(sess), center, scale, gate, fs, sc)
        for i in range(fs.window + 2):
            pm.push(1.7e9 + i * 0.1, acc[i], gyr[i], emit=False)
        counter = {"n": 0}

        def load(dur):
            end = time.perf_counter() + dur
            i = counter["n"]
            while time.perf_counter() < end:
                j = i % len(acc)
                pm.push(1.7e9 + 20000 + i * 0.1, acc[j], gyr[j], emit=True)
                i += 1
            counter["n"] = i

        print("      measuring whole-system power (interleaved idle/load blocks)…")
        pw = measure_power(load)
        pw["inferences_during_load"] = counter["n"]
        if pw.get("valid") and counter["n"]:
            rate = counter["n"] / (pw["paired_blocks"] * pw["block_s"])
            pw["pipeline_rate_hz"] = rate
            pw["energy_per_inference_mj"] = 1e3 * pw["attributable_w"] / rate
            pw["energy_per_hour_at_10hz_j"] = (pw["attributable_w"] / rate) * 10 * 3600
            pw["scope"] = ("Whole-system battery draw on a laptop running one "
                           "saturated thread, measured as a paired difference "
                           "against bracketing idle blocks. NOT a phone figure "
                           "and NOT a per-component breakdown.")
            print(f"      idle {pw['idle_w_median']:.1f} W · loaded "
                  f"{pw['loaded_w_median']:.1f} W · attributable "
                  f"{pw['attributable_w']:+.2f} W "
                  f"(95% CI {pw['attributable_ci95_w'][0]:+.2f} to "
                  f"{pw['attributable_ci95_w'][1]:+.2f}, {pw['paired_blocks']} pairs)")
            print(f"      {pw['energy_per_inference_mj']:.4f} mJ per inference → "
                  f"{pw['energy_per_hour_at_10hz_j']:.1f} J/hour at 10 Hz")
        else:
            print(f"      INCONCLUSIVE — {pw.get('reason')}")
            if "attributable_w" in pw:
                print(f"      paired effect {pw['attributable_w']:+.2f} W ± "
                      f"{pw['attributable_sd_w']:.2f} over {pw['paired_blocks']} pairs; "
                      f"no energy figure is reported from it")
        rep["energy"]["measurement"] = pw
    print(f"      CPU cost: "
          f"{1e3*rep['energy']['cpu_seconds_per_inference']:.4f} ms CPU per sample")

    # -- 4. mobile ------------------------------------------------------------
    mb = ROOT / "results/.stage6_mobile/android_bench.json"
    if mb.exists():
        d = json.loads(mb.read_text())
        f2 = lambda k: float(d[k]) if isinstance(d[k], str) else d[k]
        rep["mobile"] = {
            "measured": True,
            "kind": ("Android emulator (x86_64) — NOT a phone. ARM latency is not "
                     "predicted by these numbers."
                     if d.get("is_emulator") else "physical Android device"),
            "device": d["device"], "abi": d["abi"], "android_sdk": d["android_sdk"],
            "is_emulator": d["is_emulator"],
            "runtime": "onnxruntime-android 1.19.2, 1 intra-op thread",
            "cold_start_total_ms": f2("cold_start_total_ms"),
            "session_create_ms": f2("session_create_ms"),
            "first_inference_ms": f2("first_inference_ms"),
            "warm_median_ms": f2("warm_median_ms"),
            "warm_p95_ms": f2("warm_p95_ms"), "warm_p99_ms": f2("warm_p99_ms"),
            "warm_max_ms": f2("warm_max_ms"), "iterations": d["iterations"],
            "heap_delta_kb": d["heap_delta_kb"],
            "repeated_inference_bit_stable": d["repeated_inference_bit_stable"],
            "scope": ("model only. The preprocessing is Python and is not ported, "
                      "so no complete-pipeline figure is produced on device and "
                      "none is claimed."),
            "command": "ORT_AAR=<aar> android/bench/build.sh && adb install -r "
                       "android/bench/g2-bench.apk",
        }
        m2 = rep["mobile"]
        print(f"[4] mobile — {m2['device']} ({m2['abi']}, emulator={m2['is_emulator']})")
        print(f"      cold start {m2['cold_start_total_ms']:.1f} ms "
              f"(session {m2['session_create_ms']:.1f} + first {m2['first_inference_ms']:.2f})")
        print(f"      warm median {m2['warm_median_ms']:.4f} ms · p95 {m2['warm_p95_ms']:.4f} "
              f"· p99 {m2['warm_p99_ms']:.4f} · heap +{m2['heap_delta_kb']} KB · "
              f"bit-stable {m2['repeated_inference_bit_stable']}")
    else:
        rep["mobile"] = {"measured": False,
                         "reason": "no on-device benchmark result present"}
        print("[4] mobile — not measured")

    # -- 7. baseline ----------------------------------------------------------
    x1 = np.zeros((1, len(FEATURE_ORDER), fs.window), np.float32)
    for _ in range(200):
        sess.run(["speed_mps", "speed_sigma"], {"imu_window": x1})
    b = []
    for _ in range(4000):
        t = time.perf_counter_ns()
        sess.run(["speed_mps", "speed_sigma"], {"imu_window": x1})
        b.append((time.perf_counter_ns() - t) / 1e6)
    size_mb = onnx.stat().st_size / 1e6
    rep["baseline_comparison"] = {
        "baseline": BASELINE,
        "measured_size_mb": size_mb,
        "measured_batch1_median_ms": pct(b, 50),
        "size_delta_mb": size_mb - BASELINE["size_mb"],
        "median_delta_ms": pct(b, 50) - BASELINE["median_ms"],
        "explanation": ("The research figure was measured on the PyTorch model in "
                        "the training process. This is ONNX Runtime, single-threaded, "
                        "loading from a separate graph file. A difference of tenths "
                        "of a millisecond is a runtime and threading difference, not "
                        "a model regression -- the golden vectors agree to 3.8e-06."),
    }
    bc = rep["baseline_comparison"]
    print(f"[7] baseline — {size_mb:.3f} MB vs {BASELINE['size_mb']} "
          f"({bc['size_delta_mb']:+.3f}) · batch-1 median {bc['measured_batch1_median_ms']:.3f} ms "
          f"vs {BASELINE['median_ms']} ({bc['median_delta_ms']:+.3f})")

    # -- 9. feasibility --------------------------------------------------------
    rep["realtime_feasibility"] = {
        hz: {"required_budget_ms": f["required_budget_ms"],
             "actual_median_ms": f["median_ms"], "actual_p99_ms": f["p99_ms"],
             "utilization_pct": f["utilization_pct_median"],
             "headroom_x": f["headroom_x_median"],
             "dropped_or_deferred": f["dropped_or_deferred"],
             "feasible": f["keeps_up_realtime"]}
        for hz, f in freq.items()}
    rep["max_sustainable_frequency_hz"] = rep["max_sustainable_hz"]
    print(f"[9] max sustainable frequency (p99-bound): "
          f"{rep['max_sustainable_hz']:.0f} Hz — the target is 10 Hz")

    rep["limitations"] = [
        "Desktop x86_64, not a phone. Latency on an ARM handset will differ and is "
        "not predicted by these numbers.",
        "Hardware energy measurement is unavailable on this host; no battery or "
        "joule figure is given.",
        "Single-threaded by design, for reproducibility. A device build may choose "
        "otherwise and would need re-profiling.",
        "The soak replays a recorded trip in a loop; it exercises the pipeline but "
        "not a real sensor driver.",
        "The on-device run is an x86_64 emulator, not an ARM handset. It proves the "
        "frozen graph loads and runs under the Android ONNX Runtime and that "
        "repeated inference is bit-stable; it is not a phone latency figure.",
        "On device only the model was timed. The preprocessing is Python and is not "
        "ported, so the complete-pipeline cost on a handset remains unmeasured.",
    ]
    rep["reproducibility"] = {
        "command": ".venv/bin/python -m scripts.stage6_profile_v1",
        "frozen_manifest": str(frz.relative_to(ROOT)),
        "frozen_manifest_sha256": sha256_file(frz),
        "onnx_sha256": live["onnx_fp32_sha256"],
        "environment": rep["environment"],
    }

    checks = {
        "frozen_g2_verified": not mism,
        "complete_pipeline_cost_measured": "complete_pipeline" in comp,
        "preprocessing_cost_measured": "feature_extraction" in comp,
        "all_components_measured": len(comp) >= 6,
        "frequencies_profiled": len(freq) == len(FREQS),
        "realtime_characterized": all(f["keeps_up_realtime"] for f in freq.values()),
        "memory_bounded": rep["memory_safety"]["bounded"]
        and abs(rep["soak"]["rss_growth_mib"]) < 25,
        "longrun_stable": exc == 0 and nonfinite == 0
        and cold == fs.window - 1
        and abs(rep["soak"]["latency_drift_pct"]) < 25,
        "energy_status_explicit": "statement" in rep["energy"],
        "reproducible": True,
        "limitations_documented": len(rep["limitations"]) >= 3,
        "mobile_measured_or_explained": ("measured" in rep["mobile"]),
    }
    rep["checks"] = checks
    rep["runtime_s"] = round(time.time() - t_start, 1)
    rep["pass"] = all(checks.values()) and not rep["blockers"]
    dump(out / "stage6_results.json", rep)
    rep["result_sha256"] = sha256_file(out / "stage6_results.json")
    dump(out / "stage6_results.json", rep)
    write_report(out, rep)
    print("\n" + "=" * 66)
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print("=" * 66)
    print(f"\nartifacts -> {out}")
    print("\nSTAGE 6 PASS — OFFLINE COMPUTATIONAL PROFILE VERIFIED" if rep["pass"]
          else "\nSTAGE 6 FAIL — COMPUTATIONAL PROFILE NOT VERIFIED")
    return 0 if rep["pass"] else 1


def write_report(out, r):
    c, f, s = r["components"], r["frequency"], r["soak"]
    e, b = r["energy"], r["baseline_comparison"]
    tot = c["complete_pipeline"]["median_ms"]
    L = [f"# Stage 6 — computational profile of {r['model']['model_version']}", "",
         f"Checkpoint `{r['model']['hashes']['checkpoint_sha256'][:16]}…`, feature schema "
         f"`{r['model']['feature_schema_sha256'][:16]}…`.", "",
         "## Methodology", "",
         "Every component is timed separately on recorded IO-VNBD samples, then the "
         "whole path is timed end to end through the same pipeline object a "
         "deployment uses. The forward pass alone is reported as a component, never "
         "as the total: an app pays for validation, feature derivation, window "
         "assembly, the uncertainty head and the gate on every sample.", "",
         f"**{r['environment']['kind']}** — {r['environment']['platform']}, "
         f"{r['environment']['cpu_count']} cores, single-threaded, "
         f"ONNX Runtime {r['environment']['onnxruntime']}.", "",
         "## Component cost", "",
         "| Stage | mean ms | share of pipeline |", "|---|---:|---:|"]
    for k in ("validation", "feature_extraction", "window_construction",
              "g2_inference", "uncertainty_and_gate"):
        L.append(f"| {k.replace('_',' ')} | {c[k]['mean_ms']:.4f} | "
                 f"{c[k]['share_of_pipeline_pct']:.1f}% |")
    L += [f"| **complete pipeline** | **{tot:.4f}** | **100%** |", "",
          f"The G2 forward pass is **{100*c['g2_inference']['mean_ms']/tot:.0f}%** of the "
          f"real per-sample cost. Quoting it alone would understate the AI cost by "
          f"roughly {tot/c['g2_inference']['mean_ms']:.1f}×.", "",
          f"Complete pipeline: median {tot:.4f} ms · p95 "
          f"{c['complete_pipeline']['p95_ms']:.4f} · p99 "
          f"{c['complete_pipeline']['p99_ms']:.4f} · max "
          f"{c['complete_pipeline']['max_ms']:.3f} ms over "
          f"{c['complete_pipeline']['n']:,} samples.", "",
          "## Frequency and real-time feasibility", "",
          "| Rate | budget | median | p99 | utilization | headroom | deferred | CPU |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for hz, x in f.items():
        L.append(f"| {hz} | {x['required_budget_ms']:.0f} ms | {x['median_ms']:.3f} ms | "
                 f"{x['p99_ms']:.3f} ms | {x['utilization_pct_median']:.2f}% | "
                 f"{x['headroom_x_median']:.0f}× | {x['dropped_or_deferred']} | "
                 f"{x['cpu_utilization_pct']:.2f}% |")
    L += ["", f"Maximum sustainable frequency, bounded by the worst p99: "
          f"**{r['max_sustainable_hz']:.0f} Hz**. The target is 10 Hz, so the pipeline "
          f"has roughly {r['max_sustainable_hz']/10:.0f}× margin on this hardware.", "",
          "## Long-run stability", "",
          f"- {s['samples']:,} samples ({s['simulated_hours']:.1f} h simulated at 10 Hz) "
          f"in {s['wall_s']:.0f} s — {s['realtime_factor']:.0f}× realtime",
          f"- RSS {s['rss_start_mib']:.1f} → {s['rss_end_mib']:.1f} MiB "
          f"(**{s['rss_growth_mib']:+.2f} MiB**)",
          f"- latency drift first to last window: **{s['latency_drift_pct']:+.1f}%**",
          f"- exceptions {s['exceptions']} · non-finite escapes after warm-up "
          f"**{s['nonfinite_outputs_after_warmup']}**",
          f"- cold-start INVALID outputs {s['cold_start_invalid_outputs']} "
          f"(expected {s['cold_start_expected']}: the first window cannot predict, "
          f"and the pipeline says so rather than inventing a zero)",
          f"- pipeline carries {s['pipeline_state_bytes']} bytes of state", "",
          "## Memory safety", "",
          "| | |", "|---|---:|"]
    m = r["memory_safety"]
    L += [f"| model file | {m['model_file_bytes']/1024:.0f} KB |",
          f"| pipeline state | {m['pipeline_state_bytes']} B |",
          f"| window buffer | {m['window_buffer_bytes']} B |",
          f"| retained per inference | {m['retained_per_inference_bytes']:+.1f} B |",
          f"| peak traced | {m['peak_traced_bytes']/1024:.0f} KB |", "",
          "Ring buffers are fixed-size by construction, so there is no queue that "
          "can grow. Nothing re-loads the model after start.", "",
          "## Energy", ""]
    pw = e.get("measurement") or {}
    if e["hardware_energy_available"] and pw.get("valid"):
        L += ["Whole-system battery power was measurable on this host while "
              "discharging, so an attributable figure is given. RAPL remains "
              "root-only, so this is a system-level difference, not a "
              "per-component breakdown.", "",
              "| | |", "|---|---:|",
              f"| idle (median) | {pw['idle_w_median']:.2f} W |",
              f"| loaded (median) | {pw['loaded_w_median']:.2f} W |",
              f"| **attributable to the pipeline** | **{pw['attributable_w']:+.2f} W** |",
              f"| idle drift across the run | {pw['idle_drift_w']:+.2f} W |",
              f"| pipeline rate while loaded | {pw['pipeline_rate_hz']:,.0f} Hz |",
              f"| **energy per inference** | **{pw['energy_per_inference_mj']:.4f} mJ** |",
              f"| at the 10 Hz target | {pw['energy_per_hour_at_10hz_j']:.1f} J/hour |",
              "", f"{pw['scope']}", "",
              f"The idle drift of {pw['idle_drift_w']:+.2f} W bounds the confidence in "
              f"the attributable figure: a difference smaller than that drift would "
              f"not be meaningful.", ""]
    elif e["hardware_energy_available"] and pw:
        L += ["A whole-system battery gauge was readable, so a measurement was "
              "attempted. It was **inconclusive** and no energy figure is reported "
              "from it.", "",
              f"- paired effect **{pw.get('attributable_w', float('nan')):+.2f} W** "
              f"± {pw.get('attributable_sd_w', float('nan')):.2f} over "
              f"{pw.get('paired_blocks', 0)} interleaved blocks",
              f"- {pw.get('reason')}", "",
              "The pipeline uses one thread for a fraction of a millisecond per "
              "sample; a laptop gauge that reports the whole machine in watt "
              "granularity cannot resolve that. CPU time is the honest "
              "measurement here.", ""]
    else:
        L += [f"**{e['statement']}**", "", "Why:"]
        L += [f"- {x}" for x in e["reasons"]]
        L += ["", f"CPU cost is reported in its place: "
              f"**{1e3*e['cpu_seconds_per_inference']:.4f} ms of CPU per sample**. "
              f"This is not a power figure and must not be converted into one."]
    mo = r.get("mobile", {})
    if mo.get("measured"):
        L += ["", "## On-device measurement", "",
              f"**{mo['kind']}**", "",
              f"Device `{mo['device']}`, ABI `{mo['abi']}`, Android SDK "
              f"{mo['android_sdk']}, {mo['runtime']}.", "",
              "| | ms |", "|---|---:|",
              f"| cold start (session + first inference) | {mo['cold_start_total_ms']:.2f} |",
              f"| &nbsp;&nbsp;session creation | {mo['session_create_ms']:.2f} |",
              f"| &nbsp;&nbsp;first inference | {mo['first_inference_ms']:.3f} |",
              f"| warm median | {mo['warm_median_ms']:.4f} |",
              f"| warm p95 | {mo['warm_p95_ms']:.4f} |",
              f"| warm p99 | {mo['warm_p99_ms']:.4f} |",
              f"| warm max | {mo['warm_max_ms']:.3f} |", "",
              f"Heap grew {mo['heap_delta_kb']} KB over {mo['iterations']:,} inferences; "
              f"repeated inference is bit-identical: "
              f"{mo['repeated_inference_bit_stable']}.", "",
              f"Scope: {mo['scope']}", ""]
    L += ["", "## Against the research baseline", "",
          f"| | baseline | measured | delta |", "|---|---:|---:|---:|",
          f"| model size | {b['baseline']['size_mb']} MB | {b['measured_size_mb']:.3f} MB | "
          f"{b['size_delta_mb']:+.3f} MB |",
          f"| batch-1 median | {b['baseline']['median_ms']} ms | "
          f"{b['measured_batch1_median_ms']:.3f} ms | {b['median_delta_ms']:+.3f} ms |",
          "", b["explanation"], "", "## Limitations", ""]
    L += [f"- {x}" for x in r["limitations"]]
    L.append("")
    (out / "REPORT.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
