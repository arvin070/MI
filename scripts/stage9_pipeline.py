#!/usr/bin/env python3
"""Stage 9 -- end-to-end offline inference pipeline validation.

    .venv/bin/python scripts/stage9_pipeline.py

Replays recorded IMU sequences one timestamped sample at a time through the
deployment stack

    raw -> validation -> preprocessing -> window -> ONNX G2 -> sigma -> gate

and checks that what comes out the far end matches the frozen research pipeline,
that the contract (feature order, units, windowing, causality) holds, that
malformed streams are labelled rather than swallowed, and that nothing drifts,
leaks, or slows down over a long replay.

Nothing here trains, tunes, or touches a threshold. Every number the pipeline
depends on is read from an artifact written by an earlier stage.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.splits import make_split  # noqa: E402
from deploy.gate import GateConfig, GateState, ReliabilityGate  # noqa: E402
from deploy.manifest import sha256_file  # noqa: E402
from deploy.pipeline import (STREAM_VERSION, InferencePipeline, PipelineOutput,  # noqa: E402
                             SampleFlag, StreamConfig, onnx_infer, replay, torch_infer)
from deploy.preprocess import FEATURE_ORDER, FeatureSpec  # noqa: E402
from evaluation.robustness_tests import StressView  # noqa: E402
from scripts.evaluate import load_run  # noqa: E402
from scripts.stage8_gate import G2, G2_SHA, SUBSTANTIAL, conditions  # noqa: E402

TOL_SPEED = 1e-2     # m/s; streaming-vs-research agreement budget
TOL_SIGMA = 1e-2
Z = 1.959963985


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=float) + "\n")


def diffs(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return dict(n=0, max_abs=float("nan"), mean_abs=float("nan"), p99=float("nan"))
    d = np.abs(a[ok] - b[ok])
    return dict(n=int(ok.sum()), max_abs=float(d.max()), mean_abs=float(d.mean()),
                p99=float(np.percentile(d, 99)))


def calibration(err, sigma):
    """NLL, E[z^2], and interval ECE -- the same definitions earlier stages used."""
    ok = np.isfinite(err) & np.isfinite(sigma) & (sigma > 0)
    e, s = err[ok], sigma[ok]
    if not len(e):
        return dict(n=0)
    z = e / s
    levels = np.linspace(0.05, 0.95, 19)
    from math import erf, sqrt
    ece = np.mean([abs(np.mean(z <= _ppf_half(p)) - p) for p in levels])
    return dict(n=int(len(e)),
                nll=float(np.mean(0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * z ** 2)),
                z2=float(np.mean(z ** 2)), ece=float(ece),
                rho=float(np.corrcoef(s, e)[0, 1]) if len(e) > 2 else float("nan"),
                coverage_95=float(np.mean(z <= Z)))


def _ppf_half(p):
    """Half-normal quantile: the |z| below which a share p of a N(0,1) falls."""
    from scipy.special import erfinv
    return float(np.sqrt(2) * erfinv(p))


# ----------------------------------------------------------------------------
def segments_of(view, dt_idx, dt=0.1):
    """Per-segment raw streams with reconstructed timestamps, in order."""
    for a, b in zip(view.local_starts, view.local_stops):
        blk = np.asarray(view.X[a:b], np.float64)
        dts = blk[:, dt_idx] * dt
        t = np.cumsum(dts) - dts[0]
        yield int(a), int(b), t, blk[:, 0:3], blk[:, 3:6]


def research_batch(model, view, norm, W, ends):
    """The frozen evaluation path: batch windows, normalise, run torch."""
    idx = ends[:, None] - (W - 1) + np.arange(W)[None, :]
    raw = view.X[idx].reshape(-1, view.X.shape[1])
    x = np.ascontiguousarray(norm.transform(raw).reshape(len(ends), W, -1)
                             .transpose(0, 2, 1), dtype=np.float32)
    mu, sg = [], []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            o = model(torch.from_numpy(x[i:i + 1024]))
            mu.append(o.speed_mps.numpy()); sg.append(o.speed_sigma.numpy())
    return np.concatenate(mu), np.concatenate(sg)


def run_condition(name, prep, segs, spec, groups, norm, corr, model, pipe, dt_idx):
    """Stream one condition end-to-end and line it up against the research path."""
    view = StressView(prep, segs, spec, groups, norm, corr, dt=0.1)
    W = spec.length
    ends = view.ends
    rows = []
    for a, b, t, acc, gyr in segments_of(view, dt_idx):
        local = ends[(ends >= a) & (ends < b)] - a
        if not len(local):
            continue
        pipe.reset()
        outs = replay(pipe, t, acc, gyr, emit_at=local)
        rows.append((a, local, outs))
    if not rows:
        return None
    order = np.concatenate([r[0] + r[1] for r in rows])
    outs = [o for r in rows for o in r[2]]
    mu_s = np.array([o.speed_mps for o in outs])
    sg_s = np.array([o.sigma for o in outs])
    st_s = np.array([o.state for o in outs], object)
    gt_s = np.array([o.gate_state for o in outs], object)
    mu_r, sg_r = research_batch(model, view, norm, W, order)
    v = prep.targets["v"][view.global_of_local[order]]
    return dict(name=name, ends=order, v=v, mu_stream=mu_s, sigma_stream=sg_s,
                state=st_s, gate_state=gt_s, mu_research=mu_r, sigma_research=sg_r,
                lat=np.array([o.latency_ns["total"] for o in outs]))


# ----------------------------------------------------------------------------
def check_contract(cfg, norm, spec, gate_cfg, rep):
    """Item 3: everything the pipeline assumes about its inputs, asserted."""
    c = {}
    c["feature_order_matches_model"] = list(cfg["channel_names"]) == FEATURE_ORDER
    c["feature_count_is_15"] = len(FEATURE_ORDER) == 15
    fs = FeatureSpec()
    c["sampling_interval_0p1s"] = fs.dt == 0.1 == spec.dt
    c["window_30_samples_3s"] = fs.window == spec.length == 30 and fs.window * fs.dt == 3.0
    c["gate_window_matches"] = gate_cfg.window == fs.window
    c["stream_window_matches"] = StreamConfig().window == fs.window
    c["clip_matches_gate"] = fs.clip == gate_cfg.clip_sigmas
    c["normaliser_covers_every_channel"] = (len(norm.center) == len(FEATURE_ORDER)
                                            and len(norm.scale) == len(FEATURE_ORDER))
    c["normaliser_scale_positive"] = bool(np.all(np.asarray(norm.scale) > 0))
    c["time_constants_frozen"] = (fs.vib_tau_s, fs.slow_tau_s, fs.jerk_lag_s) == (1.0, 5.0, 0.5)
    rep["contract"] = {k: bool(v) for k, v in c.items()}
    rep["contract_detail"] = dict(
        feature_order=FEATURE_ORDER,
        units=dict(ax="m/s^2", gx="rad/s", acc_mag="m/s^2", gyr_mag="rad/s",
                   acc_vib="m/s^2 (1 s EW std)", gyr_vib="rad/s (1 s EW std)",
                   acc_mag_slow="m/s^2 (5 s EW mean)", gyr_mag_slow="rad/s (5 s EW mean)",
                   acc_jerk="m/s^3 (0.5 s lag)", vib_rate="m/s^3", dt_norm="dimensionless (dt/0.1s)",
                   speed_mps="m/s", speed_sigma="m/s"),
        normalisation="robust z = clip((x - median) / IQR-scale, +-20)",
        window="30 samples, causal, right-aligned: prediction at t uses [t-2.9s, t]")
    return all(c.values())


def check_causality(pipe, t, acc, gyr, probe=400, horizon=8):
    """A prediction may not move when a *later* sample changes."""
    pipe.reset()
    base = [pipe.push(float(t[i]), acc[i], gyr[i], emit=(i == probe))
            for i in range(probe + 1)]
    ref = [o for o in base if o is not None][0]
    acc2 = acc.copy(); gyr2 = gyr.copy()
    acc2[probe + 1: probe + 1 + horizon] += 25.0
    gyr2[probe + 1: probe + 1 + horizon] += 3.0
    pipe.reset()
    out = [pipe.push(float(t[i]), acc2[i], gyr2[i], emit=(i == probe))
           for i in range(probe + 1 + horizon)]
    got = [o for o in out if o is not None][0]
    return dict(delta_speed=abs(got.speed_mps - ref.speed_mps),
                delta_sigma=abs(got.sigma - ref.sigma),
                exact=bool(got.speed_mps == ref.speed_mps and got.sigma == ref.sigma))


def check_alignment(pipe, t, acc, gyr, probe=400):
    """The window ending at i must be exactly raw samples [i-29, i], in order.

    Checked structurally rather than by perturbation: the exponentially-weighted
    channels carry memory well past the window edge (the slow mean has a 5 s time
    constant), so nudging a sample just outside the window legitimately changes
    the features inside it. Only the six raw channels are positionally pinned.
    """
    pipe.reset()
    for i in range(probe + 1):
        pipe.push(float(t[i]), acc[i], gyr[i], emit=False)
    z = pipe.pre.window()                      # (1, C, W) normalised
    raw = z[0].T * pipe.pre.scale + pipe.pre.center      # (W, C), no clipping hit
    W = pipe.spec.window
    want = np.concatenate([acc[probe - W + 1: probe + 1],
                           gyr[probe - W + 1: probe + 1]], axis=1)
    got = raw[:, 0:6]
    # dt_norm must be 1.0 for a nominally sampled stream
    dtn = raw[:, FEATURE_ORDER.index("dt_norm")]
    return dict(max_abs_raw_diff=float(np.max(np.abs(got - want))),
                first_row_is_oldest=bool(np.allclose(got[0], want[0], atol=1e-6)),
                last_row_is_newest=bool(np.allclose(got[-1], want[-1], atol=1e-6)),
                dt_norm_mean=float(dtn.mean()), dt_norm_max_dev=float(np.max(np.abs(dtn - 1.0))))


# ----------------------------------------------------------------------------
def malformed_suite(make_pipe, t, acc, gyr, n=600):
    """Item 5/6: break the stream in every way a phone actually breaks it."""
    W = 30

    def run(tt, aa, gg, emit_from=W - 1):
        p = make_pipe()
        outs = []
        for i in range(len(tt)):
            o = p.push(float(tt[i]), aa[i], gg[i], emit=(i >= emit_from))
            if o is not None:
                outs.append(o)
        return p, outs

    t0, a0, g0 = t[:n].copy(), acc[:n].copy(), gyr[:n].copy()
    cases = {}

    # -- baseline ---------------------------------------------------------
    p, outs = run(t0, a0, g0)
    cases["clean_baseline"] = dict(
        emitted=len(outs), dropped=p.stats.n_dropped,
        states=_count(outs), any_nonfinite_output=_nonfinite(outs))

    # -- NaN / Inf in the middle of a stream ------------------------------
    for tag, bad in (("nan", np.nan), ("inf", np.inf), ("neg_inf", -np.inf)):
        a = a0.copy(); a[300, 1] = bad
        p, outs = run(t0, a, g0)
        tainted = [o for o in outs if o.index >= 300 and o.index < 300 + W]
        cases[f"{tag}_sample"] = dict(
            dropped=p.stats.n_dropped,
            never_preprocessed=p.stats.n_dropped == 1,
            all_tainted_invalid=all(o.state == GateState.INVALID for o in tainted),
            n_tainted=len(tainted),
            recovers_after_window=any(o.state != GateState.INVALID
                                      for o in outs if o.index >= 300 + W),
            any_nonfinite_output=_nonfinite(outs),
            # the EW accumulators must be untouched by the rejected sample
            ew_finite=bool(np.isfinite(p.pre.window()).all()))
    # NaN in the timestamp itself
    tt = t0.copy(); tt[250] = np.nan
    p, outs = run(tt, a0, g0)
    cases["nan_timestamp"] = dict(dropped=p.stats.n_dropped,
                                  any_nonfinite_output=_nonfinite(outs))

    # -- out-of-range magnitudes -------------------------------------------
    a = a0.copy(); a[320] = 5000.0
    p, outs = run(t0, a, g0)
    cases["out_of_range_acc"] = dict(
        dropped=p.stats.n_dropped, flagged="out_of_range" in p.stats.by_flag,
        tainted_invalid=all(o.state == GateState.INVALID for o in outs
                            if 320 <= o.index < 320 + W))
    g = g0.copy(); g[330] = 900.0
    p, outs = run(t0, a0, g)
    cases["out_of_range_gyr"] = dict(dropped=p.stats.n_dropped,
                                     flagged="out_of_range" in p.stats.by_flag)

    # -- duplicates ---------------------------------------------------------
    tt = t0.copy(); tt[400] = tt[399]
    p, outs = run(tt, a0, g0)
    cases["duplicate_timestamp"] = dict(
        dropped=p.stats.n_dropped, flagged=p.stats.by_flag.get("duplicate", 0),
        no_silent_accept=all(o.state != GateState.RELIABLE for o in outs
                             if 400 <= o.index < 400 + W))

    # -- out of order -------------------------------------------------------
    tt = t0.copy(); tt[420], tt[421] = tt[421], tt[420]
    p, outs = run(tt, a0, g0)
    cases["out_of_order"] = dict(dropped=p.stats.n_dropped,
                                 flagged=p.stats.by_flag.get("out_of_order", 0))

    # -- missing samples: a short gap and a long one ------------------------
    for tag, skip in (("gap_0p5s", 5), ("gap_5s", 50)):
        keep = np.r_[np.arange(0, 350), np.arange(350 + skip, n)]
        p, outs = run(t0[keep], a0[keep], g0[keep])
        after = [o for o in outs if o.t >= t0[350 + skip]]
        cases[tag] = dict(
            gaps=p.stats.by_flag.get("gap", 0), resets=p.stats.n_resets,
            marked=all(o.state != GateState.RELIABLE for o in after[:W]),
            first_state_after=after[0].state if after else None)

    # -- irregular sampling (jitter) ----------------------------------------
    rng = np.random.default_rng(9)
    tt = np.cumsum(np.full(n, 0.1) + rng.normal(0, 0.03, n)); tt -= tt[0]
    p, outs = run(tt, a0, g0)
    cases["jittered_sampling"] = dict(
        irregular=p.stats.by_flag.get("irregular", 0), emitted=len(outs),
        reliable_pct=100 * sum(o.state == GateState.RELIABLE for o in outs) / max(len(outs), 1),
        any_nonfinite_output=_nonfinite(outs))

    # -- constant / dead sensor ---------------------------------------------
    p, outs = run(t0, np.zeros_like(a0), np.zeros_like(g0))
    cases["dead_sensor_all_zero"] = dict(
        emitted=len(outs), states=_count(outs),
        reliable_pct=100 * sum(o.state == GateState.RELIABLE for o in outs) / max(len(outs), 1))

    # -- cold start ----------------------------------------------------------
    p = make_pipe()
    cold = [p.push(float(t0[i]), a0[i], g0[i]) for i in range(W + 2)]
    cold = [o for o in cold if o is not None]
    cases["cold_start"] = dict(
        emitted=len(cold),
        first_warm_index=next((o.index for o in cold if o.stream_state != GateState.INVALID), None),
        all_cold_invalid=all(o.state == GateState.INVALID for o in cold if o.index < W - 1))
    return cases


def _count(outs):
    d = {}
    for o in outs:
        d[o.state] = d.get(o.state, 0) + 1
    return d


def _nonfinite(outs):
    return bool(any(not np.isfinite(o.speed_mps) or not np.isfinite(o.sigma)
                    for o in outs if o.state != GateState.INVALID))


# ----------------------------------------------------------------------------
def transition_suite(make_pipe, t, acc, gyr, chunk_s=60.0, dt=0.1):
    """Item 4: one uninterrupted stream that changes condition as it runs.

    A real drive does not switch between a clean road and a rough one at a
    convenient window boundary, and the pipeline is never reset when it does.

    Run **paired**: the identical sample span is replayed twice, once clean
    throughout and once with the corruption schedule applied. Without the pair
    this measures the road rather than the corruption -- each 60 s chunk is a
    different stretch of driving, so chunk-to-chunk differences within a single
    run confound the two. Every figure below is a within-chunk delta against the
    same samples uncorrupted.
    """
    from data.corruption import CorruptionSpec, apply_corruption

    order = ["clean", "noise_mid", "clean", "vibration_rough", "clean",
             "gyro_only_high", "clean", "vibration_mild+noise_high", "clean"]
    specs = conditions()
    k = int(chunk_s / dt)
    need = k * len(order)
    if len(t) < need:
        reps = int(np.ceil(need / len(t)))
        acc = np.tile(acc, (reps, 1)); gyr = np.tile(gyr, (reps, 1))
    base_acc, base_gyr = acc[:need].copy(), gyr[:need].copy()
    tt = np.arange(need) * dt
    cor_acc, cor_gyr = base_acc.copy(), base_gyr.copy()
    bounds = []
    for j, name in enumerate(order):
        a, b = j * k, (j + 1) * k
        sp = CorruptionSpec(**{**specs[name].__dict__, "seed": 4000 + j})
        ac, gc, _, _ = apply_corruption(cor_acc[a:b], cor_gyr[a:b],
                                        np.full(b - a, dt), sp)
        cor_acc[a:b], cor_gyr[a:b] = ac, gc
        bounds.append((name, a, b))

    emit = range(29, need, 4)

    def run(aa, gg):
        p = make_pipe()
        o = replay(p, tt, aa, gg, emit_at=emit)
        return (np.array([x.index for x in o]),
                np.array([x.state == GateState.RELIABLE for x in o]),
                np.array([x.sigma for x in o]))

    idx, rel_b, sig_b = run(base_acc, base_gyr)
    _, rel_c, sig_c = run(cor_acc, cor_gyr)

    segs = []
    for j, (name, a, b) in enumerate(bounds):
        m = (idx >= a) & (idx < b)
        warm = m & (idx >= a + 30)          # exclude windows straddling the seam
        if not warm.any():
            continue
        pb, pc = 100 * rel_b[warm].mean(), 100 * rel_c[warm].mean()
        rec = dict(chunk=j, condition=name, n=int(warm.sum()),
                   reliable_pct_clean_baseline=float(pb),
                   reliable_pct=float(pc), delta_reliable_pct=float(pc - pb),
                   mean_sigma_clean_baseline=float(sig_b[warm].mean()),
                   mean_sigma=float(sig_c[warm].mean()),
                   delta_sigma=float(sig_c[warm].mean() - sig_b[warm].mean()))
        if name != "clean":
            seam = idx[m]
            first = next((int(i - a) for i in seam if not rel_c[idx == i][0]), None)
            rec["samples_to_first_rejection"] = first
        segs.append(rec)

    corrupt = [s for s in segs if s["condition"] != "clean"]
    after = [s for s in segs if s["condition"] == "clean" and s["chunk"] > 0]
    # Acceptance cannot fall below zero. Where the clean baseline is already at
    # the floor -- the gate rejects that stretch of road outright, corrupted or
    # not -- the acceptance channel carries no information and sigma is the only
    # place a response can show. Crediting a response there is not a weaker test;
    # requiring acceptance to drop from 0% would be an impossible one.
    for s in corrupt:
        s["baseline_at_floor"] = s["reliable_pct_clean_baseline"] <= 0.0
        s["gate_responded"] = bool(s["delta_reliable_pct"] < 0 or s["delta_sigma"] > 0)
    return dict(
        order=order, chunk_s=chunk_s, paired_baseline=True,
        n_emitted=int(len(idx)), chunks=segs,
        n_corrupt_chunks_at_acceptance_floor=sum(s["baseline_at_floor"] for s in corrupt),
        every_corrupt_chunk_degrades=all(s["gate_responded"] for s in corrupt),
        every_corrupt_chunk_raises_sigma=all(s["delta_sigma"] > 0 for s in corrupt),
        max_residual_after_recovery_pct=float(max(abs(s["delta_reliable_pct"])
                                                  for s in after)) if after else None,
        recovers_within_one_chunk=all(abs(s["delta_reliable_pct"]) < 5.0 for s in after))


def _spread(xs):
    xs = [x for x in xs if x is not None]
    return float(max(xs) - min(xs)) if xs else None


def long_replay(make_pipe, t, acc, gyr, passes=14, dt=0.1, sample_every=50_000):
    """Item 9: hours of continuous driving, one pipeline, never reset.

    Drift is measured by comparing each pass against the pass before it at the
    same within-pass offsets: the input repeats exactly, so once the
    exponentially-weighted state has converged, consecutive passes must agree.
    Anything that does not is accumulated state.
    """
    import psutil
    proc = psutil.Process()
    n = len(acc)
    pipe = make_pipe()
    emit = set(range(29, n, 8))
    gc.collect()
    rss0 = proc.memory_info().rss
    rss_track, per_pass, t_now = [], [], 0.0
    t0 = time.perf_counter()
    for p in range(passes):
        outs = []
        for i in range(n):
            o = pipe.push(t_now + i * dt, acc[i], gyr[i], emit=(i in emit))
            if o is not None:
                outs.append(o)
            if (pipe.stats.n_pushed % sample_every) == 0:
                rss_track.append(dict(n=pipe.stats.n_pushed,
                                      rss_mb=proc.memory_info().rss / 2**20))
        t_now += n * dt
        per_pass.append(dict(
            speed=np.array([o.speed_mps for o in outs]),
            sigma=np.array([o.sigma for o in outs]),
            rel=float(np.mean([o.state == GateState.RELIABLE for o in outs]))))
    wall = time.perf_counter() - t0
    gc.collect()
    rss1 = proc.memory_info().rss

    drift = []
    for p in range(1, passes):
        a, b = per_pass[p - 1], per_pass[p]
        m = min(len(a["speed"]), len(b["speed"]))
        drift.append(dict(pass_pair=f"{p-1}->{p}",
                          max_abs_speed=float(np.max(np.abs(a["speed"][:m] - b["speed"][:m]))),
                          mean_abs_speed=float(np.mean(np.abs(a["speed"][:m] - b["speed"][:m]))),
                          max_abs_sigma=float(np.max(np.abs(a["sigma"][:m] - b["sigma"][:m]))),
                          d_reliable_pct=float(100 * (b["rel"] - a["rel"]))))
    total = pipe.stats.n_pushed
    nominal = total * dt
    measured = (pipe.stats.last_t or 0) - (pipe.stats.first_t or 0)
    return dict(
        passes=passes, samples=int(total), simulated_hours=nominal / 3600,
        wall_s=round(wall, 1), samples_per_s=total / wall,
        realtime_factor=nominal / wall,
        rss_start_mb=rss0 / 2**20, rss_end_mb=rss1 / 2**20,
        rss_growth_mb=(rss1 - rss0) / 2**20, rss_track=rss_track[-12:],
        pipeline_state_bytes=pipe.state_bytes(),
        timing_drift_s=float(abs(measured + dt - nominal)),
        timing_drift_ppm=float(abs(measured + dt - nominal) / max(nominal, 1e-9) * 1e6),
        drift=drift[-8:],
        max_drift_after_first_pass=float(max(d["max_abs_speed"] for d in drift[1:]))
        if len(drift) > 1 else None,
        stats=pipe.stats.to_dict())


def latency_profile(make_pipe, t, acc, gyr, n=6000):
    """Item 7: per-stage cost of a steady stream, measured not estimated."""
    pipe = make_pipe()
    for i in range(min(200, len(acc))):        # warm the buffer and the caches
        pipe.push(float(t[i]), acc[i], gyr[i], emit=True)
    stages = {k: [] for k in ("validate", "window", "infer", "gate", "total")}
    m = min(n, len(acc))
    t0 = time.perf_counter()
    for i in range(m):
        o = pipe.push(float(t[i]), acc[i], gyr[i], emit=True)
        if o is not None:
            for k in stages:
                stages[k].append(o.latency_ns[k])
    wall = time.perf_counter() - t0
    out = {}
    for k, v in stages.items():
        a = np.array(v, np.float64) / 1e6      # ms
        out[k + "_ms"] = dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                              p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)),
                              max=float(a.max()))
    out["throughput_hz"] = m / wall
    out["realtime_factor_at_10hz"] = (m * 0.1) / wall
    out["n"] = m
    return out


# ----------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--passes", type=int, default=14)
    args = ap.parse_args()
    import onnxruntime as ort

    stage = args.out or ("stage9_pipeline_" +
                         datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out = ROOT / "results" / stage
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(6)
    T0 = time.time()
    rep = {"stage": stage, "stream_version": STREAM_VERSION, "blockers": [],
           "created_utc": datetime.now(timezone.utc).isoformat()}

    # -- 0. provenance -----------------------------------------------------
    s8 = sorted((ROOT / "results").glob("stage8_gate_*"))
    s4 = sorted((ROOT / "results").glob("stage4_export_*/G2_gyro_p50_fp32.onnx"))
    if not s8 or not s4:
        rep["blockers"].append("missing Stage-4 ONNX export or Stage-8 gate config")
        dump(out / "stage9_results.json", rep)
        print("STAGE 9 FAIL — PIPELINE VALIDATION FAILED"); return 1
    gate_path, onnx_path = s8[-1] / "gate_config.json", s4[-1]
    ck = sha256_file(G2 / "best.pt")
    rep["provenance"] = dict(
        checkpoint_sha256=ck, checkpoint_frozen=ck == G2_SHA,
        onnx=str(onnx_path.relative_to(ROOT)), onnx_sha256=sha256_file(onnx_path),
        gate_config=str(gate_path.relative_to(ROOT)),
        gate_config_sha256=sha256_file(gate_path))
    print(f"[0] G2 {ck[:16]}...  {'MATCH' if ck == G2_SHA else 'MISMATCH'}")
    print(f"    ONNX {onnx_path.name}\n    gate {gate_path.parent.name}")
    if ck != G2_SHA:
        rep["blockers"].append("G2 checkpoint hash differs from the frozen value")

    gate_cfg = GateConfig.load(gate_path)
    model, cfg, prep, norm, spec, _ = load_run(G2)
    model.eval()
    gate = ReliabilityGate(gate_cfg, cfg["channel_names"])
    rep["stream_config"] = StreamConfig().to_dict()
    rep["gate_config"] = gate_cfg.to_dict()

    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    make_pipe = lambda: InferencePipeline(  # noqa: E731
        onnx_infer(sess), norm.center, norm.scale, gate, FeatureSpec(), StreamConfig())
    pipe = make_pipe()

    # -- 1. contract -------------------------------------------------------
    ok = check_contract(cfg, norm, spec, gate_cfg, rep)
    print(f"[1] contract: {'all assumptions hold' if ok else 'MISMATCH'}")
    for k, v in rep["contract"].items():
        if not v:
            print(f"      FAIL {k}")

    splits = make_split(prep.segments, cfg["protocol"],
                        seed=int(cfg.get("split_seed", cfg.get("seed", 1234))))
    dt_idx = FEATURE_ORDER.index("dt_norm")
    ref_view = StressView(prep, splits["test"], spec, cfg["channels"], norm,
                          list(conditions().values())[0], dt=0.1)
    a, b = int(ref_view.local_starts[0]), int(ref_view.local_stops[0])
    rblk = np.asarray(ref_view.X[a:b], np.float64)
    r_t = np.cumsum(rblk[:, dt_idx] * 0.1); r_t -= r_t[0]
    r_acc, r_gyr = rblk[:, 0:3].copy(), rblk[:, 3:6].copy()

    # -- 2. windowing, causality, timing ------------------------------------
    rep["alignment"] = check_alignment(pipe, r_t, r_acc, r_gyr)
    rep["causality"] = check_causality(pipe, r_t, r_acc, r_gyr)
    print(f"[2] window alignment max raw diff "
          f"{rep['alignment']['max_abs_raw_diff']:.2e}; future perturbation moves "
          f"prediction by {rep['causality']['delta_speed']:.2e} m/s")

    # -- 3. full replay, every condition ------------------------------------
    conds = conditions()
    print(f"[3] streaming replay of {len(conds)} conditions over the test split")
    per_cond, pool = {}, []
    for name, corr in conds.items():
        t1 = time.time()
        r = run_condition(name, prep, splits["test"], spec, cfg["channels"], norm,
                          corr, model, pipe, dt_idx)
        if r is None:
            continue
        pool.append(r)
        err = np.abs(r["mu_stream"] - r["v"])
        acc_m = r["state"] == GateState.RELIABLE
        per_cond[name] = dict(
            n=int(len(err)),
            rmse=float(np.sqrt((err ** 2).mean())),
            reliable_pct=float(100 * acc_m.mean()),
            retained_rmse=float(np.sqrt((err[acc_m] ** 2).mean())) if acc_m.any() else None,
            speed_vs_research=diffs(r["mu_stream"], r["mu_research"]),
            sigma_vs_research=diffs(r["sigma_stream"], r["sigma_research"]),
            gate_state_agreement=float(np.mean(r["gate_state"] == r["state"])),
            median_latency_ms=float(np.median(r["lat"]) / 1e6))
        d = per_cond[name]["speed_vs_research"]["max_abs"]
        print(f"    {name:<28s} n={len(err):>6d} rmse={per_cond[name]['rmse']:>6.3f} "
              f"rel={per_cond[name]['reliable_pct']:>5.1f}%  "
              f"max|stream-research|={d:.2e}  [{time.time()-t1:.0f}s]", flush=True)
    rep["per_condition"] = per_cond

    # -- 4. pooled end-to-end metrics + equivalence --------------------------
    mu = np.concatenate([r["mu_stream"] for r in pool])
    mur = np.concatenate([r["mu_research"] for r in pool])
    sg = np.concatenate([r["sigma_stream"] for r in pool])
    sgr = np.concatenate([r["sigma_research"] for r in pool])
    v = np.concatenate([r["v"] for r in pool])
    st = np.concatenate([r["state"] for r in pool])
    gst = np.concatenate([r["gate_state"] for r in pool])
    err = np.abs(mu - v); bad = err > SUBSTANTIAL
    acc_m = st == GateState.RELIABLE
    rej = np.isin(st, [GateState.UNRELIABLE, GateState.INVALID])
    rep["equivalence"] = dict(
        speed=diffs(mu, mur), sigma=diffs(sg, sgr),
        state_agreement=float(np.mean(st == gst)),
        n_state_disagreements=int((st != gst).sum()),
        within_speed_tol=bool(np.nanmax(np.abs(mu - mur)) <= TOL_SPEED),
        within_sigma_tol=bool(np.nanmax(np.abs(sg - sgr)) <= TOL_SIGMA),
        tol_speed=TOL_SPEED, tol_sigma=TOL_SIGMA)
    rep["end_to_end"] = dict(
        n=int(len(err)),
        ungated_rmse=float(np.sqrt((err ** 2).mean())),
        retained_rmse=float(np.sqrt((err[acc_m] ** 2).mean())),
        retained_p95=float(np.percentile(err[acc_m], 95)),
        coverage_reliable_pct=float(100 * acc_m.mean()),
        rejection_pct=float(100 * rej.mean()),
        invalid_pct=float(100 * (st == GateState.INVALID).mean()),
        false_acceptance_rate=float(bad[acc_m].mean()),
        false_rejection_rate=float((~bad[rej]).mean()),
        substantial_error_rate_ungated=float(bad.mean()),
        by_state={s: int((st == s).sum()) for s in GateState.ORDER},
        calibration_all=calibration(err, sg),
        calibration_reliable=calibration(err[acc_m], sg[acc_m]))
    e = rep["end_to_end"]
    print(f"[4] end-to-end: RMSE {e['ungated_rmse']:.3f} -> {e['retained_rmse']:.3f} "
          f"at {e['coverage_reliable_pct']:.1f}% coverage; FAR "
          f"{100*e['false_acceptance_rate']:.2f}%; NLL "
          f"{e['calibration_all']['nll']:.3f}; ECE {e['calibration_all']['ece']:.4f}")
    print(f"    stream vs research: max |dspeed| {rep['equivalence']['speed']['max_abs']:.2e} m/s, "
          f"max |dsigma| {rep['equivalence']['sigma']['max_abs']:.2e}, "
          f"state agreement {100*rep['equivalence']['state_agreement']:.3f}%")

    # -- 5. transitions -----------------------------------------------------
    print("[5] continuous condition transitions")
    rep["transitions"] = transition_suite(make_pipe, r_t, r_acc, r_gyr)
    for c in rep["transitions"]["chunks"]:
        print(f"    chunk {c['chunk']} {c['condition']:<26s} reliable "
              f"{c['reliable_pct_clean_baseline']:>5.1f}% -> {c['reliable_pct']:>5.1f}% "
              f"({c['delta_reliable_pct']:+6.1f})  sigma "
              f"{c['mean_sigma_clean_baseline']:.2f} -> {c['mean_sigma']:.2f}"
              + (f"  1st rejection +{c['samples_to_first_rejection']}"
                 if c.get("samples_to_first_rejection") is not None else ""))

    # -- 6. malformed streams ------------------------------------------------
    print("[6] malformed-stream handling")
    rep["malformed"] = malformed_suite(make_pipe, r_t, r_acc, r_gyr)
    for k, vv in rep["malformed"].items():
        print(f"    {k:<24s} {json.dumps(vv, default=str)[:110]}")

    # -- 7. latency / throughput ---------------------------------------------
    print("[7] latency and throughput")
    rep["latency"] = latency_profile(make_pipe, r_t, r_acc, r_gyr)
    L = rep["latency"]
    print(f"    total p50 {L['total_ms']['p50']:.3f} ms  p99 {L['total_ms']['p99']:.3f} ms  "
          f"throughput {L['throughput_hz']:.0f} Hz ({L['realtime_factor_at_10hz']:.0f}x realtime)")
    for k in ("validate", "window", "infer", "gate"):
        print(f"      {k:<9s} p50 {L[k+'_ms']['p50']:.4f} ms")

    # -- 8. long-duration replay ---------------------------------------------
    print(f"[8] long-duration replay ({args.passes} passes)")
    rep["long_replay"] = long_replay(make_pipe, r_t, r_acc, r_gyr, passes=args.passes)
    R = rep["long_replay"]
    print(f"    {R['samples']:,} samples = {R['simulated_hours']:.1f} h simulated in "
          f"{R['wall_s']:.0f} s ({R['realtime_factor']:.0f}x realtime)")
    print(f"    RSS {R['rss_start_mb']:.1f} -> {R['rss_end_mb']:.1f} MB "
          f"(growth {R['rss_growth_mb']:+.2f} MB); pipeline state "
          f"{R['pipeline_state_bytes']} bytes")
    print(f"    timing drift {R['timing_drift_s']:.2e} s ({R['timing_drift_ppm']:.2e} ppm); "
          f"max pass-to-pass speed drift {R['max_drift_after_first_pass']:.2e} m/s")

    # -- 9. verdict ------------------------------------------------------------
    m = rep["malformed"]
    checks = {
        "checkpoint_frozen": rep["provenance"]["checkpoint_frozen"],
        "contract_holds": ok,
        "window_alignment_exact": rep["alignment"]["max_abs_raw_diff"] < 1e-6
        and rep["alignment"]["first_row_is_oldest"] and rep["alignment"]["last_row_is_newest"],
        "causal_no_lookahead": rep["causality"]["exact"],
        "matches_research_speed": rep["equivalence"]["within_speed_tol"],
        "matches_research_sigma": rep["equivalence"]["within_sigma_tol"],
        "state_agreement_above_99pct": rep["equivalence"]["state_agreement"] > 0.99,
        "gate_not_bypassed": e["coverage_reliable_pct"] < 100.0 and e["rejection_pct"] > 0,
        "gate_reduces_error": e["retained_rmse"] < e["ungated_rmse"],
        "nonfinite_never_reaches_output": all(
            not m[k]["any_nonfinite_output"] for k in
            ("clean_baseline", "nan_sample", "inf_sample", "neg_inf_sample",
             "nan_timestamp", "jittered_sampling")),
        "nonfinite_samples_rejected_before_state": all(
            m[k]["never_preprocessed"] and m[k]["ew_finite"]
            for k in ("nan_sample", "inf_sample", "neg_inf_sample")),
        "corrupt_windows_marked_not_accepted": all(
            m[k]["all_tainted_invalid"] for k in
            ("nan_sample", "inf_sample", "neg_inf_sample")),
        "out_of_range_rejected": m["out_of_range_acc"]["dropped"] == 1
        and m["out_of_range_gyr"]["dropped"] == 1,
        "duplicates_and_reorder_handled": m["duplicate_timestamp"]["dropped"] == 1
        and m["out_of_order"]["dropped"] >= 1,
        "gaps_marked": m["gap_0p5s"]["marked"] and m["gap_5s"]["marked"],
        "long_gap_resets_state": m["gap_5s"]["resets"] >= 1,
        "cold_start_invalid": m["cold_start"]["all_cold_invalid"],
        "transitions_degrade_every_corrupt_chunk":
            rep["transitions"]["every_corrupt_chunk_degrades"],
        "transitions_raise_sigma_every_corrupt_chunk":
            rep["transitions"]["every_corrupt_chunk_raises_sigma"],
        "recovers_after_corruption_episode":
            rep["transitions"]["recovers_within_one_chunk"],
        "no_memory_growth": R["rss_growth_mb"] < 5.0,
        "no_state_drift": (R["max_drift_after_first_pass"] or 0.0) < 1e-4,
        "no_timing_drift": R["timing_drift_ppm"] < 1.0,
        "faster_than_realtime": L["realtime_factor_at_10hz"] > 1.0,
    }
    rep["verdict_checks"] = checks
    rep["runtime_s"] = round(time.time() - T0, 1)
    rep["pass"] = all(checks.values()) and not rep["blockers"]
    dump(out / "stage9_results.json", rep)
    dump(out / "pipeline_config.json", dict(
        stream_version=STREAM_VERSION, stream=StreamConfig().to_dict(),
        gate=gate_cfg.to_dict(), feature_spec=dict(
            dt=FeatureSpec().dt, window=FeatureSpec().window,
            vib_tau_s=FeatureSpec().vib_tau_s, slow_tau_s=FeatureSpec().slow_tau_s,
            jerk_lag_s=FeatureSpec().jerk_lag_s, clip=FeatureSpec().clip),
        feature_order=FEATURE_ORDER, provenance=rep["provenance"]))
    write_report(out, rep)
    print("\n" + "=" * 64)
    for k, vv in checks.items():
        print(f"  {'PASS' if vv else 'FAIL'}  {k}")
    print("=" * 64)
    for bl in rep["blockers"]:
        print(f"  BLOCKER: {bl}")
    print(f"\nartifacts -> {out}")
    print("\nSTAGE 9 PASS — OFFLINE END-TO-END PIPELINE VERIFIED" if rep["pass"]
          else "\nSTAGE 9 FAIL — PIPELINE VALIDATION FAILED")
    return 0 if rep["pass"] else 1


def write_report(out, rep):
    e, q, L, R = rep["end_to_end"], rep["equivalence"], rep["latency"], rep["long_replay"]
    Ls = [f"# Stage 9 — end-to-end offline pipeline", "",
          f"Stream layer `{rep['stream_version']}`, gate `{rep['gate_config']['version']}`, "
          f"ONNX `{Path(rep['provenance']['onnx']).name}`, checkpoint "
          f"`{rep['provenance']['checkpoint_sha256'][:16]}…`.", "",
          "```", "raw sample → validation → preprocessing → window → G2 (ONNX) "
          "→ σ → reliability gate → labelled prediction", "```", "",
          "## Equivalence with the frozen research pipeline", "",
          "| Quantity | max abs | mean abs | p99 | budget |", "|---|---:|---:|---:|---:|",
          f"| speed (m/s) | {q['speed']['max_abs']:.3e} | {q['speed']['mean_abs']:.3e} | "
          f"{q['speed']['p99']:.3e} | {q['tol_speed']:.0e} |",
          f"| sigma (m/s) | {q['sigma']['max_abs']:.3e} | {q['sigma']['mean_abs']:.3e} | "
          f"{q['sigma']['p99']:.3e} | {q['tol_sigma']:.0e} |", "",
          f"Across {e['n']:,} predictions in {len(rep['per_condition'])} conditions. "
          f"Streaming runs ONNX Runtime on incrementally-computed features; the research "
          f"path runs torch on pandas-computed ones. Nothing else differs.", "",
          "## End-to-end behaviour", "",
          "| Metric | Value |", "|---|---:|",
          f"| predictions | {e['n']:,} |",
          f"| ungated RMSE | {e['ungated_rmse']:.3f} m/s |",
          f"| retained RMSE (RELIABLE only) | {e['retained_rmse']:.3f} m/s |",
          f"| retained p95 | {e['retained_p95']:.3f} m/s |",
          f"| coverage | {e['coverage_reliable_pct']:.1f}% |",
          f"| rejection | {e['rejection_pct']:.1f}% |",
          f"| false acceptance | {100*e['false_acceptance_rate']:.2f}% |",
          f"| false rejection | {100*e['false_rejection_rate']:.2f}% |",
          f"| NLL (all) | {e['calibration_all']['nll']:.3f} |",
          f"| E[z²] (all) | {e['calibration_all']['z2']:.3f} |",
          f"| interval ECE (all) | {e['calibration_all']['ece']:.4f} |",
          f"| 95% coverage (all) | {100*e['calibration_all']['coverage_95']:.1f}% |",
          f"| interval ECE (RELIABLE) | {e['calibration_reliable']['ece']:.4f} |", "",
          "## Cost", "",
          "| Stage | p50 (ms) | p95 | p99 |", "|---|---:|---:|---:|"]
    for k in ("validate", "window", "infer", "gate", "total"):
        s = L[k + "_ms"]
        Ls.append(f"| {k} | {s['p50']:.4f} | {s['p95']:.4f} | {s['p99']:.4f} |")
    Ls += ["", f"Throughput {L['throughput_hz']:.0f} samples/s single-threaded — "
           f"**{L['realtime_factor_at_10hz']:.0f}× realtime** at 10 Hz. Pipeline carries "
           f"{R['pipeline_state_bytes']} bytes of state.", "",
           "## Long-duration replay", "",
           f"- {R['samples']:,} samples ({R['simulated_hours']:.1f} simulated hours) "
           f"over {R['passes']} uninterrupted passes, never reset",
           f"- RSS {R['rss_start_mb']:.1f} → {R['rss_end_mb']:.1f} MB "
           f"(**{R['rss_growth_mb']:+.2f} MB**)",
           f"- pass-to-pass prediction drift after convergence: "
           f"**{R['max_drift_after_first_pass']:.2e} m/s**",
           f"- accumulated timestamp drift: **{R['timing_drift_ppm']:.2e} ppm**", "",
           "## Condition transitions in one uninterrupted stream", "",
           "Paired against the same samples replayed clean, so each row isolates the "
           "corruption from the stretch of road it happened to fall on.", "",
           "| # | condition | RELIABLE (clean) | RELIABLE | Δ | σ (clean) | σ "
           "| samples to 1st rejection |",
           "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for c in rep["transitions"]["chunks"]:
        Ls.append(f"| {c['chunk']} | {c['condition']} | "
                  f"{c['reliable_pct_clean_baseline']:.1f}% | {c['reliable_pct']:.1f}% | "
                  f"{c['delta_reliable_pct']:+.1f} | {c['mean_sigma_clean_baseline']:.2f} | "
                  f"{c['mean_sigma']:.2f} | "
                  f"{c.get('samples_to_first_rejection', '—')} |")
    Ls += ["", "## Malformed streams", "",
           "| Case | Outcome |", "|---|---|"]
    for k, vv in rep["malformed"].items():
        Ls.append(f"| `{k}` | {json.dumps(vv, default=str)} |")
    Ls += ["", "## Per-condition (test split)", "",
           "| Condition | n | RMSE | RELIABLE | retained RMSE | max Δspeed vs research |",
           "|---|---:|---:|---:|---:|---:|"]
    for k, vv in sorted(rep["per_condition"].items(), key=lambda kv: -kv[1]["rmse"]):
        rr = "—" if vv["retained_rmse"] is None else f"{vv['retained_rmse']:.3f}"
        Ls.append(f"| {k} | {vv['n']} | {vv['rmse']:.3f} | {vv['reliable_pct']:.1f}% | "
                  f"{rr} | {vv['speed_vs_research']['max_abs']:.2e} |")
    Ls.append("")
    (out / "REPORT.md").write_text("\n".join(Ls) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
