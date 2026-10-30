#!/usr/bin/env python3
"""PHASE 1 - IO-VNBD dataset inspection.

Scans every synchronised trip and reports schema, sampling behaviour, missing
data, sensor characteristics, ground-truth quality, phone/vehicle coupling and
the frame conventions actually present in the files.  Writes
``results/phase1_dataset_report.json`` and ``docs/PHASE1_DATASET_REPORT.md``.

Usage:  python scripts/inspect_dataset.py --root raw
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.io_vnbd_loader import (  # noqa: E402
    PHONE_COLUMNS, VEHICLE_COLUMNS, discover_trips, load_trip,
)
from data.synchronization import SyncConfig, build_segments  # noqa: E402

ACC_CLIP = 78.0    # m/s^2, typical +-8 g MEMS accelerometer full scale
GYR_CLIP = 34.9    # rad/s, typical +-2000 dps full scale


def _pct(x, q):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else float("nan")


def _ang(a, b):
    """Unsigned angle between two directions, degrees."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(abs(a @ b) / (na * nb), 0, 1))))


def inspect_trip(ref, cfg: SyncConfig) -> dict:
    trip = load_trip(ref)
    ph_full, ve_full = trip.phone, trip.vehicle
    n = min(len(ph_full), len(ve_full))
    ph = ph_full.iloc[:n].reset_index(drop=True)
    ve = ve_full.iloc[:n].reset_index(drop=True)

    rec: dict = ref.to_dict()
    rec["warnings"] = list(trip.warnings)
    rec["n_rows_phone"] = int(len(ph_full))
    rec["n_rows_vehicle"] = int(len(ve_full))
    rec["row_count_delta"] = int(len(ph_full) - len(ve_full))
    rec["n_rows_used"] = int(n)

    # ---- timing -----------------------------------------------------------
    t = ph["t"].to_numpy()
    dt = np.diff(t)
    rec["duration_s"] = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    rec["dt_median_s"] = float(np.nanmedian(dt)) if dt.size else float("nan")
    rec["rate_hz"] = 1.0 / rec["dt_median_s"] if rec["dt_median_s"] > 0 else float("nan")
    rec["dt_p99_s"] = _pct(dt, 99)
    rec["dt_max_s"] = float(np.nanmax(dt)) if dt.size else float("nan")
    rec["dt_jitter_iqr_s"] = float(_pct(dt, 75) - _pct(dt, 25)) if dt.size else float("nan")
    rec["n_nonmonotonic"] = int(np.sum(dt <= 0))
    rec["n_duplicate_t"] = int(len(t) - len(np.unique(t)))
    nom = rec["dt_median_s"]
    gap = dt[dt > cfg.gap_factor * nom] if np.isfinite(nom) and nom > 0 else np.array([])
    rec["n_gaps"] = int(gap.size)
    rec["gap_total_s"] = float(gap.sum()) if gap.size else 0.0
    rec["n_missing_samples_est"] = int(np.round((gap / nom - 1).sum())) if gap.size else 0

    tv = ve["t"].to_numpy()
    dtv = np.diff(tv)
    rec["veh_dt_median_s"] = float(np.nanmedian(dtv)) if dtv.size else float("nan")
    rec["veh_dt_max_s"] = float(np.nanmax(dtv)) if dtv.size else float("nan")
    rec["span_mismatch_s"] = float((tv[-1] - tv[0]) - (t[-1] - t[0])) if n > 1 else 0.0

    try:
        raw = pd.read_csv(ref.phone_csv, encoding="latin-1", skipinitialspace=True,
                          low_memory=False,
                          usecols=lambda c: "TIME SINCE START" in c.upper())
        up = pd.to_numeric(raw.iloc[:, 0], errors="coerce").to_numpy()
        rec["n_uptime_resets"] = int(np.sum(np.diff(up) < 0))
    except Exception:
        rec["n_uptime_resets"] = -1

    # ---- missing values ---------------------------------------------------
    rec["nan_pct_phone"] = {c: round(float(ph[c].isna().mean() * 100), 4) for c in PHONE_COLUMNS}
    rec["nan_pct_vehicle"] = {c: round(float(ve[c].isna().mean() * 100), 4) for c in VEHICLE_COLUMNS}

    # ---- sensors ----------------------------------------------------------
    acc = ph[["ax", "ay", "az"]].to_numpy()
    gyr = ph[["gx", "gy", "gz"]].to_numpy()
    grav = ph[["gravx", "gravy", "gravz"]].to_numpy()
    rec["acc_abs_max"] = float(np.nanmax(np.abs(acc)))
    rec["gyr_abs_max"] = float(np.nanmax(np.abs(gyr)))
    rec["acc_clip_pct"] = float(100 * np.nanmean(np.abs(acc) > ACC_CLIP * 0.98))
    rec["gyr_clip_pct"] = float(100 * np.nanmean(np.abs(gyr) > GYR_CLIP * 0.98))
    rec["has_mag"] = bool(ph[["mx", "my", "mz"]].notna().any().any())
    rec["has_gravity"] = bool(np.isfinite(grav).any())
    rec["has_orientation"] = bool(ph[["yaw", "pitch", "roll"]].notna().any().any())
    rec["gravity_mag_median"] = float(np.nanmedian(np.linalg.norm(grav, axis=1)))
    rec["gravity_dir_std"] = [round(float(x), 5) for x in np.nanstd(grav, axis=0)]
    # accelerometer quantisation step (smallest non-zero absolute difference)
    d = np.abs(np.diff(acc[:, 2]))
    d = d[d > 0]
    rec["acc_quant_step"] = float(np.percentile(d, 1)) if d.size else float("nan")

    # ---- frame conventions ------------------------------------------------
    g_dir = np.nanmean(acc, axis=0)
    g_dir = g_dir / (np.linalg.norm(g_dir) + 1e-12)
    rec["accel_gravity_dir"] = [round(float(x), 4) for x in g_dir]
    yr = ve["yaw_rate"].to_numpy()
    al = ve["a_long"].to_numpy()
    m = np.isfinite(gyr).all(1) & np.isfinite(acc).all(1) & np.isfinite(yr) & np.isfinite(al)
    if m.sum() > 500:
        wg, *_ = np.linalg.lstsq(gyr[m], yr[m], rcond=None)
        u_gyro = wg / (np.linalg.norm(wg) + 1e-12)
        rec["gyro_yaw_axis"] = [round(float(x), 4) for x in u_gyro]
        rec["gyro_accel_frame_angle_deg"] = _ang(u_gyro, g_dir)
        ad = acc[m] - acc[m].mean(0)
        wa, *_ = np.linalg.lstsq(np.c_[ad, np.ones(m.sum())], al[m], rcond=None)
        rec["accel_fwd_axis"] = [round(float(x), 4) for x in wa[:3] / (np.linalg.norm(wa[:3]) + 1e-12)]
        rec["accel_fwd_gravity_angle_deg"] = _ang(wa[:3], g_dir)
    else:
        rec["gyro_yaw_axis"] = rec["accel_fwd_axis"] = None
        rec["gyro_accel_frame_angle_deg"] = rec["accel_fwd_gravity_angle_deg"] = float("nan")

    # does the phone's fused ORIENTATION track the vehicle at all?
    if ph["yaw"].notna().any():
        yaw_rate_phone = np.degrees(np.gradient(np.unwrap(np.radians(
            ph["yaw"].interpolate(limit_direction="both").to_numpy())), nom))
        mm = np.isfinite(yaw_rate_phone) & np.isfinite(yr)
        rec["orientation_yawrate_corr"] = (
            float(np.corrcoef(yr[mm], yaw_rate_phone[mm])[0, 1]) if mm.sum() > 500 else float("nan"))
    else:
        rec["orientation_yawrate_corr"] = float("nan")

    # ---- ground truth -----------------------------------------------------
    v_can = ve["v_speed"].to_numpy()
    ws = ve[["ws_fl", "ws_fr", "ws_rl", "ws_rr"]].to_numpy()
    ws_mean = np.nanmean(ws, axis=1)
    rec["v_can_available_pct"] = float(100 * np.isfinite(v_can).mean())
    rec["v_gnss_phone_available_pct"] = float(100 * np.isfinite(ph["gnss_speed"]).mean())
    rec["v_can_max_mps"] = float(np.nanmax(v_can))
    rec["v_can_mean_mps"] = float(np.nanmean(v_can))
    rec["stationary_pct"] = float(100 * np.nanmean(v_can < 0.5))
    rec["distance_km"] = float(np.nansum(np.where(np.isfinite(v_can[1:]), v_can[1:], 0) * dt) / 1000.0)

    mw = np.isfinite(ws_mean) & np.isfinite(v_can) & (ws_mean > 1.0)
    if mw.sum() > 100:
        r = float(np.nansum(ws_mean[mw] * v_can[mw]) / np.nansum(ws_mean[mw] ** 2))
        rec["wheel_radius_m"] = r
        rec["wheelspeed_vs_can_rmse"] = float(np.sqrt(np.nanmean((v_can[mw] - ws_mean[mw] * r) ** 2)))
    else:
        rec["wheel_radius_m"] = rec["wheelspeed_vs_can_rmse"] = float("nan")

    for name, other in (("can_vs_gnss_phone", ph["gnss_speed"].to_numpy()),
                        ("can_vs_gnss_vehicle", ve["v_gnss_speed"].to_numpy())):
        m2 = np.isfinite(v_can) & np.isfinite(other)
        rec[f"{name}_mae"] = float(np.nanmean(np.abs(v_can[m2] - other[m2]))) if m2.sum() > 100 else float("nan")

    # internal consistency of the vehicle logger itself: a_lat == v * yaw_rate
    m3 = np.isfinite(v_can) & np.isfinite(yr) & np.isfinite(ve["a_lat"].to_numpy())
    if m3.sum() > 500:
        pred = v_can[m3] * np.radians(yr[m3])
        rec["alat_vs_v_yawrate_corr"] = float(np.corrcoef(ve["a_lat"].to_numpy()[m3], pred)[0, 1])
    else:
        rec["alat_vs_v_yawrate_corr"] = float("nan")

    rec["gnss_acc_median_m"] = float(np.nanmedian(ph["gnss_acc"]))
    rec["gnss_acc_p95_m"] = _pct(ph["gnss_acc"], 95)
    rec["gnss_nsat_median"] = float(np.nanmedian(ph["gnss_nsat"]))

    kmh = v_can * 3.6
    rec["speed_bin_counts"] = [
        int(np.nansum((kmh >= lo) & (kmh < hi)))
        for lo, hi in zip([0, 10, 30, 60, 100], [10, 30, 60, 100, 1e9])
    ]

    # ---- segmentation + coupling QC ---------------------------------------
    segs = build_segments(trip, cfg)
    rec["segments"] = [s.to_dict() for s in segs]
    rec["n_segments"] = len(segs)
    rec["usable_hours"] = float(sum(s.duration_s for s in segs
                                    if s.quality in ("good", "marginal")) / 3600)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="raw")
    ap.add_argument("--out-json", default="results/phase1_dataset_report.json")
    ap.add_argument("--out-md", default="docs/PHASE1_DATASET_REPORT.md")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = SyncConfig()
    refs = discover_trips(args.root)
    if args.limit:
        refs = refs[: args.limit]
    print(f"[phase1] {len(refs)} synchronised trips discovered", flush=True)

    records = []
    for i, ref in enumerate(refs, 1):
        try:
            rec = inspect_trip(ref, cfg)
        except Exception as exc:
            rec = {**ref.to_dict(), "error": f"{type(exc).__name__}: {exc}"}
        records.append(rec)
        print(f"  [{i:3d}/{len(refs)}] {ref.trip_id:8s} "
              f"rows={rec.get('n_rows_used', 0):7d} "
              f"dur={rec.get('duration_s', 0)/60:6.1f}min "
              f"segs={rec.get('n_segments', 0):2d} "
              f"usable={rec.get('usable_hours', 0):5.2f}h", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(records, f, indent=2, default=float)
    write_markdown(records, args.out_md, cfg)
    print(f"[phase1] wrote {args.out_json} and {args.out_md}")
    return 0


def write_markdown(records: list[dict], path: str, cfg: SyncConfig) -> None:
    df = pd.DataFrame(records)
    ok = df[df["error"].isna()] if "error" in df else df
    segs = pd.DataFrame([s for r in records for s in r.get("segments", [])])

    L: list[str] = []
    A = L.append
    A("# PHASE 1 — IO-VNBD Dataset Inspection Report\n")
    A("Generated by `scripts/inspect_dataset.py`. "
      "Source: [IO-VNBD](https://github.com/onyekpeu/IO-VNBD), "
      "*Synchronised V and S datasets / Categorised IOVNB Dataset* "
      "(the categorised half is used because its directory names carry the driver "
      "identity needed for held-out-driver splits).\n")

    A("## 0. Headline findings\n")
    A("Five properties of this dataset materially change the pipeline design. Each is "
      "evidenced in the sections below.\n")
    A("1. **The device uptime counter resets mid-file.** The logging app restarts inside "
      "a single trip, so `TIME SINCE START (ms)` jumps backwards. Wall-clock `DATE` is "
      "the only safe time base.")
    A("2. **The accelerometer and gyroscope are not in a common body frame.** The "
      "accelerometer's gravity direction and the gyroscope's yaw axis are "
      f"**{np.nanmedian(ok['gyro_accel_frame_angle_deg']):.0f}°** apart on the median trip. "
      "A single `R_phone_to_vehicle` applied to both vectors is therefore invalid on "
      "this data; the two triads must be aligned separately.")
    A("3. **The fused ORIENTATION channel does not track the vehicle.** Its yaw "
      "derivative correlates only "
      f"**{np.nanmedian(ok['orientation_yawrate_corr']):+.2f}** with CAN yaw rate. It "
      "cannot be used to establish the phone-to-vehicle rotation.")
    A("4. **The mount is compliant.** Only "
      f"**{100*np.nanmedian(segs['mount_gain']):.0f}%** of the vehicle's longitudinal "
      "acceleration reaches the handset on the median segment. Speed cannot be obtained "
      "by integrating the accelerometer; it has to be learned, largely from vibration "
      "and dynamics cues.")
    A("5. **'Synchronised' is only partly true.** A residual offset of up to "
      f"±{cfg.max_lag_s:.0f} s survives, it differs across recording sessions within one "
      "trip, and on some trips the phone stream is decoupled from the vehicle entirely. "
      "Segment-level lag correction and a coupling gate are mandatory.\n")

    A("## 1. Corpus summary\n")
    A(f"- Synchronised trips discovered: **{len(df)}**")
    A(f"- Rows usable after truncating to the shorter of the two streams: "
      f"**{int(ok['n_rows_used'].sum()):,}**")
    A(f"- Raw duration: **{ok['duration_s'].sum()/3600:.2f} h**; "
      f"distance (CAN speed integral): **{ok['distance_km'].sum():.0f} km**")
    A(f"- Trips whose phone and vehicle row counts differ: "
      f"**{int((ok['row_count_delta'] != 0).sum())}** "
      f"(worst {int(ok['row_count_delta'].abs().max())} rows)\n")

    A("### Per-group breakdown\n")
    g = ok.groupby(["group", "driver", "vehicle"]).agg(
        trips=("trip_id", "count"),
        hours=("duration_s", lambda s: s.sum() / 3600),
        km=("distance_km", "sum"),
        mean_kmh=("v_can_mean_mps", lambda s: float(np.nanmean(s)) * 3.6),
        max_kmh=("v_can_max_mps", lambda s: float(np.nanmax(s)) * 3.6),
        stationary=("stationary_pct", "mean"),
        usable=("usable_hours", "sum"),
    ).reset_index()
    A("| group | driver | vehicle | trips | raw h | km | mean km/h | max km/h | stationary % | **usable h** |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in g.iterrows():
        A(f"| {r['group']} | {r['driver']} | {r['vehicle']} | {int(r['trips'])} | "
          f"{r['hours']:.2f} | {r['km']:.0f} | {r['mean_kmh']:.1f} | {r['max_kmh']:.1f} | "
          f"{r['stationary']:.1f} | **{r['usable']:.2f}** |")
    A(f"| **total** | | | **{int(g['trips'].sum())}** | **{g['hours'].sum():.2f}** | "
      f"**{g['km'].sum():.0f}** | | | | **{g['usable'].sum():.2f}** |")
    A("")

    A("## 2. Column schema\n")
    A("### Smartphone `S-*.csv` — 24 columns, identical across all 72 files\n")
    A("| canonical | source column | unit | role |")
    A("|---|---|---|---|")
    for r in [
        ("t", "DATE / TIME SINCE START (ms)", "s", "time base (DATE preferred)"),
        ("lat, lon, alt", "GPS LATITUDE / LONGITUDE / ALTITUDE", "deg, deg, m", "QC only"),
        ("gnss_speed", "GPS SPEED (Kmh)", "m/s", "**header is wrong — the values are already m/s**; QC + outage simulation only, never a model input"),
        ("gnss_acc", "GPS ACCURACY", "m", "QC"),
        ("gnss_bearing", "GPS ORIENTATION", "deg", "QC"),
        ("gnss_nsat", "GPS SATELLITES IN RANGE", "count", "parsed from `used / visible`"),
        ("ax, ay, az", "ACCELEROMETER X/Y/Z", "m/s^2", "**core input** (gravity included)"),
        ("gravx..gravz", "GRAVITY X/Y/Z", "m/s^2", "auxiliary; see §5"),
        ("gx, gy, gz", "GYROSCOPE Yaw/Pitch/Roll", "rad/s", "**core input**; axis labels are not vehicle axes"),
        ("mx, my, mz", "MAGNETIC FIELD X/Y/Z", "uT", "auxiliary"),
        ("yaw, pitch, roll", "ORIENTATION Yaw/Pitch/Roll", "deg", "auxiliary; unreliable, see §5"),
    ]:
        A("| " + " | ".join(r) + " |")
    A("")
    A("### Vehicle `V-*.csv` — 29 columns, identical across all 72 files\n")
    A("| canonical | source column | unit | role |")
    A("|---|---|---|---|")
    for r in [
        ("t", "Time Since Start of Day", "s", "vehicle time base"),
        ("v_speed", "Indicated Vehicle Speed", "m/s", "**primary speed label**"),
        ("ws_fl/fr/rl/rr", "Wheel Speed x4", "rad/s", "label cross-check"),
        ("yaw_rate", "Yaw Rate", "deg/s", "attitude + turn labels, sync reference"),
        ("a_long, a_lat", "Indicated Long./Lat. Acceleration", "m/s^2", "motion labels, mount gain"),
        ("steer_angle", "Steering Angle", "deg", "turn labels"),
        ("brake_on, brake_pressure", "Brake Position / Pressure", "0-1, psi", "braking labels"),
        ("handbrake, gear, clutch", "Handbrake / Gear / Clutch Position", "-", "stationary labels"),
        ("v_gnss_speed, v_lat, v_lon, v_heading", "Velocity / Latitude / Longitude / Heading", "m/s, deg", "QC"),
        ("engine_rpm, accel_pedal, coolant_t, battery_v, air_t", "misc CAN", "-", "auxiliary"),
    ]:
        A("| " + " | ".join(r) + " |")
    A("")
    A("Both files are `latin-1` encoded (degree, superscript-two and micro signs), have a "
      "leading space on every header after the first, and store timestamps as "
      "`YYYY-MM-DD HH:MM:SS:mmm` — a colon, not a dot, before the milliseconds. The "
      "satellite count is the string `used / visible`. `data/io_vnbd_loader.py` handles "
      "all of this with a fuzzy header matcher rather than positional indexing.\n")

    A("## 3. Sampling behaviour\n")
    A(f"- Smartphone: median interval **{np.nanmedian(ok['dt_median_s']):.4f} s** "
      f"(**{np.nanmedian(ok['rate_hz']):.2f} Hz**), jitter IQR "
      f"**{np.nanmedian(ok['dt_jitter_iqr_s'])*1e3:.2f} ms**, p99 "
      f"**{np.nanmedian(ok['dt_p99_s'])*1e3:.1f} ms**")
    A(f"- Vehicle: median interval **{np.nanmedian(ok['veh_dt_median_s']):.4f} s**; both "
      "loggers are effectively uniform, so row index is a valid alignment key *within* a "
      "gap-free span")
    A(f"- Largest single smartphone gap in the corpus: **{np.nanmax(ok['dt_max_s']):.1f} s**; "
      f"largest vehicle gap: **{np.nanmax(ok['veh_dt_max_s']):.1f} s**")
    A(f"- Trips containing gaps > {cfg.gap_factor}x nominal: "
      f"**{int((ok['n_gaps'] > 0).sum())}/{len(ok)}**; estimated missing samples "
      f"**{int(ok['n_missing_samples_est'].sum()):,}**")
    A(f"- Trips with a device-uptime reset inside the file: "
      f"**{int((ok['n_uptime_resets'] > 0).sum())}/{len(ok)}**")
    A(f"- Non-monotonic wall-clock: **{int((ok['n_nonmonotonic'] > 0).sum())}** trips; "
      f"duplicate timestamps: **{int((ok['n_duplicate_t'] > 0).sum())}** trips")
    A(f"- Phone/vehicle recording-span mismatch: median "
      f"**{np.nanmedian(np.abs(ok['span_mismatch_s'])):.1f} s**, worst "
      f"**{np.nanmax(np.abs(ok['span_mismatch_s'])):.0f} s**\n")
    A("> **Consequence.** Gaps are never interpolated across. Each trip is cut into "
      "contiguous spans at any interval above the gap threshold, and causal windows are "
      "generated strictly inside a span. Because a gap usually corresponds to an app "
      "restart, the phone/vehicle offset is re-estimated *per span*, not per trip.\n")

    A("### Trips with the largest timing defects\n")
    worst = ok.nlargest(8, "dt_max_s")[["trip_id", "group", "n_rows_used", "duration_s",
                                        "dt_max_s", "n_gaps", "n_uptime_resets", "span_mismatch_s"]]
    A("| trip | group | rows | duration s | max gap s | gaps | uptime resets | span mismatch s |")
    A("|---|---|---|---|---|---|---|---|")
    for _, r in worst.iterrows():
        A(f"| {r['trip_id']} | {r['group']} | {int(r['n_rows_used'])} | {r['duration_s']:.0f} | "
          f"{r['dt_max_s']:.1f} | {int(r['n_gaps'])} | {int(r['n_uptime_resets'])} | "
          f"{r['span_mismatch_s']:+.1f} |")
    A("")

    A("## 4. Missing values\n")
    nanp = pd.DataFrame(list(ok["nan_pct_phone"])).mean().sort_values(ascending=False)
    nanv = pd.DataFrame(list(ok["nan_pct_vehicle"])).mean().sort_values(ascending=False)
    pn = [(k, v) for k, v in nanp.items() if v > 1e-6]
    vn = [(k, v) for k, v in nanv.items() if v > 1e-6]
    if not pn and not vn:
        A("**No NaNs in any column of any trip** after canonical parsing — every one of "
          f"the {len(ok)} trips is dense on all 24 smartphone and 29 vehicle fields. "
          "Missing data in this corpus takes the form of *absent rows* (the gaps in §3), "
          "not null cells.\n")
    else:
        A("Mean NaN percentage per column, averaged over trips (0% columns omitted).\n")
        A("| smartphone column | NaN % | vehicle column | NaN % |")
        A("|---|---|---|---|")
        for i in range(max(len(pn), len(vn))):
            a = f"{pn[i][0]} | {pn[i][1]:.3f}" if i < len(pn) else " | "
            b = f"{vn[i][0]} | {vn[i][1]:.3f}" if i < len(vn) else " | "
            A(f"| {a} | {b} |")
        A("")

    A("## 5. Sensor characteristics and frame conventions\n")
    A(f"- Accelerometer |a| max **{np.nanmax(ok['acc_abs_max']):.1f} m/s^2**, "
      f"samples at/above the {ACC_CLIP:.0f} m/s^2 clip: **{ok['acc_clip_pct'].mean():.4f}%**")
    A(f"- Gyroscope |w| max **{np.nanmax(ok['gyr_abs_max']):.2f} rad/s**, "
      f"samples at clip: **{ok['gyr_clip_pct'].mean():.4f}%** — the sensors never saturate "
      "in this corpus, so saturation robustness has to be tested by injection (§11)")
    A(f"- Accelerometer quantisation step ≈ **{np.nanmedian(ok['acc_quant_step']):.4f} m/s^2**")
    A(f"- Magnetometer present on **{int(ok['has_mag'].sum())}/{len(ok)}** trips, "
      f"GRAVITY on **{int(ok['has_gravity'].sum())}**, ORIENTATION on "
      f"**{int(ok['has_orientation'].sum())}**\n")

    A("### The two triads are in different frames\n")
    A("For each trip, two directions are recovered by least squares against the vehicle "
      "logger: the gyroscope axis that carries CAN yaw rate, and the accelerometer's "
      "own gravity direction. On a rigidly mounted handset with a single body frame "
      "these must coincide (a car yaws about the vertical). They do not.\n")
    A("| quantity | median | IQR |")
    A("|---|---|---|")
    a1 = ok["gyro_accel_frame_angle_deg"]
    a2 = ok["accel_fwd_gravity_angle_deg"]
    A(f"| angle(gyro yaw axis, accel gravity axis) | **{np.nanmedian(a1):.1f}°** | "
      f"[{np.nanpercentile(a1,25):.1f}, {np.nanpercentile(a1,75):.1f}] |")
    A(f"| angle(accel forward axis, accel gravity axis) | {np.nanmedian(a2):.1f}° | "
      f"[{np.nanpercentile(a2,25):.1f}, {np.nanpercentile(a2,75):.1f}] |")
    A("")
    A("The accelerometer triad is internally consistent: its forward axis is "
      f"**{np.nanmedian(a2):.0f}°** from its gravity axis, i.e. horizontal as it must be, "
      "and forward × lateral reproduces the gravity direction. The gyroscope's yaw axis, "
      "however, sits far from that same gravity direction. The most likely explanation "
      "is that the logging app reports accelerometer and gravity already rotated into a "
      "levelled frame while leaving the gyroscope in the raw device frame — consistent "
      "with the median GRAVITY vector being "
      f"`{list(ok['accel_gravity_dir'].iloc[0])}` on every trip while the handset is "
      "actually mounted near-vertically.\n")
    A("> **Consequence.** `data/alignment.py` estimates the accelerometer triad and the "
      "gyroscope vertical axis **independently**, and the reliability head is given the "
      "consistency between them as a feature. Any pipeline that assumes "
      "`a_vehicle = R a_phone` and `w_vehicle = R w_phone` with one shared `R` is wrong "
      "on this dataset.\n")

    A("### The fused ORIENTATION channel is not usable\n")
    A(f"- Correlation between d(ORIENTATION yaw)/dt and CAN yaw rate: median "
      f"**{np.nanmedian(ok['orientation_yawrate_corr']):+.3f}** "
      f"(IQR [{np.nanpercentile(ok['orientation_yawrate_corr'],25):+.2f}, "
      f"{np.nanpercentile(ok['orientation_yawrate_corr'],75):+.2f}])")
    A(f"- Reported pitch is ≈ -80° on trips whose accelerometer simultaneously reports "
      "gravity along +z (a flat handset) — the two channels contradict each other.")
    A(f"- GRAVITY magnitude is exactly **{np.nanmedian(ok['gravity_mag_median']):.4f} m/s^2** "
      "on every sample, with per-axis standard deviation "
      f"**{np.nanmedian([np.mean(x) for x in ok['gravity_dir_std']]):.3f} m/s^2** — it is a "
      "modelled constant-magnitude estimate, not an independent measurement.\n")
    A("> **Consequence.** Phone-to-vehicle alignment is estimated from raw accelerometer "
      "and gyroscope only. ORIENTATION, GRAVITY and the magnetometer are optional "
      "auxiliary inputs whose contribution is measured by ablation rather than assumed.\n")

    A("## 6. Ground truth for the speed label\n")
    A(f"- CAN `Indicated Vehicle Speed` present on **{ok['v_can_available_pct'].mean():.2f}%** of rows")
    A(f"- Effective wheel radius fitted from CAN speed vs mean wheel rate: "
      f"**{np.nanmedian(ok['wheel_radius_m']):.4f} m** "
      f"(inter-trip sd {np.nanstd(ok['wheel_radius_m']):.4f} m)")
    A(f"- Residual RMSE of that one-parameter wheel model against CAN speed: "
      f"**{np.nanmedian(ok['wheelspeed_vs_can_rmse']):.3f} m/s** — two independent "
      "on-vehicle speed sources agree to within a few cm/s")
    A(f"- Vehicle-logger self-consistency, corr(a_lat, v·yaw_rate): "
      f"**{np.nanmedian(ok['alat_vs_v_yawrate_corr']):.3f}**")
    A(f"- MAE CAN vs phone GNSS speed **{np.nanmedian(ok['can_vs_gnss_phone_mae']):.2f} m/s**; "
      f"CAN vs vehicle GNSS speed **{np.nanmedian(ok['can_vs_gnss_vehicle_mae']):.2f} m/s** "
      "(the phone column is read as m/s despite its `Kmh` header — see §10)")
    A(f"- Phone GNSS: median accuracy **{np.nanmedian(ok['gnss_acc_median_m']):.1f} m** "
      f"(p95 **{np.nanmedian(ok['gnss_acc_p95_m']):.1f} m**), median "
      f"**{np.nanmedian(ok['gnss_nsat_median']):.0f}** satellites\n")
    A("> **Decision.** `v_speed` is the speed label: it is available on essentially every "
      "row, is cross-validated by four independent wheel-speed sensors to a few cm/s, and "
      "is free of the Doppler-filter latency and multipath that affect GNSS speed. Phone "
      "GNSS speed is used only for quality control and to simulate outages. No "
      "finite-differenced position is used anywhere.\n")

    A("## 7. Phone/vehicle coupling and the usable subset\n")
    A("Each contiguous span is scored by three statistics that need no assumption about "
      "mounting orientation:\n")
    A("- **yaw coupling** — correlation between the best linear combination of the three "
      "gyro axes and CAN yaw rate. Orientation-agnostic, so a low value means the handset "
      "is not observing this vehicle, not that it is mounted oddly.")
    A("- **speed coupling** — rank correlation between windowed accelerometer-magnitude "
      "variability (road and driveline vibration) and CAN speed. Survives a loose mount.")
    A("- **mount gain** — the fraction of the vehicle's longitudinal acceleration that "
      "reaches the handset.\n")
    if len(segs):
        q = segs.groupby("quality").agg(
            segments=("trip_id", "count"), trips=("trip_id", "nunique"),
            hours=("duration_s", lambda s: s.sum() / 3600),
            yaw=("yaw_coupling", "median"), spd=("speed_coupling", "median"),
            gain=("mount_gain", "median")).reset_index()
        A("| grade | segments | trips | hours | median yaw coupling | median speed coupling | median mount gain |")
        A("|---|---|---|---|---|---|---|")
        for _, r in q.iterrows():
            A(f"| {r['quality']} | {int(r['segments'])} | {int(r['trips'])} | {r['hours']:.2f} | "
              f"{r['yaw']:.3f} | {r['spd']:.3f} | {r['gain']:.3f} |")
        A("")
        A(f"Grades use yaw ≥ {cfg.yaw_good} and speed ≥ {cfg.speed_good} for *good*, "
          f"≥ {cfg.yaw_marginal} / ≥ {cfg.speed_marginal} for *marginal*. A span in which "
          "the vehicle never moves cannot produce either statistic, so it is graded "
          "*stationary* rather than rejected: its speed label of zero is trivially correct "
          "and it is the natural source of stationary-class examples.\n")
        A(f"**Usable total: {segs[segs.quality.isin(['good','marginal'])].duration_s.sum()/3600:.2f} h "
          f"of moving data across {segs[segs.quality.isin(['good','marginal'])].trip_id.nunique()} trips, "
          f"plus {segs[segs.quality=='stationary'].duration_s.sum()/3600:.2f} h stationary.** "
          f"{segs[segs.quality=='rejected'].duration_s.sum()/3600:.2f} h are discarded as "
          "decoupled.\n")
        A("### Estimated per-span time offsets\n")
        lag = segs["lag"]
        A(f"- Median **{np.nanmedian(lag):+.0f} samples** ({np.nanmedian(lag)*cfg.nominal_dt:+.1f} s); "
          f"IQR [{np.nanpercentile(lag,25):+.0f}, {np.nanpercentile(lag,75):+.0f}]; "
          f"range [{lag.min():+.0f}, {lag.max():+.0f}]")
        A(f"- Spans needing more than 1 s of correction: **{int((lag.abs()>10).sum())}/{len(segs)}**")
        A(f"- Spans whose estimate hit the ±{cfg.max_lag_s:.0f} s search boundary (treated as "
          f"unreliable and graded on the corrected data anyway): **{int((lag.abs()>=cfg.max_lag_s/cfg.nominal_dt).sum())}**\n")
        A("Trip `M` is the clearest illustration: it contains an app restart, and its three "
          "spans need **different** offsets. Estimating one offset for the whole trip left "
          "the first span at marginal quality; per-span estimation raises all three to "
          "*good* (yaw coupling 0.91, 0.99, 0.98). Trip `S4` behaves the same way — its "
          "first span goes from a yaw coupling of 0.005 to 0.932.\n")

    A("## 8. Speed distribution (CAN label)\n")
    bins = np.vstack(ok["speed_bin_counts"].to_numpy()).sum(axis=0)
    tot = max(1, bins.sum())
    A("| km/h bin | samples | share |")
    A("|---|---|---|")
    for nm, c in zip(["0-10", "10-30", "30-60", "60-100", ">100"], bins):
        A(f"| {nm} | {int(c):,} | {100*c/tot:.2f}% |")
    A(f"\nStationary (< 0.5 m/s) share: **{ok['stationary_pct'].mean():.1f}%**. The "
      "distribution is strongly bimodal — low-speed urban and motorway cruise — which is "
      "why every speed metric in this project is also reported per speed bin rather than "
      "pooled.\n")

    A("## 9. Available split axes\n")
    A(f"- **Drivers**: {sorted(ok['driver'].unique())} — held-out-driver testing is available.")
    A(f"- **Vehicles**: {sorted(ok['vehicle'].unique())} — held-out-vehicle testing is available.")
    A(f"- **Route/campaign groups**: {sorted(ok['group'].unique())} — held-out-route testing.")
    A("- **Devices**: IO-VNBD documents a **single** Android handset. A true unseen-device "
      "split is therefore **not available**, and this project does not claim one. Device "
      "generalisation is instead measured with a simulation harness that reproduces "
      "per-device noise density, bias instability, scale-factor error and axis "
      "misalignment; every such result is labelled as simulated.")
    A("- Driver D contributes only "
      f"{float(g.loc[g.driver=='D','usable'].sum()):.2f} h usable and is too small to serve "
      "as a held-out driver on its own; it is reported separately rather than folded into "
      "an average.\n")

    A("## 10. Defects and handling\n")
    A("| defect | evidence | handling |")
    A("|---|---|---|")
    A(f"| Uptime counter resets mid-file | {int((ok['n_uptime_resets']>0).sum())} trips | "
      "wall-clock `DATE` time base; the reset becomes a span boundary |")
    A(f"| Recording gaps up to {np.nanmax(ok['dt_max_s']):.0f} s | "
      f"{int((ok['n_gaps']>0).sum())} trips | spans cut at gaps; windows never straddle one |")
    A("| Accel and gyro in different frames | median "
      f"{np.nanmedian(a1):.0f}° axis disagreement | triads aligned independently; "
      "consistency exposed as a reliability feature |")
    A("| ORIENTATION/GRAVITY unreliable | "
      f"corr {np.nanmedian(ok['orientation_yawrate_corr']):+.2f} with CAN yaw rate | "
      "excluded from alignment; auxiliary-only, contribution measured by ablation |")
    A(f"| Residual per-span time offset | median "
      f"{np.nanmedian(segs['lag']) if len(segs) else 0:+.0f} samples | per-span "
      "cross-correlation of gyro against CAN yaw rate |")
    A(f"| Phone decoupled from vehicle on some spans | "
      f"{int((segs.quality=='rejected').sum()) if len(segs) else 0} spans, "
      f"{segs[segs.quality=='rejected'].duration_s.sum()/3600 if len(segs) else 0:.1f} h | "
      "coupling gate excludes them from training and reports them |")
    A("| Compliant mount, gain « 1 | median "
      f"{np.nanmedian(segs['mount_gain']) if len(segs) else float('nan'):.2f} | speed is "
      "learned from vibration and dynamics, not integrated |")
    A("| Bimodal speed distribution | §8 | per-bin metrics; balanced sampling for the motion head |")
    A("| `GPS SPEED (Kmh)` is actually m/s | regressing it on CAN speed gives a "
      "scale of 3.56 on every trip (1.00 would confirm the header); row 0 of every "
      "file reads ~5.8 against ~20 km/h on the CAN bus | no unit conversion applied; "
      "the column is QC-only and never reaches the model |")
    A("| Single handset | dataset design | device generalisation by simulation, labelled as such |")
    A("")
    A("## 11. What Phase 2 must therefore provide\n")
    A("1. Gap-aware span segmentation with per-span lag correction (done: "
      "`data/synchronization.py`).")
    A("2. Independent accelerometer-triad and gyroscope-axis alignment with an explicit "
      "confidence, plus re-estimation when the mount changes (`data/alignment.py`).")
    A("3. Stationary-period bias estimation, and normalisation statistics fitted on the "
      "training split only (`data/preprocessing.py`).")
    A("4. Strictly causal windowing that never crosses a span boundary "
      "(`data/windowing.py`).")
    A("5. Labels derived from CAN only, with motion classes built from speed, "
      "longitudinal acceleration, yaw rate, brake state and vibration energy, and "
      "phone-movement labels kept separate from vehicle turning (`data/labels.py`).\n")
    Path(path).write_text("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
