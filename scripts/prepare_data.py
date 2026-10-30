#!/usr/bin/env python3
"""PHASE 2 - build the windowed dataset from IO-VNBD.

Runs the whole preprocessing chain and writes a compact, memory-mappable
dataset plus the metadata needed to reproduce it:

    datasets/<name>/
        X.npy            (N, C) float32 per-sample channels
        targets.npz      speed, motion class, attitude correction, reliability
        segments.json    one record per accepted span, with its QC scores
        meta.json        channel names, configs, per-segment constants

Nothing here is split-aware: splitting happens at train time from
``segments.json``, so a single prepared dataset serves every split protocol.

Usage:  python scripts/prepare_data.py --config configs/data.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.alignment import AlignConfig, batch_alignment, online_alignment  # noqa: E402
from data.io_vnbd_loader import discover_trips, load_trip  # noqa: E402
from data.labels import (  # noqa: E402
    LabelConfig, MOTION_CLASSES, attitude_targets, motion_labels,
    reliability_targets, speed_labels,
)
from data.preprocessing import (  # noqa: E402
    FEATURE_GROUPS, PreprocConfig, build_channels, causal_features, estimate_bias,
)
from data.synchronization import SyncConfig, build_segments  # noqa: E402

ALL_GROUPS = ["imu6", "derived", "aligned", "aux", "timing"]


def wheel_radius(vehicle: pd.DataFrame) -> float:
    """Effective rolling radius fitted from CAN speed against mean wheel rate."""
    ws = vehicle[["ws_fl", "ws_fr", "ws_rl", "ws_rr"]].to_numpy(dtype=float)
    v = vehicle["v_speed"].to_numpy(dtype=float)
    w = np.nanmean(ws, axis=1)
    m = np.isfinite(w) & np.isfinite(v) & (w > 1.0)
    if m.sum() < 100:
        return 0.2745                      # corpus median from the Phase 1 report
    return float(np.nansum(w[m] * v[m]) / np.nansum(w[m] ** 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    sync_cfg = SyncConfig(**cfg.get("sync", {}))
    align_cfg = AlignConfig(**cfg.get("align", {}))
    label_cfg = LabelConfig(**cfg.get("labels", {}))
    pre_cfg = PreprocConfig(dt=sync_cfg.nominal_dt)
    accept = set(cfg.get("accept_grades", ["good", "marginal", "stationary"]))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    refs = discover_trips(cfg["root"])
    if args.limit:
        refs = refs[: args.limit]
    print(f"[prepare] {len(refs)} trips; accepting grades {sorted(accept)}", flush=True)

    X_parts: list[np.ndarray] = []
    tgt: dict[str, list[np.ndarray]] = {k: [] for k in
                                        ["v", "v_valid", "motion", "att", "c_phone",
                                         "c_sensor", "c_sampling", "c_align",
                                         "c_mount", "c_motion", "c_device",
                                         "seg_id", "gnss_speed", "yaw_rate_can",
                                         "a_long_can"]}
    seg_records: list[dict] = []
    channel_names: list[str] | None = None
    cursor = 0

    for ti, ref in enumerate(refs, 1):
        try:
            trip = load_trip(ref)
        except Exception as exc:
            print(f"  ! {ref.trip_id}: load failed ({exc})", flush=True)
            continue
        r_wheel = wheel_radius(trip.vehicle)
        kept = 0
        for seg in build_segments(trip, sync_cfg):
            if seg.quality not in accept:
                continue
            ph = trip.phone.iloc[seg.start + seg.lag: seg.stop + seg.lag].reset_index(drop=True)
            ve = trip.vehicle.iloc[seg.start: seg.stop].reset_index(drop=True)
            n = min(len(ph), len(ve))
            if n < int(round(sync_cfg.min_segment_s / sync_cfg.nominal_dt)):
                continue
            ph, ve = ph.iloc[:n], ve.iloc[:n]

            acc = ph[["ax", "ay", "az"]].to_numpy(dtype=float)
            gyr = ph[["gx", "gy", "gz"]].to_numpy(dtype=float)

            # start-up bias calibration, then correct the gyroscope
            bias = estimate_bias(acc, gyr, pre_cfg)
            gyr_c = gyr - bias.gyro_bias[None, :]

            on = online_alignment(acc, gyr_c, align_cfg)
            ref_track = batch_alignment(
                acc, gyr_c, align_cfg,
                ref_a_long=ve["a_long"].to_numpy(dtype=float),
                ref_yaw_rate=np.radians(ve["yaw_rate"].to_numpy(dtype=float)))

            feats = causal_features(acc, gyr_c, pre_cfg)
            t = ph["t"].to_numpy(dtype=float)
            dts = np.concatenate([[sync_cfg.nominal_dt], np.diff(t)])

            table: dict[str, np.ndarray] = {}
            for i, nm in enumerate(["ax", "ay", "az"]):
                table[nm] = acc[:, i]
            for i, nm in enumerate(["gx", "gy", "gz"]):
                table[nm] = gyr_c[:, i]
            table.update(feats)
            table["a_fwd"], table["a_left"] = on.a_fwd, on.a_left
            table["a_up"], table["omega_up"] = on.a_up, on.omega_up
            table["c_align_geo"] = on.c_align
            for nm in ["mx", "my", "mz", "gravx", "gravy", "gravz"]:
                table[nm] = ph[nm].to_numpy(dtype=float)
            table["dt_norm"] = dts / sync_cfg.nominal_dt

            X, names = build_channels(ALL_GROUPS, table)
            if channel_names is None:
                channel_names = names
            elif names != channel_names:
                raise RuntimeError("channel order changed between segments")

            v, v_valid = speed_labels(ve, r_wheel, label_cfg)
            motion = motion_labels(ve, on, v, label_cfg)
            att = attitude_targets(on, ref_track)
            att_err = np.linalg.norm(att, axis=1)
            rel = reliability_targets(on, att_err, dts, acc, gyr_c,
                                      mount_gain=float(seg.mount_gain)
                                      if np.isfinite(seg.mount_gain) else 0.0,
                                      device_score=1.0, cfg=label_cfg)

            X_parts.append(X)
            tgt["v"].append(v.astype(np.float32))
            tgt["v_valid"].append(v_valid.astype(bool))
            tgt["motion"].append(motion.astype(np.int64))
            tgt["att"].append(att.astype(np.float32))
            for k in ["c_phone", "c_sensor", "c_sampling", "c_align",
                      "c_mount", "c_motion", "c_device"]:
                tgt[k].append(rel[k].astype(np.float32))
            tgt["seg_id"].append(np.full(n, len(seg_records), dtype=np.int32))
            tgt["gnss_speed"].append(ph["gnss_speed"].to_numpy(np.float32))
            tgt["yaw_rate_can"].append(ve["yaw_rate"].to_numpy(np.float32))
            tgt["a_long_can"].append(ve["a_long"].to_numpy(np.float32))

            rec = seg.to_dict()
            rec.update(seg_index=len(seg_records), start_row=cursor, stop_row=cursor + n,
                       n_rows=n, wheel_radius=r_wheel,
                       gyro_bias=[float(x) for x in bias.gyro_bias],
                       bias_valid=bool(bias.valid), bias_n=int(bias.n_calib),
                       fwd_sign_conf=float(on.fwd_sign_conf),
                       att_err_med_deg=float(np.degrees(np.median(att_err))),
                       att_yaw_med_deg=float(np.degrees(np.median(np.abs(att[:, 2])))),
                       att_tilt_med_deg=float(np.degrees(
                           np.median(np.linalg.norm(att[:, :2], axis=1)))),
                       c_phone_mean=float(rel["c_phone"].mean()))
            seg_records.append(rec)
            cursor += n
            kept += 1
        print(f"  [{ti:3d}/{len(refs)}] {ref.trip_id:8s} kept {kept} segment(s), "
              f"{cursor:,} rows total", flush=True)

    if not X_parts:
        print("[prepare] nothing accepted", file=sys.stderr)
        return 1

    X = np.concatenate(X_parts, axis=0).astype(np.float32)
    targets = {k: np.concatenate(v, axis=0) for k, v in tgt.items() if v}
    np.save(out_dir / "X.npy", X)
    np.savez_compressed(out_dir / "targets.npz", **targets)
    with open(out_dir / "segments.json", "w") as f:
        json.dump(seg_records, f, indent=2)

    meta = {
        "name": cfg["name"],
        "n_rows": int(len(X)),
        "n_channels": int(X.shape[1]),
        "channel_names": channel_names,
        "feature_groups": {g: FEATURE_GROUPS[g] for g in ALL_GROUPS},
        "motion_classes": MOTION_CLASSES,
        "dt": sync_cfg.nominal_dt,
        "configs": {"sync": sync_cfg.__dict__, "align": align_cfg.__dict__,
                    "labels": label_cfg.__dict__, "preproc": pre_cfg.__dict__},
        "accept_grades": sorted(accept),
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=float)

    # ---- summary ----------------------------------------------------------
    hrs = len(X) * sync_cfg.nominal_dt / 3600
    print(f"\n[prepare] wrote {out_dir}")
    print(f"  rows {len(X):,} ({hrs:.2f} h)  channels {X.shape[1]}  "
          f"segments {len(seg_records)}  trips {len({r['trip_id'] for r in seg_records})}")
    print(f"  X.npy {X.nbytes/1e6:.1f} MB")
    mot = targets["motion"]
    print("\n  motion class balance:")
    for i, nm in enumerate(MOTION_CLASSES):
        c = int((mot == i).sum())
        print(f"    {i} {nm:16s} {c:8,d}  {100*c/len(mot):5.2f}%")
    print(f"\n  speed label valid on {100*targets['v_valid'].mean():.2f}% of rows")
    print(f"  speed mean {targets['v'].mean()*3.6:.1f} km/h  max {targets['v'].max()*3.6:.1f} km/h")
    att = targets["att"]
    print(f"  attitude target |yaw| median {np.degrees(np.median(np.abs(att[:,2]))):.1f} deg, "
          f"tilt median {np.degrees(np.median(np.linalg.norm(att[:,:2],axis=1))):.2f} deg")
    print(f"  C_phone mean {targets['c_phone'].mean():.3f} "
          f"[p05 {np.percentile(targets['c_phone'],5):.3f}, "
          f"p95 {np.percentile(targets['c_phone'],95):.3f}]")
    sr = pd.DataFrame(seg_records)
    print("\n  segments by grade:")
    print(sr.groupby("quality").agg(n=("trip_id", "count"),
                                    hours=("n_rows", lambda s: s.sum()*sync_cfg.nominal_dt/3600),
                                    ).to_string())
    print("\n  forward-sign confidence: median "
          f"{sr['fwd_sign_conf'].median():.3f}")
    print(f"  start-up bias calibration succeeded on "
          f"{int(sr['bias_valid'].sum())}/{len(sr)} segments")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
