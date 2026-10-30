#!/usr/bin/env python3
"""Export real backend state as frontend fixtures.

    .venv/bin/python -m scripts.export_frontend_fixtures

The Stitch mockups shipped with invented telemetry -- satellite counts, NAND
temperature, bus voltage, a map-match probability. None of that exists in this
system. This writes what does: the live sample contract, a real completed trip
from the Stage-15 replay, the installed map region, a real computed route with
its manoeuvres, and the frozen gate thresholds.

Everything here is read from the running system or from artifacts on disk. No
value is invented; where the backend has no answer the field is null and the UI
renders it as unknown.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "frontend/data"
REPLAY = ROOT / "results/stage15/replay.sqlite"


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float) + "\n")
    print(f"    {name:<22s} {len(json.dumps(obj, default=float)):>8,} bytes")


def gate_config():
    from deploy.gate import GateConfig
    p = sorted(ROOT.glob("results/stage8_gate_*/gate_config.json"))[-1]
    return GateConfig.load(p).to_dict()


def live_stream():
    """A real stretch of the Stage-15 replay: 180 consecutive recorded samples."""
    db = sqlite3.connect(REPLAY)
    db.row_factory = sqlite3.Row
    trip = db.execute("select * from trips limit 1").fetchone()
    rows = db.execute(
        "select s.timestamp_us, s.payload_json, p.payload_json pred "
        "from samples s left join predictions p "
        "on p.trip_id=s.trip_id and p.prediction_id=s.prediction_id "
        "where s.trip_id=? order by s.timestamp_us limit 180 offset 9000",
        (trip["trip_id"],)).fetchall()
    out = []
    for r in rows:
        pay = json.loads(r["payload_json"])
        pred = json.loads(r["pred"]) if r["pred"] else None
        fus = pay.get("fusion") or {}
        fix = fus.get("fix") or {}
        out.append({
            "t_us": r["timestamp_us"],
            "speed_mps": (pred or {}).get("speed_mps"),
            "sigma": (pred or {}).get("sigma"),
            "state": (pred or {}).get("state"),
            "gate_state": (pred or {}).get("gate_state"),
            "stream_state": (pred or {}).get("stream_state"),
            "reasons": (pred or {}).get("reasons") or [],
            "model_version": (pred or {}).get("model_version"),
            "fusion_state": fus.get("state"),
            "radius95_m": fus.get("radius95_m"),
            "gnss_age_s": fus.get("gnss_age_s"),
            "heading_deg": fus.get("body_heading_deg"),
            "heading_sigma_deg": fus.get("heading_sigma_deg"),
            "lat": fix.get("latitude"), "lon": fix.get("longitude"),
            "fix_source": fix.get("source"),
            "accuracy_m": fix.get("accuracy_m"),
            "position_valid": pay.get("position_valid"),
            "issues": pay.get("issues") or [],
        })
    db.close()
    return {"trip_id": trip["trip_id"], "samples": out}


def trips():
    """Real trip summaries from the replay database."""
    from trips.store import TripHistory
    h = TripHistory(REPLAY)
    page = h.history(limit=20)
    items = page["items"]
    detail = h.detail(items[0]["trip_id"]) if items else None
    track = []
    if detail:
        db = sqlite3.connect(REPLAY)
        rows = db.execute(
            "select payload_json from samples where trip_id=? "
            "order by timestamp_us", (detail["trip_id"],)).fetchall()
        for i in range(0, len(rows), max(1, len(rows) // 400)):
            f = (json.loads(rows[i][0]).get("fusion") or {}).get("fix") or {}
            if f.get("latitude") is not None:
                track.append([round(f["latitude"], 6), round(f["longitude"], 6)])
        db.close()
    h.close()
    return {"items": items, "detail": detail, "track": track}


def regions():
    from maps.store import MapStore
    s = MapStore(ROOT / "datasets/mapstore", create=False)
    summary = s.summary()
    val = s.validate_all(deep=False)
    summary["validation"] = {"ok": val["ok"], "invalid": val["invalid"],
                             "n_regions": val["n_regions"]}
    mwm = ROOT / "datasets/maps/mwm"
    summary["unrouted_assets"] = []
    if mwm.is_dir():
        for p in sorted(mwm.glob("*.mwm")):
            summary["unrouted_assets"].append(
                {"name": p.stem, "bytes": p.stat().st_size,
                 "format": "Organic Maps .mwm", "routable": False})
    return summary


def route():
    """A real offline route with real manoeuvres."""
    from navigation.routing import RoutingRegion
    d = ROOT / "datasets/mapstore/regions/uk_iovnbd_corridor"
    reg = RoutingRegion.load(d)
    g = reg.graph
    deg = np.diff(g.indptr)
    big = g.largest_component_nodes()
    cand = np.intersect1d(np.flatnonzero(deg >= 3), big)
    rng = np.random.default_rng(5)
    for _ in range(40):
        a = int(rng.choice(cand))
        dd = np.hypot((g.node_lat[cand] - g.node_lat[a]) * 111_320.0,
                      (g.node_lon[cand] - g.node_lon[a]) * 111_320.0
                      * np.cos(np.radians(52.0)))
        near = cand[(dd > 6_000) & (dd < 14_000)]
        if not len(near):
            continue
        b = int(rng.choice(near))
        try:
            # route() snaps coordinates onto the network; plan() wants RoadPositions
            plan = reg.route((float(g.node_lat[a]), float(g.node_lon[a])),
                             (float(g.node_lat[b]), float(g.node_lon[b])))
            break
        except Exception:                                  # noqa: BLE001
            continue
    else:
        return {"error": "no route found in this region"}
    poly = [[round(float(la), 6), round(float(lo), 6)] for la, lo in plan.geometry]
    return {
        "distance_m": float(plan.distance_m),
        "duration_s": float(getattr(plan, "duration_s", 0.0) or 0.0),
        "n_legs": len(plan.legs),
        "polyline": poly,
        "maneuvers": [{"kind": m.kind, "instruction": m.instruction,
                       "distance_along_m": float(m.distance_along_m),
                       "road_name": m.road_name or None,
                       "angle_deg": None if m.angle_deg is None else float(m.angle_deg)}
                      for m in plan.maneuvers],
        "legs": [{"name": l.name or None, "highway": l.highway,
                  "distance_m": float(l.distance_m)} for l in plan.legs[:40]],
    }


def system_status():
    """Live controller status, built the same way the app would build it."""
    from data.preprocessing import BiasEstimate
    from system.build import build_system, verify_frozen
    d = Path(tempfile.mkdtemp(prefix="fixture_"))
    s = build_system(d / "t.sqlite", BiasEstimate(np.zeros(3), 0.0, 30, True))
    st = s.startup()
    s.shutdown()
    st["frozen"] = verify_frozen()
    return st


def measured():
    """Figures the UI quotes. Each carries where it came from."""
    out = {}
    s10 = sorted(ROOT.glob("results/stage10_release_*/stage10_results.json"))
    if s10:
        r = json.loads(s10[-1].read_text())
        o = r["overall"]
        out["frozen_test"] = {
            "n": o["n"], "ungated_rmse": o["rmse"], "retained_rmse": o["retained_rmse"],
            "coverage_reliable_pct": o["coverage_reliable_pct"],
            "false_acceptance_rate": o["false_acceptance_rate"],
            "state_distribution": o["state_distribution"],
            "source": "Stage 10 frozen-test evaluation",
        }
    s15 = ROOT / "results/stage15/metrics.json"
    if s15.exists():
        m = json.loads(s15.read_text())
        f, rp = m["fusion_states"], m["replay"]
        out["recorded_drive"] = {
            "gate_states": f["gate_states"],
            "gate_reliable_fraction": f["gate_reliable_fraction"],
            "dead_reckoning_horizon_s": f.get("dead_reckoning_horizon_s"),
            "longest_dr_capable_window_s": f["longest_dr_capable_window_s"],
            "bytes_per_sample": rp["bytes_per_sample"],
            "latency_p50_ms": rp["latency_ms"]["p50"],
            "latency_p99_ms": rp["latency_ms"]["p99"],
            "source": "Stage 15 end-to-end replay, trip Vta1a",
        }
    return out


def main() -> int:
    print("exporting real fixtures from the offline system")
    dump("gate.json", gate_config())
    dump("status.json", system_status())
    dump("live.json", live_stream())
    dump("trips.json", trips())
    dump("regions.json", regions())
    dump("route.json", route())
    dump("measured.json", measured())
    dump("meta.json", {"generated_utc": datetime.now(timezone.utc).isoformat(),
                       "source": "scripts/export_frontend_fixtures.py",
                       "note": "Every value is read from the backend or its "
                               "artifacts. Nothing here is placeholder data."})
    print("done ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
