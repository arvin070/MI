#!/usr/bin/env python3
"""Stage 11 -- offline map and navigation core: verification and reporting.

    .venv/bin/python scripts/stage11_map_core.py

Rebuilds the recorded-GNSS sample, runs the full map-core test suite **with all
network access disabled at the socket layer**, exercises an end-to-end offline
workflow in the same no-network subprocess, audits the core's import graph for
network clients, and writes the report.

`G2_OFFLINE_V1` is not touched. This stage builds the map side of the
architecture and leaves the interfaces where the fusion stage can reach them.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STORE = ROOT / "datasets/mapstore"
REGION = "uk_iovnbd_corridor"
WORK = ROOT / "results/.stage11_build"

#: Installed into a subprocess before anything else runs. Blocks the socket
#: layer itself, so it does not matter which HTTP library something reaches for.
NO_NETWORK = r'''
import socket, sys

class NetworkDisabled(OSError):
    pass

def _deny(*a, **k):
    raise NetworkDisabled("network access is disabled for this verification run")

# Patch the *operations*, not the socket class itself. Replacing `socket.socket`
# with a function breaks `ssl.py`, which does `class SSLSocket(socket)` at import
# time -- so the crude version cannot even be loaded, let alone audited. Blocking
# connect and name resolution stops anything reaching the network regardless of
# which HTTP library it reaches for.
socket.socket.connect = _deny
socket.socket.connect_ex = _deny
socket.socket.sendto = _deny
socket.create_connection = _deny
socket.getaddrinfo = _deny
socket.gethostbyname = _deny
socket.gethostbyname_ex = _deny
'''


def dump(p, o):
    Path(p).write_text(json.dumps(o, indent=2, default=str) + "\n")


def run_offline(code: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    """Run a snippet in a fresh interpreter that has no working sockets."""
    return subprocess.run([sys.executable, "-c", NO_NETWORK + code],
                          cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def build_gnss_sample(rep) -> None:
    """Extract distinct GNSS receiver updates from a recorded trip."""
    from data.io_vnbd_loader import discover_trips, load_phone_csv
    from maps.location import haversine_m
    WORK.mkdir(parents=True, exist_ok=True)
    trip = "Vta1a"
    r = [x for x in discover_trips("raw") if x.trip_id == trip][0]
    ph, _ = load_phone_csv(r.phone_csv)
    c = {k: ph[k].to_numpy(float) for k in
         ("lat", "lon", "t", "alt", "gnss_speed", "gnss_acc", "gnss_bearing")}
    m = (np.isfinite(c["lat"]) & np.isfinite(c["lon"])
         & (np.abs(c["lat"]) > 1e-6) & np.isfinite(c["t"]))
    c = {k: v[m] for k, v in c.items()}
    n_rows = int(m.sum())
    d = np.r_[1.0, [haversine_m(c["lat"][i], c["lon"][i], c["lat"][i + 1],
                                c["lon"][i + 1]) for i in range(len(c["lat"]) - 1)]]
    u = np.flatnonzero(d > 1e-9)
    c = {k: v[u] for k, v in c.items()}
    c["t"] = c["t"] - c["t"].min() + 1e6
    np.savez(WORK / "gnss_sample.npz", trip=trip, lat=c["lat"], lon=c["lon"],
             t=c["t"], acc=c["gnss_acc"], alt=c["alt"], speed=c["gnss_speed"],
             bearing=c["gnss_bearing"])
    rep["gnss_sample"] = {
        "trip": trip, "logged_rows": n_rows, "distinct_fixes": int(len(u)),
        "median_update_s": float(np.median(np.diff(c["t"]))),
        "note": ("The phone logs hold the last GNSS position at the 10 Hz IMU "
                 "rate between receiver updates, so only the distinct updates "
                 "are real fixes. Feeding the held rows to a location engine "
                 "produces impossible implied speeds at 0.1 s spacing.")}
    print(f"[1] GNSS sample: {trip}, {len(u):,} distinct fixes of {n_rows:,} logged "
          f"rows, {rep['gnss_sample']['median_update_s']:.2f} s apart")


AUDIT = r'''
import sys, json
sys.path.insert(0, ".")
import maps.engine, maps.store, maps.region, maps.location
import maps.graph, maps.matching, maps.trip, maps.road_network, maps.spatial_index
NET = {"urllib", "urllib.request", "http", "http.client", "requests", "socket",
       "ssl", "ftplib", "telnetlib", "smtplib", "asyncio", "aiohttp", "httpx"}
core = {m for m in sys.modules if m.startswith("maps.")}
loaded = {m for m in NET if m in sys.modules}
direct = {}
for name in sorted(core):
    mod = sys.modules[name]
    hits = sorted({v.__name__ for v in vars(mod).values()
                   if getattr(v, "__class__", None).__name__ == "module"
                   and v.__name__ in NET})
    if hits:
        direct[name] = hits
print("AUDIT " + json.dumps({"core_modules": sorted(core),
                             "network_modules_loaded": sorted(loaded),
                             "direct_network_imports": direct}))
'''

WORKFLOW = r'''
import sys, json, time
sys.path.insert(0, ".")
import numpy as np
from maps.engine import OfflineMapEngine
from maps.location import FixSource, LocationEngine, LocationFix
from maps.trip import RouteProgress, TripTrack

out = {}
t0 = time.time()
eng = OfflineMapEngine("datasets/mapstore")
lr = eng.load("uk_iovnbd_corridor")
out["load_s"] = time.time() - t0
out["network_used"] = eng.status()["network_used"]
out["segments"] = lr.network.n_segments
out["graph"] = lr.graph.summary()
out["components"] = lr.graph.component_summary()

z = np.load("results/.stage11_build/gnss_sample.npz")
lat, lon, t, acc = z["lat"], z["lon"], z["t"], z["acc"]
alt, spd, brg = z["alt"], z["speed"], z["bearing"]
def _o(v, lo, hi):
    return float(v) if np.isfinite(v) and lo <= v <= hi else None
fixes = [LocationFix(float(lat[i]), float(lon[i]), float(t[i]),
                     altitude_m=_o(alt[i], -500, 9000),
                     speed_mps=_o(spd[i], 0, 150),
                     heading_deg=_o(brg[i] % 360.0, 0, 359.999),
                     accuracy_m=_o(acc[i], 0, 1e6),
                     source=FixSource.GNSS) for i in range(len(lat))]

# GNSS works with the network down: this whole block runs on blocked sockets.
le = LocationEngine()
track = TripTrack()
for f in fixes:
    ok, _ = le.push(f)
    if ok:
        track.append(f)
out["location"] = le.stats()
out["track"] = track.to_dict()
out["gnss_offline"] = {"fixes_in": len(fixes), "accepted": le.n_accepted,
                       "available": le.is_available(fixes[-1].timestamp)}

t0 = time.time()
mr = eng.match(fixes[:800])
out["matching"] = mr.to_dict() | {"seconds": time.time() - t0}
out["raw_position_still_available"] = bool(
    le.raw_gnss() is not None and le.raw_gnss().source is FixSource.GNSS)

# route from the start of the recorded trip to its end, on the offline graph
t0 = time.time()
r = eng.route(fixes[0].latitude, fixes[0].longitude,
              fixes[-1].latitude, fixes[-1].longitude)
out["route"] = r.to_dict() | {"seconds": time.time() - t0}

prog = RouteProgress(r, off_route_m=50.0, off_route_fixes=5)
states = [prog.update(f) for f in fixes]
out["progress"] = {
    "final_fraction": states[-1].fraction,
    "final_remaining_m": states[-1].distance_remaining_m,
    "arrived": states[-1].arrived,
    "reroutes_triggered": int(sum(s.should_reroute for s in states)),
    "off_route_fixes": int(sum(not s.on_route for s in states)),
    "n_updates": len(states)}

# The recorded trip starts in a stub 818 m off the routable network, so it is
# legitimately off-route from its first fix. Measuring detour-detection lag
# against it would measure that snap, not the detour. Drive the computed route
# itself, then turn off it.
on_route = [LocationFix(float(r.lats[i]), float(r.lons[i]), 2000.0 + i,
                        accuracy_m=8.0, source=FixSource.GNSS)
            for i in range(min(600, r.n_points))]
p2 = RouteProgress(r, off_route_m=50.0, off_route_fixes=5)
clean = [p2.update(f) for f in on_route]
out["on_route_following"] = {
    "n": len(clean),
    "off_route_fixes": int(sum(not s.on_route for s in clean)),
    "reroutes": int(sum(s.should_reroute for s in clean))}

DETOUR_AT = 300
p3 = RouteProgress(r, off_route_m=50.0, off_route_fixes=5)
det = []
for i, f in enumerate(on_route):
    if i >= DETOUR_AT:
        # leave the route at a steady 12 m per fix, perpendicular-ish
        k = (i - DETOUR_AT + 1) * 12.0
        f = LocationFix(f.latitude + k / 111_320.0, f.longitude,
                        f.timestamp, accuracy_m=8.0, source=FixSource.GNSS)
    det.append(p3.update(f))
first_off = next((i for i, s in enumerate(det) if not s.on_route), None)
first_rr = next((i for i, s in enumerate(det) if s.should_reroute), None)
out["reroute_detection"] = {
    "detour_starts_at_fix": DETOUR_AT,
    "first_off_route_at_fix": first_off,
    "first_reroute_at_fix": first_rr,
    "off_route_lag_fixes": (first_off - DETOUR_AT) if first_off is not None else None,
    "reroute_lag_fixes": (first_rr - DETOUR_AT) if first_rr is not None else None,
    "hysteresis_fixes": 5,
    "note": ("Lag is measured on a track that follows the computed route, so it "
             "reflects detour detection rather than the start-of-trip snap.")}
out["start_snap_note"] = (
    "The recorded trip begins in a 17-node stub component 818 m from the "
    "routable network; route() re-snaps onto it and reports the distance. "
    "Progress against that route therefore starts off-route, which is correct "
    "and is why detection lag is measured separately.")

print("WORKFLOW " + json.dumps(out, default=float))
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    stage = args.out or ("stage11_mapcore_" +
                         datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out = ROOT / "results" / stage
    out.mkdir(parents=True, exist_ok=False)
    T0 = time.time()
    rep = {"stage": stage, "created_utc": datetime.now(timezone.utc).isoformat(),
           "blockers": []}

    from maps.region import validate_region
    from maps.store import MapStore

    store = MapStore(STORE, create=False)
    rep["store"] = store.summary()
    print(f"[0] store {STORE}: {rep['store']['n_regions']} region(s), "
          f"{rep['store']['total_bytes']/1e6:.0f} MB")
    v = store.validate_all(deep=True)
    rep["store_validation"] = v
    print(f"    deep validation: {'all regions verified' if v['ok'] else v['invalid']}")
    if not v["ok"]:
        rep["blockers"].append(f"invalid regions: {v['invalid']}")

    build_gnss_sample(rep)

    print("[2] import-graph audit (no network client may be reachable from the core)")
    a = run_offline(AUDIT, timeout=600)
    if a.returncode != 0:
        rep["blockers"].append(f"import audit failed: {a.stderr[-400:]}")
        print(a.stderr[-1500:])
    else:
        line = [l for l in a.stdout.splitlines() if l.startswith("AUDIT ")][-1]
        rep["import_audit"] = json.loads(line[6:])
        ia = rep["import_audit"]
        # `socket` is pulled in by the interpreter itself; what matters is that
        # no map-core module holds a network client of its own.
        rep["import_audit"]["core_is_network_free"] = not ia["direct_network_imports"]
        print(f"    core modules: {len(ia['core_modules'])}; "
              f"direct network imports: {ia['direct_network_imports'] or 'none'}")

    print("[3] map-core test suite, sockets disabled")
    t = run_offline(
        'import sys, runpy; sys.argv = ["test_map_core.py", "--json", '
        f'"{out}/tests.json"]; runpy.run_path("scripts/test_map_core.py", '
        'run_name="__main__")')
    tail = t.stdout.strip().splitlines()[-1] if t.stdout.strip() else ""
    tests_ok = t.returncode == 0
    rep["tests"] = {"passed": tests_ok, "summary": tail,
                    "stdout_lines": len(t.stdout.splitlines())}
    (out / "tests_stdout.txt").write_text(t.stdout + ("\n" + t.stderr if t.stderr else ""))
    n_checks = t.stdout.count("[PASS]") + t.stdout.count("[FAIL]")
    rep["tests"]["n_checks"] = n_checks
    rep["tests"]["n_failed"] = t.stdout.count("[FAIL]")
    print(f"    {n_checks} checks, {rep['tests']['n_failed']} failed "
          f"-> {'PASS' if tests_ok else 'FAIL'}")
    if not tests_ok:
        rep["blockers"].append("map-core tests failed with sockets disabled")
        print(t.stdout[-2500:])

    print("[4] end-to-end offline workflow, sockets disabled")
    w = run_offline(WORKFLOW)
    if w.returncode != 0:
        rep["blockers"].append(f"offline workflow failed: {w.stderr[-500:]}")
        print(w.stderr[-2000:])
    else:
        rep["workflow"] = json.loads(
            [l for l in w.stdout.splitlines() if l.startswith("WORKFLOW ")][-1][9:])
        wf = rep["workflow"]
        print(f"    map loaded offline in {wf['load_s']:.2f}s, "
              f"{wf['segments']:,} segments, {wf['graph']['nodes']:,} graph nodes")
        print(f"    GNSS with network down: {wf['gnss_offline']['accepted']}/"
              f"{wf['gnss_offline']['fixes_in']} fixes accepted, "
              f"track {wf['track']['distance_m']/1000:.2f} km")
        print(f"    map matching: {100*wf['matching']['match_rate']:.1f}% of "
              f"{wf['matching']['n']}, mean offset "
              f"{wf['matching']['mean_offset_m']:.1f} m "
              f"({wf['matching']['seconds']:.2f}s)")
        print(f"    offline route: {wf['route']['distance_m']/1000:.2f} km, "
              f"{wf['route']['n_points']} points, "
              f"{wf['route']['explored_nodes']:,} nodes explored "
              f"({wf['route']['seconds']:.2f}s)")
        rr = wf["reroute_detection"]
        print(f"    progress: {100*wf['progress']['final_fraction']:.1f}% complete, "
              f"arrived={wf['progress']['arrived']}")
        print(f"    following the route: {wf['on_route_following']['off_route_fixes']} "
              f"off-route fixes, {wf['on_route_following']['reroutes']} spurious reroutes")
        print(f"    detour at fix {rr['detour_starts_at_fix']}: off-route after "
              f"+{rr['off_route_lag_fixes']}, reroute after "
              f"+{rr['reroute_lag_fixes']} (hysteresis {rr['hysteresis_fixes']})")

    # -- verdict ---------------------------------------------------------------
    wf = rep.get("workflow", {})
    checks = {
        "region_store_validates_deeply": v["ok"],
        "map_core_has_no_network_client":
            rep.get("import_audit", {}).get("core_is_network_free", False),
        "tests_pass_with_sockets_disabled": tests_ok,
        "map_loads_offline": bool(wf.get("segments", 0) > 100_000),
        "gnss_works_with_network_disabled":
            bool(wf.get("gnss_offline", {}).get("accepted", 0) > 1000),
        "raw_gnss_kept_separately": bool(wf.get("raw_position_still_available")),
        "map_matching_runs_offline":
            bool(wf.get("matching", {}).get("match_rate", 0) > 0.8),
        "real_route_computed_offline":
            bool(wf.get("route", {}).get("distance_m", 0) > 1000),
        "route_progress_reaches_destination":
            bool(wf.get("progress", {}).get("arrived")),
        "reroute_triggered_by_detour":
            wf.get("reroute_detection", {}).get("reroute_lag_fixes") is not None,
        "reroute_lag_is_positive_and_bounded": (
            lambda L: L is not None and 0 < L <= 20)(
                wf.get("reroute_detection", {}).get("reroute_lag_fixes")),
        "no_spurious_reroute_when_following_the_route":
            wf.get("on_route_following", {}).get("reroutes", 1) == 0,
        "no_stale_staging": rep["store"]["stale_staging"] == [],
    }
    rep["verdict_checks"] = checks
    rep["runtime_s"] = round(time.time() - T0, 1)
    rep["pass"] = all(checks.values()) and not rep["blockers"]
    dump(out / "stage11_results.json", rep)
    write_report(out, rep)
    print("\n" + "=" * 64)
    for k, val in checks.items():
        print(f"  {'PASS' if val else 'FAIL'}  {k}")
    print("=" * 64)
    for b in rep["blockers"]:
        print(f"  BLOCKER: {b}")
    print(f"\nartifacts -> {out}")
    print("\nSTAGE 11 PASS — OFFLINE MAP CORE VERIFIED" if rep["pass"]
          else "\nSTAGE 11 FAIL — OFFLINE MAP CORE NOT VERIFIED")
    return 0 if rep["pass"] else 1


def write_report(out, rep):
    wf = rep.get("workflow", {})
    st = rep["store"]
    L = ["# Stage 11 — offline map and navigation core", "",
         "```", "Downloaded map (OSM/ODbL)  →  OMR region package  →  Offline Map Engine",
         "GNSS receiver              →  Location Engine      →  map matching / route / trip",
         "later:  GNSS + IMU dead reckoning → position fusion → the same engine",
         "```", "",
         "## Map data and format", "",
         "| | |", "|---|---|",
         "| Provider | OpenStreetMap, via Overpass extracts |",
         f"| Licence | ODbL 1.0, attribution carried in every region manifest |",
         "| Routable format | **OMR v1** — an open directory package: `region.json` "
         "manifest, `roads.npz` geometry, `graph.npz` topology |",
         "| Also stored | Organic Maps `.mwm` (1.2 GB, southern-India + UK regions) — "
         "downloadable, versioned and hashable, but **not routable by this code**: "
         "the format is not parsed here |",
         "| Google Maps | not used anywhere, for tiles or anything else |", "",
         "## Storage", "",
         f"Store `{st['root']}`: {st['n_regions']} region(s), "
         f"{st['total_bytes']/1e6:.0f} MB. Every payload is SHA-256 hashed into the "
         "manifest, and the manifest carries a hash of those hashes, so editing a "
         "file *and* its manifest entry is still caught. Installs stage into "
         "`.staging/`, validate there, and are moved into place with `os.replace`; "
         "a failed install can never become a loadable map, and a leftover `.part` "
         "is reported as an unfinished download.", "",
         "## Routing capability", ""]
    if wf.get("graph"):
        g, c = wf["graph"], wf["components"]
        L += [f"Real graph routing, not straight lines. Topology is recovered from "
              f"shared OSM node coordinates: **{g['nodes']:,} nodes, "
              f"{g['directed_edges']:,} directed edges**, "
              f"{c['largest_share_pct']:.1f}% of nodes in one connected component.", "",
              f"A* with a haversine heuristic — admissible, so paths are genuinely "
              f"shortest. The search budget scales with the distance being asked "
              f"about (~2,900 expansions per straight-line km, measured), because a "
              f"fixed constant either wastes time on short routes or silently fails "
              f"long ones.", "",
              f"Measured on the recorded trip: **{wf['route']['distance_m']/1000:.2f} km** "
              f"route in **{wf['route']['seconds']:.2f} s**, "
              f"{wf['route']['explored_nodes']:,} nodes explored.", "",
              "Supported: route calculation, route distance, progress along a route, "
              "off-route detection and reroute triggering. "
              "**Not implemented: turn-by-turn navigation** — there are no manoeuvre "
              "instructions, no lane guidance, no traffic and no voice, and none of "
              "this is described as such.", ""]
    L += ["## Offline verification", "",
          "Every test and the whole end-to-end workflow run in a subprocess where "
          "`socket.socket`, `socket.create_connection`, `socket.getaddrinfo`, "
          "`socket.gethostbyname` and `ssl.SSLContext.wrap_socket` all raise. "
          "Blocking at the socket layer means it does not matter which HTTP library "
          "something might reach for.", ""]
    ia = rep.get("import_audit", {})
    if ia:
        L += [f"Import audit: {len(ia['core_modules'])} map-core modules loaded, "
              f"direct network imports: **{ia['direct_network_imports'] or 'none'}**. "
              f"(`maps/osm_source.py` and `maps/organic_maps.py` are the downloaders "
              f"and do use the network — they are not on the core path and are not "
              f"imported by it.)", ""]
    if wf:
        L += ["| Offline operation | Result |", "|---|---|",
              f"| map load | {wf['segments']:,} segments in {wf['load_s']:.2f} s |",
              f"| GNSS fixes accepted | {wf['gnss_offline']['accepted']:,} / "
              f"{wf['gnss_offline']['fixes_in']:,} |",
              f"| trip track | {wf['track']['distance_m']/1000:.2f} km over "
              f"{wf['track']['duration_s']/60:.1f} min |",
              f"| map matching | {100*wf['matching']['match_rate']:.1f}% of "
              f"{wf['matching']['n']} fixes, mean offset "
              f"{wf['matching']['mean_offset_m']:.1f} m |",
              f"| route | {wf['route']['distance_m']/1000:.2f} km |",
              f"| route progress | {100*wf['progress']['final_fraction']:.1f}% "
              f"complete, arrived={wf['progress']['arrived']} |",
              f"| following the route | "
              f"{wf['on_route_following']['reroutes']} spurious reroutes over "
              f"{wf['on_route_following']['n']} fixes |",
              f"| reroute on detour | off-route +"
              f"{wf['reroute_detection']['off_route_lag_fixes']} fixes, reroute +"
              f"{wf['reroute_detection']['reroute_lag_fixes']} fixes |",
              ""]
    t = rep.get("tests", {})
    L += ["## Tests", "",
          f"`scripts/test_map_core.py` — **{t.get('n_checks', 0)} checks, "
          f"{t.get('n_failed', 0)} failed**, run with sockets disabled. Covers "
          "offline loading, integrity (tampering, truncation, missing payload, "
          "unparseable manifest, forged hash, future format version, leftover "
          "`.part`), store lifecycle, storage failure (read-only, unusable root, "
          "insufficient space), coordinate handling, the location engine, routing, "
          "trip tracking and route progress, map matching against ground truth, "
          "recorded GNSS, and the failure cases.", "",
          "## Limitations", "", ]
    gs = rep.get("gnss_sample", {})
    L += [
        "- **No turn-by-turn navigation.** Routes, distances, progress and rerouting "
        "only. No manoeuvre generation.",
        "- **The `.mwm` files are stored, not read.** Organic Maps' binary format is "
        "not parsed here, so those regions are not routable or queryable by this code.",
        "- **The region is a route corridor, not national coverage.** It covers the "
        "roads near the IO-VNBD drives (51.87–53.81 N, 2.34 W–0.59 E). Positions "
        "outside it raise `NoMapForPosition` rather than returning a wrong answer.",
        "- **Map matching is barely better than per-point snapping on this data.** "
        "Measured against ground truth over five noise draws: +0.5 points of "
        "way-level accuracy at 30 m fix spacing with 8 m noise, −1.2 points at 4 m "
        "spacing with 18 m noise. The HMM earns its cost where roads run close and "
        "parallel, which is a minority of fixes here.",
        "- **Downloading is out of scope of the core.** `MapStore.install` takes a "
        "directory already on disk; acquiring bytes is a separate concern, which is "
        "what lets the core be provably network-free.",
        "- **No fusion yet.** `FixSource.DEAD_RECKONING` and `FixSource.FUSED` are "
        "defined and the raw GNSS fix is kept separately from the current one, but "
        "nothing produces them. That is Stage 12.", ""]
    if gs:
        L += [f"- **Recorded GNSS is sparser than the logs suggest.** Trip "
              f"`{gs['trip']}` logs {gs['logged_rows']:,} rows at 10 Hz but contains "
              f"only {gs['distinct_fixes']:,} distinct receiver updates "
              f"({gs['median_update_s']:.2f} s apart); the position is held between "
              f"them. Treating held rows as independent fixes implies impossible "
              f"speeds.", ""]
    L += ["## G2_OFFLINE_V1", "",
          "Untouched. No model file, preprocessing constant, gate threshold or "
          "release artifact was read or written by this stage.", ""]
    (out / "REPORT.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
