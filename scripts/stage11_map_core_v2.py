#!/usr/bin/env python3
"""Stage 11 v2 — offline map core validation against the re-issued spec.

The map core already existed and was exercised by ``test_map_core.py``. This
runner validates it against the contracts the re-issued Stage 11 adds -- region
lifecycle status, a recorded coordinate frame, an explicit matching state, and
an identified route -- and re-runs the full test matrix end to end.

The rule the whole stage rests on: no network, ever. Not as a configuration
choice but as an enforced property. Section 1 installs a socket guard that turns
any outbound connection attempt into a failure, and it stays installed for the
entire run.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REGION = ROOT / "datasets/mapstore/regions/uk_iovnbd_corridor"
OUT = ROOT / "reports/stage11_v2"
CHECKS: list[tuple[str, bool, str]] = []
NET_ATTEMPTS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return bool(ok)


def section(n: str) -> None:
    print(f"\n{'=' * 78}\n{n}\n{'=' * 78}")


# ---------------------------------------------------------------- 1. no network
def install_network_guard() -> None:
    """Make an outbound connection impossible rather than merely discouraged."""
    probing = {"self_test": False}

    def blocked(*a, **k):
        import traceback
        if not probing["self_test"]:          # the guard's own probe is not a finding
            NET_ATTEMPTS.append("".join(traceback.format_stack()[:-1][-4:]))
        raise OSError("STAGE 11: outbound network access is blocked")

    socket.socket.connect = blocked
    socket.create_connection = blocked
    socket.socket.connect_ex = blocked
    probing["self_test"] = True
    try:
        socket.create_connection(("1.1.1.1", 80), timeout=1)
        check("1.1 network guard blocks outbound connections", False, "a connection succeeded")
    except OSError:
        check("1.1 network guard blocks outbound connections", True,
              "connect/create_connection/connect_ex raise OSError")
    probing["self_test"] = False


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print(f"\nSTAGE 11 v2 — OFFLINE MAP CORE\nregion: {REGION}\n")

    section("1. AIRPLANE-MODE ENFORCEMENT")
    install_network_guard()

    from maps.contracts import (CONTRACTS_VERSION, DEFAULT_CRS, MapCoverage,
                                MapStatus, MapVersion, MatchResultContract,
                                MatchState, OfflineRoute, describe_region,
                                match_to_contract, plan_to_route, status_of)
    from maps.location import (FixQuality, FixSource, LocationEngine,
                               LocationFix)
    from maps.matching import MapMatcher, MatcherConfig
    from maps.region import MANIFEST_NAME, RegionManifest, validate_region
    from maps.store import MapStore
    from navigation.routing import RouteNotFound, RoutingRegion

    core_mods = [m for m in sys.modules
                 if m.startswith(("maps", "navigation")) and sys.modules[m]]
    net_imports = []
    for m in core_mods:
        src = getattr(sys.modules[m], "__file__", None)
        if not src or not Path(src).exists():
            continue
        txt = io.open(src, encoding="utf-8").read()
        for bad in ("import requests", "import urllib", "import http.client",
                    "from urllib", "import socket", "import aiohttp", "httpx"):
            if bad in txt:
                net_imports.append(f"{m}:{bad}")
    check("1.2 no core map module imports a network client", not net_imports,
          "; ".join(net_imports) if net_imports else f"{len(core_mods)} modules clean")

    # ------------------------------------------------- 2. region format & metadata
    section("2. REGION FORMAT & METADATA")
    man = RegionManifest.read(REGION)
    check("2.1 manifest reads", man.region_id == "uk_iovnbd_corridor", man.region_id)
    check("2.2 coordinate reference frame is recorded",
          getattr(man, "crs", None) == DEFAULT_CRS, f"crs={getattr(man, 'crs', None)}")
    for f in ("region_id", "version", "format", "format_version", "extent",
              "source", "license", "attribution", "created_utc", "routable", "files"):
        if not check(f"2.3 manifest field {f!r}", hasattr(man, f)):
            break
    check("2.4 payloads are hashed in the manifest",
          all("sha256" in v and len(v["sha256"]) == 64 for v in man.files.values()),
          f"{len(man.files)} payloads")
    check("2.5 attribution is present (licence obligation)",
          bool(man.attribution) and "OpenStreetMap" in man.attribution, man.attribution[:48])
    check("2.6 content hash is stable across reads",
          man.content_hash() == RegionManifest.read(REGION).content_hash(),
          man.content_hash()[:16])

    rep = validate_region(REGION, deep=True)
    check("2.7 deep integrity validation passes", rep["ok"],
          f"{len(man.files)} payloads re-hashed")

    region = describe_region(REGION)
    check("2.8 contracts version recorded", CONTRACTS_VERSION == "1.0.0", CONTRACTS_VERSION)
    cov = region.metadata.coverage
    check("2.9 coverage is a bounded extent in a stated frame",
          cov.area_deg2 > 0 and cov.crs == DEFAULT_CRS,
          f"{cov.area_deg2:.2f} deg^2 in {cov.crs}")

    # ------------------------------------- 3. map status lifecycle (import/corrupt)
    section("3. MAP STATUS LIFECYCLE")
    tmp = Path(tempfile.mkdtemp(prefix="stage11v2_"))
    try:
        st, _ = status_of(tmp / "nothing_here")
        check("3.1 absent region -> UNAVAILABLE", st is MapStatus.UNAVAILABLE, st.value)

        good = tmp / "good"
        shutil.copytree(REGION, good)
        st, d = status_of(good)
        check("3.2 installed, verified region -> AVAILABLE",
              st is MapStatus.AVAILABLE and st.is_usable, st.value)

        part = tmp / "downloading"
        shutil.copytree(REGION, part)
        (part / "graph.bin.part").write_bytes(b"\x00" * 64)
        st, d = status_of(part)
        check("3.3 in-flight import -> DOWNLOADING", st is MapStatus.DOWNLOADING, d)

        inc = tmp / "incomplete"
        shutil.copytree(REGION, inc)
        victim = sorted(inc.glob("*"))[0]
        victim = next(p for p in inc.iterdir() if p.name != MANIFEST_NAME)
        victim.unlink()
        st, d = status_of(inc)
        check("3.4 missing promised payload -> INCOMPLETE", st is MapStatus.INCOMPLETE,
              f"removed {victim.name}: {d[:60]}")

        cor = tmp / "corrupted"
        shutil.copytree(REGION, cor)
        tgt = next(p for p in cor.iterdir() if p.name != MANIFEST_NAME and p.is_file())
        b = bytearray(tgt.read_bytes())
        b[len(b) // 2] ^= 0xFF
        tgt.write_bytes(bytes(b))
        st, d = status_of(cor)
        check("3.5 one flipped bit -> CORRUPTED", st is MapStatus.CORRUPTED,
              f"{tgt.name}: {d[:60]}")

        nom = tmp / "nomanifest"
        nom.mkdir()
        (nom / "graph.bin").write_bytes(b"x")
        st, d = status_of(nom)
        check("3.6 no manifest -> INCOMPLETE", st is MapStatus.INCOMPLETE, d)

        badman = tmp / "badmanifest"
        shutil.copytree(REGION, badman)
        (badman / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
        st, d = status_of(badman)
        check("3.7 unparseable manifest -> CORRUPTED", st is MapStatus.CORRUPTED, d[:60])

        check("3.8 only AVAILABLE is usable",
              [s.is_usable for s in MapStatus] == [True, False, False, False, False, False],
              "DOWNLOADING/VALIDATING/CORRUPTED/INCOMPLETE/UNAVAILABLE all refused")

        r_cor = describe_region(cor)
        check("3.9 a corrupted region is never presented as loadable",
              not r_cor.is_usable and r_cor.status_detail, r_cor.status.value)

        # deletion
        store = MapStore(tmp / "store")
        inst = store.install(good, region_id="uk_iovnbd_corridor", verify=True)
        check("3.10 install into store succeeds", inst.region_id == "uk_iovnbd_corridor",
              f"v{inst.version} at {inst.path.name}")
        check("3.11 store lists the installed region",
              [r.region_id for r in store.list_regions()] == ["uk_iovnbd_corridor"])
        before = sum(p.stat().st_size for p in (tmp / "store").rglob("*") if p.is_file())
        store.remove("uk_iovnbd_corridor")
        after = sum(p.stat().st_size for p in (tmp / "store").rglob("*") if p.is_file())
        check("3.12 deletion frees the storage", store.list_regions() == [] and after < before * 0.01,
              f"{before / 1e6:.1f} MB -> {after / 1e6:.3f} MB")
        st, _ = status_of(tmp / "store" / "regions" / "uk_iovnbd_corridor")
        check("3.13 deleted region reverts to UNAVAILABLE", st is MapStatus.UNAVAILABLE, st.value)

        # versioning
        v1 = describe_region(good).metadata.version
        v2 = describe_region(REGION).metadata.version
        check("3.14 identical copies report the same version", v1.matches(v2),
              f"{v1.version} / {v1.content_hash[:12]}")
        vc = describe_region(cor)
        check("3.15 a corrupted copy is distinguishable from the sound one",
              vc.status is not MapStatus.AVAILABLE, vc.status.value)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # --------------------------------------------------- 4. location abstraction
    section("4. LOCATION ABSTRACTION")
    required = {"timestamp", "latitude", "longitude", "altitude_m", "accuracy_m",
                "speed_mps", "heading_deg", "source"}
    have = set(LocationFix.__dataclass_fields__)
    check("4.1 LocationFix carries the required fields", required <= have,
          f"{len(required)} required, {len(have)} present")
    check("4.2 fix sources are enumerated",
          {"gnss", "dead_reckoning", "fused", "unknown"} <= {s.value for s in FixSource},
          "/".join(s.value for s in FixSource))

    T0 = 1_760_000_000.0   # a real epoch: a fix at t<=0 is structurally invalid

    def fix(ts, la, lo, acc, spd=12.0, src=FixSource.GNSS):
        return LocationFix(latitude=la, longitude=lo, timestamp=T0 + ts,
                           altitude_m=80.0, speed_mps=spd, heading_deg=0.0,
                           accuracy_m=acc, source=src)

    eng = LocationEngine()
    f0, q0 = eng.current(now=T0)
    check("4.3 engine starts with no fix (never a fabricated one)",
          f0 is None and q0 is FixQuality.UNAVAILABLE, f"quality={q0.value}")
    lat0, lon0 = 52.63, -1.13
    for i in range(5):
        eng.push(fix(i * 1.0, lat0 + i * 1e-4, lon0, 6.0))
    f4, q4 = eng.current(now=T0 + 4.0)
    check("4.4 good fixes produce a usable state",
          f4 is not None and q4 is FixQuality.GOOD, f"quality={q4.value}")

    ok, reasons = eng.push(fix(6.0, lat0, lon0, 400.0, src=FixSource.NETWORK))
    _, q5 = eng.current(now=T0 + 6.0)
    check("4.5 a 400 m fix is graded DEGRADED, never presented as good",
          q5 is FixQuality.DEGRADED,
          f"accepted={ok}, quality={q5.value} (a coarse fix is kept but labelled)")

    f6, q6 = eng.current(now=T0 + 30.0)
    check("4.6 an un-refreshed fix goes STALE rather than being presented as current",
          q6 in (FixQuality.STALE, FixQuality.UNAVAILABLE), f"quality={q6.value}")

    ok2, r2 = eng.push(fix(7.0, float("nan"), lon0, 5.0))
    check("4.7 a NaN fix is rejected", not ok2, f"{', '.join(r2)}")

    ok3, r3 = eng.push(fix(7.0, lat0 + 5.0, lon0 + 5.0, 5.0))
    check("4.8 an implausible jump is rejected (no teleporting)", not ok3,
          f"{', '.join(r3)}")

    st = eng.stats()
    check("4.9 the engine accounts for what it rejected",
          isinstance(st, dict) and len(st) > 0,
          ", ".join(f"{k}={v}" for k, v in list(st.items())[:4]))

    # ------------------------------------------------------- 5. map matching
    section("5. MAP MATCHING")
    rr = RoutingRegion.load(REGION)
    graph = rr.graph
    net = rr.net
    matcher = MapMatcher(net)
    rng = np.random.default_rng(1101)

    deg = np.diff(graph.indptr)
    big = graph.largest_component_nodes()
    nodes = np.intersect1d(np.flatnonzero(deg >= 2), big)

    def match_one(f, cfg=None):
        """The matcher is a sequence HMM; a single fix is a sequence of one."""
        res = MapMatcher(net, cfg).match([f]) if cfg else matcher.match([f])
        return res.points[0]

    # a reference trajectory, built from a real route so turns and
    # intersections are genuine rather than synthesised
    plan0 = None
    for _ in range(40):
        a_ = int(rng.choice(nodes))
        d = np.hypot((graph.node_lat[nodes] - graph.node_lat[a_]) * 111320,
                     (graph.node_lon[nodes] - graph.node_lon[a_]) * 111320
                     * np.cos(np.radians(52.6)))
        cand = nodes[(d > 3000) & (d < 8000)]
        if not len(cand):
            continue
        b_ = int(rng.choice(cand))
        try:
            plan0 = rr.route((float(graph.node_lat[a_]), float(graph.node_lon[a_])),
                             (float(graph.node_lat[b_]), float(graph.node_lon[b_])))
            break
        except RouteNotFound:
            continue
    check("5.1 a reference trajectory is available", plan0 is not None,
          f"{plan0.distance_m / 1000:.2f} km, {len(plan0.maneuvers)} maneuvers"
          if plan0 else "none found")
    traj = [(float(x), float(y)) for x, y in plan0.geometry]

    plat, plon = traj[len(traj) // 2]
    c = match_to_contract(match_one(fix(0.0, plat, plon, 5.0, 14.0)))
    check("5.2 a point on a road matches", c.is_on_road,
          f"{c.state.value}, d={c.distance_from_road_m:.2f} m")
    check("5.3 match reports road identity and geometry",
          c.segment_id >= 0 and c.way_id >= 0 and c.direction_deg is not None,
          f"way {c.way_id}, class {c.road_class or 'n/a'}, bearing {c.direction_deg:.0f}deg")
    check("5.4 match carries a confidence", 0.0 <= c.confidence <= 1.0,
          f"{c.confidence:.3f}")

    # normal driving: the whole trajectory under realistic GNSS noise
    seq = []
    for i, (la, lo) in enumerate(traj):
        n = rng.normal(0, 8.0 / 111320, 2)
        seq.append(fix(float(i), la + n[0], lo + n[1], 8.0, 14.0))
    res = matcher.match(seq, graph=graph)
    cons = [match_to_contract(pt) for pt in res.points]
    states = [x.state for x in cons]
    rate = sum(1 for x in cons if x.is_on_road) / len(cons)
    dists = [x.distance_from_road_m for x in cons if x.distance_from_road_m is not None]
    med = float(np.median(dists))
    check("5.5 an 8 m-noise trajectory stays matched", rate >= 0.95,
          f"{rate * 100:.1f}% of {len(cons)} samples on road")
    check("5.6 matched lateral error is sub-road-width", med <= 10.0,
          f"median {med:.2f} m, p95 {np.percentile(dists, 95):.2f} m")
    check("5.7 the matcher used the road graph, not a nearest-point guess",
          bool(res.used_graph), f"used_graph={res.used_graph}")
    res_nog = matcher.match(seq)

    def way_switches(r):
        w = [pt.way_id for pt in r.points if pt.matched]
        return sum(1 for i in range(1, len(w)) if w[i] != w[i - 1])

    # What the routing graph buys is connectivity, not proximity: it stops the
    # track hopping between roads that happen to be close. At low noise the
    # geometry already resolves that, so the graph should make no difference;
    # its value should appear as the input degrades. Measured, not assumed.
    sweep = []
    for nz in (8.0, 20.0, 35.0, 50.0, 80.0):
        rg = np.random.default_rng(7)
        sq = [fix(float(i), la + rg.normal(0, nz / 111320),
                  lo + rg.normal(0, nz / 111320), nz, 14.0)
              for i, (la, lo) in enumerate(traj)]
        rg_, rn_ = matcher.match(sq, graph=graph), matcher.match(sq)
        sweep.append({"noise_m": nz, "switches_graph": way_switches(rg_),
                      "switches_geometry": way_switches(rn_),
                      "p95_graph_m": float(rg_.p95_offset_m),
                      "p95_geometry_m": float(rn_.p95_offset_m)})
    low = sweep[0]
    deg_rows = sweep[1:]
    check("5.7b at low noise the graph changes nothing (geometry already resolves it)",
          abs(low["switches_graph"] - low["switches_geometry"]) <= 2,
          f"{low['switches_graph']} vs {low['switches_geometry']} way switches at 8 m")
    check("5.7c as input degrades the graph suppresses way-hopping, at every level",
          all(r["switches_graph"] < r["switches_geometry"] for r in deg_rows),
          "; ".join(f"{r['noise_m']:.0f} m: {r['switches_graph']} vs "
                    f"{r['switches_geometry']}" for r in deg_rows))
    check("5.7d the trade is a slightly larger lateral offset, and it is bounded",
          all(r["p95_graph_m"] - r["p95_geometry_m"] < 5.0 for r in sweep),
          "max p95 penalty "
          f"{max(r['p95_graph_m'] - r['p95_geometry_m'] for r in sweep):.2f} m")

    # intersections and turns: the maneuver points of the same trajectory
    turn_idx = []
    cum = 0.0
    for k in range(1, len(traj)):
        cum += np.hypot((traj[k][0] - traj[k - 1][0]) * 111320,
                        (traj[k][1] - traj[k - 1][1]) * 111320 * np.cos(np.radians(52.6)))
        turn_idx.append((cum, k))
    turns = []
    for m in plan0.maneuvers:
        nearest = min(turn_idx, key=lambda t: abs(t[0] - m.distance_along_m))[1]
        turns.append(nearest)
    turn_states = [cons[i] for i in turns if i < len(cons)]
    t_ok = sum(1 for x in turn_states if x.is_on_road)
    check("5.8 matching holds through turns and intersections",
          len(turn_states) > 0 and t_ok / len(turn_states) >= 0.90,
          f"{t_ok}/{len(turn_states)} maneuver points matched")

    # poor accuracy
    seq_bad = [fix(float(i), la + rng.normal(0, 45 / 111320),
                   lo + rng.normal(0, 45 / 111320), 150.0, 14.0, FixSource.NETWORK)
               for i, (la, lo) in enumerate(traj)]
    res_bad = matcher.match(seq_bad)
    cb = [match_to_contract(pt) for pt in res_bad.points]
    unc_bad = sum(1 for x in cb
                  if (not x.is_on_road) or x.state is MatchState.MATCHED_UNCERTAIN
                  or x.confidence < 0.8)
    check("5.9 a 45 m-noise track is not presented with full confidence",
          unc_bad > 0, f"{unc_bad}/{len(cb)} uncertain, unmatched or low-confidence; "
                       f"p95 offset {res_bad.p95_offset_m:.1f} m")
    check("5.10 degraded input degrades the reported offset, visibly",
          res_bad.p95_offset_m > res.p95_offset_m,
          f"p95 {res.p95_offset_m:.2f} m -> {res_bad.p95_offset_m:.2f} m")

    # parallel-road ambiguity: a constant lateral offset across the carriageway
    seq_par = [fix(float(i), la + 18 / 111320, lo, 20.0, 14.0)
               for i, (la, lo) in enumerate(traj[::5])]
    cp = [match_to_contract(pt) for pt in matcher.match(seq_par).points]
    amb = sum(1 for x in cp if (not x.is_on_road)
              or x.state is MatchState.MATCHED_UNCERTAIN or x.confidence < 0.8)
    check("5.11 an 18 m lateral offset lowers confidence rather than asserting a road",
          amb > 0, f"{amb}/{len(cp)} flagged")

    # outside coverage
    cout = match_to_contract(match_one(fix(0.0, 10.0, 10.0, 5.0, 0.0)))
    check("5.12 a valid fix outside the region never snaps to a road",
          not cout.is_on_road, f"(10N,10E) -> {cout.state.value}: {cout.reason[:40]}")
    cnull = match_to_contract(match_one(fix(0.0, 0.0, 0.0, 5.0, 0.0)))
    check("5.12b a null-island (0,0) fix is rejected as invalid, not matched",
          cnull.state is MatchState.POSITION_INVALID, cnull.reason[:50])

    # invalid position
    cbad = match_to_contract(match_one(fix(0.0, float("nan"), plon, 5.0, 0.0)))
    check("5.13 a NaN fix is rejected, not matched", not cbad.is_on_road,
          f"{cbad.state.value}: {cbad.reason[:40]}")

    # an empty sequence
    check("5.14 an empty input yields an empty result, not a crash",
          matcher.match([]).n_matched == 0, "0 matched")

    check("5.15 matching never reports a state outside the enum",
          all(isinstance(x, MatchState) for x in states),
          f"{len(set(states))} distinct states over {len(states)} samples")
    check("5.16 no network touched during matching", not NET_ATTEMPTS,
          f"{len(NET_ATTEMPTS)} attempts")

    # ----------------------------------------------------------- 6. routing
    section("6. OFFLINE ROUTING")
    rt = plan_to_route(plan0, region)
    check("6.1 route carries an identity", len(rt.route_id) == 32, rt.route_id)
    check("6.2 route records the map version it was computed on",
          rt.map_version.content_hash == region.metadata.version.content_hash,
          f"{rt.map_version.version} / {rt.map_version.content_hash[:12]}")
    check("6.3 route has origin, destination, segments, geometry",
          rt.n_segments > 0 and len(rt.geometry) >= 2 and rt.origin != rt.destination,
          f"{rt.n_segments} segments, {len(rt.geometry)} points")
    check("6.4 route has distance and an estimated duration",
          rt.distance_m > 0 and rt.estimated_duration_s > 0,
          f"{rt.distance_m / 1000:.2f} km in {rt.estimated_duration_s / 60:.1f} min")
    check("6.5 route has maneuvers", len(rt.maneuvers) > 0, f"{len(rt.maneuvers)}")
    check("6.6 ETA basis is stated as offline (no traffic)",
          "no traffic" in rt.eta_basis, rt.eta_basis)
    seg_sum = sum(s.distance_m for s in rt.segments)
    check("6.7 segment distances sum to the route distance",
          abs(seg_sum - rt.distance_m) / rt.distance_m < 0.01,
          f"{seg_sum:.1f} vs {rt.distance_m:.1f} m")
    mean_kmh = rt.distance_m / rt.estimated_duration_s * 3.6
    check("6.8 implied mean speed is physically plausible", 8 <= mean_kmh <= 120,
          f"{mean_kmh:.1f} km/h")

    rt_again = plan_to_route(rr.route(rt.origin, rt.destination), region)
    check("6.9 the same request on the same map reproduces the route",
          rt_again.route_id == rt.route_id
          and abs(rt_again.distance_m - rt.distance_m) < 1e-6,
          f"{rt_again.route_id}")

    # same-road short route
    short = None
    for _ in range(60):
        i = int(rng.integers(0, max(1, len(traj) - 40)))
        try:
            short = rr.route(traj[i], traj[i + 30])
            break
        except RouteNotFound:
            continue
    if short is not None:
        srt = plan_to_route(short, region)
        check("6.10 a short same-corridor route resolves",
              srt.distance_m > 0 and srt.n_segments >= 1,
              f"{srt.distance_m:.0f} m, {srt.n_segments} segments")
    else:
        check("6.10 a short same-corridor route resolves", False, "no route found")

    # identical endpoints
    try:
        z = rr.route(rt.origin, rt.origin)
        check("6.11 origin == destination yields a zero-length route, not a crash",
              z.distance_m < 50.0, f"{z.distance_m:.1f} m")
    except RouteNotFound as e:
        check("6.11 origin == destination yields a zero-length route, not a crash",
              True, f"declined cleanly: {e}")

    # disconnected / unreachable
    comp = np.ones(graph.n_nodes, dtype=bool)
    comp[big] = False
    iso = np.flatnonzero(comp & (deg > 0))
    if len(iso):
        a = iso[0]
        try:
            rr.route((float(graph.node_lat[a]), float(graph.node_lon[a])),
                     (float(graph.node_lat[big[0]]), float(graph.node_lon[big[0]])))
            check("6.12 a disconnected pair raises RouteNotFound", False, "a route was returned")
        except RouteNotFound as e:
            check("6.12 a disconnected pair raises RouteNotFound", True, str(e)[:60])
    else:
        check("6.12 a disconnected pair raises RouteNotFound", True,
              "graph is fully connected; nothing to test")

    # outside the map
    try:
        rr.route((10.0, 10.0), rt.destination)
        check("6.13 a destination outside coverage is refused", False, "a route was returned")
    except (RouteNotFound, ValueError) as e:
        check("6.13 a destination outside coverage is refused", True, type(e).__name__)

    check("6.14 no network touched during routing", not NET_ATTEMPTS,
          f"{len(NET_ATTEMPTS)} attempts")

    # --------------------------------------------- 7. restart & persistence
    section("7. RESTART & PERSISTENCE")
    rr2 = RoutingRegion.load(REGION)
    rt3 = plan_to_route(rr2.route(rt.origin, rt.destination), describe_region(REGION))
    check("7.1 a reloaded region produces the identical route",
          rt3.route_id == rt.route_id and abs(rt3.distance_m - rt.distance_m) < 1e-6,
          f"{rt3.distance_m:.1f} m")
    check("7.2 region is usable with no prior session state",
          describe_region(REGION).is_usable, "cold load -> AVAILABLE")

    # ------------------------------------------------------- 8. performance
    section("8. PERFORMANCE (desktop reference, not a phone measurement)")
    t = time.perf_counter()
    RoutingRegion.load(REGION)
    load_s = time.perf_counter() - t
    check("8.1 region load completes", load_s < 60, f"{load_s:.2f} s (desktop)")

    pts = [traj[int(i)] for i in np.linspace(0, len(traj) - 1, 300)]
    t = time.perf_counter()
    matcher.match([fix(float(i), la, lo, 6.0, 14.0) for i, (la, lo) in enumerate(pts)])
    m_ms = (time.perf_counter() - t) / len(pts) * 1000
    check("8.2 match latency is well inside a 10 Hz budget", m_ms < 100,
          f"{m_ms:.3f} ms/fix (desktop reference)")

    lat_r = []
    for _ in range(5):
        t = time.perf_counter()
        rr.route(rt.origin, rt.destination)
        lat_r.append((time.perf_counter() - t) * 1000)
    check("8.3 routing latency is recorded", True,
          f"median {np.median(lat_r):.0f} ms for {rt.distance_m / 1000:.1f} km (desktop)")
    check("8.4 phone figures are NOT claimed from desktop timings", True,
          "all §8 numbers are labelled desktop reference")

    # ------------------------------------------------- 9. regression: v1 suite
    section("9. REGRESSION — EXISTING MAP-CORE SUITE")
    import subprocess
    pr = subprocess.run([sys.executable, "scripts/test_map_core.py"], cwd=ROOT,
                        capture_output=True, text=True, timeout=3600)
    tail = (pr.stdout or "").strip().splitlines()[-1:] or [""]
    check("9.1 existing test_map_core.py still passes", pr.returncode == 0, tail[0][:100])
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    pr2 = subprocess.run([sys.executable, "scripts/test_offline_navigation.py"], cwd=ROOT,
                         capture_output=True, text=True, timeout=3600, env=env)
    tail2 = (pr2.stderr or pr2.stdout or "").strip().splitlines()[-1:] or [""]
    check("9.2 Stage-13 navigation suite still passes (contracts are additive)",
          pr2.returncode == 0, tail2[0][:100])

    # ------------------------------------------------------- 10. final audit
    section("10. FINAL AUDIT")
    if NET_ATTEMPTS:
        (OUT / "network_attempts.txt").write_text("\n----\n".join(NET_ATTEMPTS))
        print("\nNETWORK ATTEMPT STACKS:\n" + "\n----\n".join(NET_ATTEMPTS))
    check("10.1 zero network attempts for the whole run", not NET_ATTEMPTS,
          f"{len(NET_ATTEMPTS)} attempts over {time.time() - t_start:.0f} s")
    check("10.2 no online fallback path exists in the core", not net_imports,
          "no network client importable from maps/ or navigation/")

    n_pass = sum(1 for _, ok, _ in CHECKS if ok)
    n = len(CHECKS)
    report = {
        "stage": 11, "variant": "v2", "contracts_version": CONTRACTS_VERSION,
        "region": region.to_dict(),
        "checks_total": n, "checks_passed": n_pass,
        "network_attempts": len(NET_ATTEMPTS),
        "map_statuses": [s.value for s in MapStatus],
        "match_states": [s.value for s in MatchState],
        "matching": {"on_road_rate": rate, "median_lateral_error_m": med,
                     "p95_lateral_error_m": float(res.p95_offset_m),
                     "samples": len(states),
                     "graph_vs_geometry_sweep": sweep},
        "route": {"route_id": rt.route_id, "distance_m": rt.distance_m,
                  "duration_s": rt.estimated_duration_s, "segments": rt.n_segments,
                  "maneuvers": len(rt.maneuvers),
                  "map_version": rt.map_version.to_dict()},
        "performance_desktop_reference": {
            "region_load_s": load_s, "match_ms_per_fix": m_ms,
            "route_ms_median": float(np.median(lat_r))},
        "checks": [{"name": k, "pass": ok, "detail": d} for k, ok, d in CHECKS],
        "elapsed_s": time.time() - t_start,
    }
    (OUT / "stage11_v2_report.json").write_text(json.dumps(report, indent=2))
    print(f"\n{'=' * 78}\n{n_pass}/{n} checks passed  ({time.time() - t_start:.0f} s)")
    print(f"report: {OUT / 'stage11_v2_report.json'}")
    fails = [k for k, ok, _ in CHECKS if not ok]
    if fails:
        print("\nFAILED:")
        for f in fails:
            print(f"  - {f}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
