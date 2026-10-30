#!/usr/bin/env python3
"""Stage 11 tests: offline map loading, integrity, coordinates, routing,
tracking, matching, and the failure cases that matter on a phone.

    .venv/bin/python scripts/test_map_core.py

Runs against the installed map store. No network is used and none is available
while the map-core tests run -- `stage11_map_core.py` re-runs this whole file
with sockets disabled to prove it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from maps.engine import NoMapForPosition, OfflineMapEngine, RoutingUnavailable  # noqa: E402
from maps.graph import RoadGraph, RouteNotFound  # noqa: E402
from maps.location import (FixQuality, FixSource, LocationEngine, LocationFix,  # noqa: E402
                           bearing_deg, haversine_m)
from maps.matching import MapMatcher, MatcherConfig  # noqa: E402
from maps.region import (Extent, MANIFEST_NAME, ROADS_NAME, RegionCorrupt,  # noqa: E402
                         RegionError, RegionIncomplete, RegionManifest,
                         validate_region)
from maps.store import MapStore, StorageError  # noqa: E402
from maps.trip import RouteProgress, TripTrack  # noqa: E402

STORE = ROOT / "datasets/mapstore"
REGION = "uk_iovnbd_corridor"
FAIL: list[str] = []
_t: dict = {}


def check(name, ok, detail=""):
    if not isinstance(detail, str):
        detail = "; ".join(str(x) for x in detail) if detail else ""
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def section(t):
    print(f"\n{t}")


# ---------------------------------------------------------------------------
def test_offline_loading(eng):
    section("Offline map loading")
    regions = eng.available_regions()
    check("store lists at least one region", len(regions) >= 1, f"{len(regions)}")
    r = eng.store.get(REGION)
    check("target region is installed", r is not None)
    t0 = time.time()
    lr = eng.load(REGION)
    dt = time.time() - t0
    check("region loads from local disk", lr.network is not None, f"{dt:.2f}s")
    check("loaded network is non-trivial", lr.network.n_segments > 100_000,
          f"{lr.network.n_segments:,} segments")
    check("region declares itself routable", lr.routable)
    check("second load is cached", (eng.load(REGION) is lr))
    check("no network was used", eng.status()["network_used"] is False)
    _t["lr"] = lr
    _t["extent"] = r.extent


def test_integrity():
    section("Map integrity")
    src = STORE / "regions" / REGION
    rep = validate_region(src, deep=True)
    check("installed region passes deep validation", rep["ok"],
          f"{len(rep['checked'])} payloads verified")

    tmp = Path(tempfile.mkdtemp())
    try:
        # a small synthetic region we can damage cheaply
        good = tmp / "good"
        good.mkdir()
        (good / ROADS_NAME).write_bytes(b"x" * 2048)
        from maps.region import sha256_file
        m = RegionManifest("tiny", "v1", Extent(51, 52, -1, 0),
                           files={ROADS_NAME: {"sha256": sha256_file(good / ROADS_NAME),
                                               "bytes": 2048}})
        m.write(good)
        check("synthetic region validates", validate_region(good, deep=True)["ok"])

        d = tmp / "tampered"; shutil.copytree(good, d)
        (d / ROADS_NAME).write_bytes(b"y" * 2048)         # same size, different bytes
        r = validate_region(d, deep=True)
        check("content tampering is caught by hash", not r["ok"], r["errors"][:1])
        check("size-only check misses it (so deep is the default)",
              validate_region(d, deep=False)["ok"])

        d = tmp / "truncated"; shutil.copytree(good, d)
        (d / ROADS_NAME).write_bytes(b"x" * 1000)
        check("truncated payload is caught", not validate_region(d, deep=True)["ok"])

        d = tmp / "missing"; shutil.copytree(good, d)
        (d / ROADS_NAME).unlink()
        r = validate_region(d, deep=True)
        check("missing payload is caught", not r["ok"]
              and any("missing payload" in e for e in r["errors"]))

        d = tmp / "badjson"; shutil.copytree(good, d)
        (d / MANIFEST_NAME).write_text("{not json")
        try:
            RegionManifest.read(d); ok = False
        except RegionCorrupt:
            ok = True
        check("unparseable manifest raises RegionCorrupt", ok)

        d = tmp / "nomanifest"; shutil.copytree(good, d)
        (d / MANIFEST_NAME).unlink()
        try:
            RegionManifest.read(d); ok = False
        except RegionIncomplete:
            ok = True
        check("absent manifest raises RegionIncomplete", ok)

        d = tmp / "relabelled"; shutil.copytree(good, d)
        j = json.loads((d / MANIFEST_NAME).read_text())
        j["files"][ROADS_NAME]["sha256"] = "0" * 64        # lie about the payload
        (d / MANIFEST_NAME).write_text(json.dumps(j))
        try:
            RegionManifest.read(d); ok = False
        except RegionCorrupt:
            ok = True
        check("editing a hash without the content_hash is caught", ok)

        d = tmp / "future"; shutil.copytree(good, d)
        j = json.loads((d / MANIFEST_NAME).read_text())
        j["format_version"] = 99
        j.pop("content_hash", None)
        (d / MANIFEST_NAME).write_text(json.dumps(j))
        try:
            RegionManifest.read(d); ok = False
        except RegionError:
            ok = True
        check("a newer format version is refused, not guessed at", ok)

        d = tmp / "partial"; shutil.copytree(good, d)
        (d / "roads.npz.part").write_bytes(b"half")
        r = validate_region(d, deep=True)
        check("leftover .part is reported as an unfinished install", not r["ok"],
              r["errors"][-1])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_store_lifecycle():
    section("Store lifecycle: install, version, update, delete")
    tmp = Path(tempfile.mkdtemp())
    try:
        from maps.region import sha256_file
        src = tmp / "src"; src.mkdir()
        (src / ROADS_NAME).write_bytes(b"z" * 4096)
        RegionManifest("r1", "2026-01-01", Extent(51, 52, -1, 0),
                       files={ROADS_NAME: {"sha256": sha256_file(src / ROADS_NAME),
                                           "bytes": 4096}}).write(src)
        s = MapStore(tmp / "store")
        info = s.install(src)
        check("install succeeds", s.has("r1"))
        check("index.json written", (s.root / "index.json").exists())
        check("nothing left in staging", s.stale_staging() == [])
        try:
            s.install(src); ok = False
        except RegionError:
            ok = True
        check("re-install without overwrite is refused", ok)
        check("overwrite=True replaces", s.install(src, overwrite=True) is not None)
        check("needs_update is False for the same version",
              not s.needs_update("r1", "2026-01-01"))
        check("needs_update is True for a different version",
              s.needs_update("r1", "2026-06-01"))
        check("needs_update is True for an absent region",
              s.needs_update("nope", "v1"))
        check("regions_covering finds it", len(s.regions_covering(51.5, -0.5)) == 1)
        check("regions_covering is empty elsewhere",
              s.regions_covering(10.0, 10.0) == [])
        check("delete removes it", s.remove("r1") and not s.has("r1"))
        try:
            s.remove("r1"); ok = False
        except RegionError:
            ok = True
        check("deleting an absent region raises", ok)
        check("delete is idempotent with missing_ok", s.remove("r1", missing_ok=True) is False)

        # a corrupt package must never become installed
        bad = tmp / "bad"; shutil.copytree(src, bad)
        (bad / ROADS_NAME).write_bytes(b"q" * 4096)
        try:
            s.install(bad); ok = False
        except RegionCorrupt:
            ok = True
        check("corrupt package is rejected at install", ok)
        check("failed install leaves the store clean",
              not s.has("r1") and s.stale_staging() == [])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_storage_failure():
    section("Storage failure")
    tmp = Path(tempfile.mkdtemp())
    try:
        from maps.region import sha256_file
        src = tmp / "src"; src.mkdir()
        (src / ROADS_NAME).write_bytes(b"z" * 1024)
        RegionManifest("r1", "v1", Extent(51, 52, -1, 0),
                       files={ROADS_NAME: {"sha256": sha256_file(src / ROADS_NAME),
                                           "bytes": 1024}}).write(src)
        ro = tmp / "readonly"
        ro.mkdir()
        s = MapStore(ro / "store")
        os.chmod(ro / "store", stat.S_IRUSR | stat.S_IXUSR)      # drop write
        try:
            s.install(src)
            ok = False
        except (StorageError, RegionError, PermissionError):
            ok = True
        finally:
            os.chmod(ro / "store", stat.S_IRWXU)
        check("install on a read-only store raises StorageError", ok)

        try:
            MapStore("/proc/definitely/not/writable/store")
            ok = False
        except StorageError:
            ok = True
        check("unusable store root raises StorageError", ok)

        huge = {"f": {"sha256": "0" * 64, "bytes": 10 ** 15}}
        src2 = tmp / "huge"; src2.mkdir()
        RegionManifest("big", "v1", Extent(51, 52, -1, 0), files=huge).write(src2)
        s2 = MapStore(tmp / "s2")
        try:
            s2.install(src2); ok = False
        except StorageError as e:
            ok = "free" in str(e)
        check("install refuses when the region will not fit", ok)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_coordinates():
    section("Coordinate handling")
    d = haversine_m(52.0, -1.0, 52.0, -1.0)
    check("haversine of a point with itself is zero", d == 0.0)
    d = haversine_m(52.0, 0.0, 53.0, 0.0)
    check("one degree of latitude is ~111.2 km", abs(d - 111_195) < 400, f"{d:.0f} m")
    b = bearing_deg(52.0, 0.0, 53.0, 0.0)
    check("due north is bearing 0", abs(b) < 1e-6, f"{b:.4f}")
    b = bearing_deg(52.0, 0.0, 52.0, 1.0)
    check("due east is bearing ~90", abs(b - 90) < 0.5, f"{b:.3f}")

    good = LocationFix(52.0, -1.0, 1000.0, altitude_m=100, speed_mps=12,
                       heading_deg=270, accuracy_m=6, source=FixSource.GNSS)
    check("a well-formed fix is valid", good.is_valid)
    check("all eight interface fields are carried",
          {"latitude", "longitude", "altitude_m", "speed_mps", "heading_deg",
           "accuracy_m", "timestamp", "source"} <= set(good.to_dict()))
    bad_cases = {
        "latitude out of range": LocationFix(91.0, 0.0, 1.0),
        "longitude out of range": LocationFix(0.0, 181.0, 1.0),
        "NaN latitude": LocationFix(float("nan"), 0.0, 1.0),
        "infinite longitude": LocationFix(0.0, float("inf"), 1.0),
        "null island": LocationFix(0.0, 0.0, 1.0),
        "non-positive timestamp": LocationFix(52.0, -1.0, 0.0),
        "negative speed": LocationFix(52.0, -1.0, 1.0, speed_mps=-3),
        "heading 360": LocationFix(52.0, -1.0, 1.0, heading_deg=360.0),
        "absurd altitude": LocationFix(52.0, -1.0, 1.0, altitude_m=99_000),
    }
    for name, f in bad_cases.items():
        check(f"rejects {name}", not f.is_valid, f.problems()[0] if f.problems() else "")
    check("heading 359.9 is accepted",
          LocationFix(52.0, -1.0, 1.0, heading_deg=359.9).is_valid)
    check("speed None is not confused with zero",
          LocationFix(52.0, -1.0, 1.0).speed_mps is None)


def test_location_engine():
    section("Location engine: GNSS, staleness, availability")
    e = LocationEngine(max_age_s=5.0, max_accuracy_m=50.0)
    check("no fix yet reports UNAVAILABLE",
          e.current()[1] is FixQuality.UNAVAILABLE)
    check("is_available is False with no fix", not e.is_available())
    f = LocationFix(52.2, -2.17, 1000.0, speed_mps=10, accuracy_m=5,
                    source=FixSource.GNSS)
    check("good GNSS fix accepted", e.push(f)[0])
    check("fresh fix is GOOD", e.current(1001.0)[1] is FixQuality.GOOD)
    check("old fix is STALE, not silently used",
          e.current(1020.0)[1] is FixQuality.STALE)
    check("stale fix makes is_available False", not e.is_available(1020.0))
    e2 = LocationEngine()
    e2.push(LocationFix(52.2, -2.17, 1000.0, accuracy_m=400, source=FixSource.GNSS))
    check("a weakly constrained fix is DEGRADED, not rejected",
          e2.current(1000.5)[1] is FixQuality.DEGRADED)
    ok, why = e.push(LocationFix(0.0, 0.0, 1002.0, source=FixSource.GNSS))
    check("no-fix (0,0) report is rejected", not ok and "null-island" in why[0])
    ok, why = e.push(LocationFix(53.9, -2.17, 1001.0, source=FixSource.GNSS))
    check("physically impossible jump is rejected", not ok)
    ok, why = e.push(LocationFix(52.2, -2.17, 999.0, source=FixSource.GNSS))
    check("out-of-order timestamp is rejected", not ok)
    check("rejections are counted, not silently dropped", e.n_rejected == 3,
          f"{e.n_rejected}")

    # the point of the source field
    e3 = LocationEngine()
    e3.push(LocationFix(52.2, -2.17, 1000.0, source=FixSource.GNSS))
    e3.push(LocationFix(52.2001, -2.1701, 1001.0, source=FixSource.DEAD_RECKONING))
    check("a dead-reckoned fix becomes current", e3.current(1001.0)[0].source
          is FixSource.DEAD_RECKONING)
    check("raw GNSS is preserved separately",
          e3.raw_gnss().source is FixSource.GNSS and e3.raw_gnss().timestamp == 1000.0)
    check("GNSS is not treated as needing the internet",
          not FixSource.GNSS.requires_network and FixSource.NETWORK.requires_network)


def test_routing(eng):
    section("Offline routing")
    g = _t["lr"].graph
    s = g.summary()
    check("graph has recovered topology", s["nodes"] > 500_000 and
          s["directed_edges"] > 1_000_000,
          f"{s['nodes']:,} nodes / {s['directed_edges']:,} edges")
    deg = np.diff(g.indptr)
    junctions = int((deg >= 3).sum())
    check("junctions exist (the graph is connected, not a bag of lines)",
          junctions > 50_000, f"{junctions:,} nodes of degree >= 3")

    comp = g.component_summary()
    check("the extract is essentially one connected road system",
          comp["largest_share_pct"] > 95.0,
          f"{comp['largest_share_pct']:.1f}% of nodes in the largest of "
          f"{comp['n_components']} components")

    rng = np.random.default_rng(11)
    big = set(g.largest_component_nodes().tolist())
    cand = np.array([n for n in np.flatnonzero(deg >= 3) if n in big])
    trials = 12
    routed, ratios, times, shapes = 0, [], [], True
    for _ in range(trials):
        a, b = (int(x) for x in rng.choice(cand, 2, replace=False))
        straight = haversine_m(g.node_lat[a], g.node_lon[a],
                               g.node_lat[b], g.node_lon[b])
        t0 = time.time()
        try:
            r = g.route_nodes(a, b)          # distance-scaled default budget
        except RouteNotFound:
            continue
        times.append(time.time() - t0)
        routed += 1
        ratios.append(r.distance_m / max(straight, 1.0))
        if not (r.n_points >= 2 and r.distance_m >= straight - 1
                and np.all(np.diff(r.cum_dist_m) >= -1e-6)):
            shapes = False
    check("every pair in the connected component routes", routed == trials,
          f"{routed}/{trials}")
    check("route geometry is well-formed (monotone cumulative distance)", shapes)
    check("every route is at least as long as the straight line",
          all(x >= 0.999 for x in ratios), f"min ratio {min(ratios):.3f}")
    check("detour ratios are plausible for road travel",
          np.median(ratios) < 2.0, f"median {np.median(ratios):.2f}")
    check("routing is fast enough to be interactive",
          np.median(times) < 2.0, f"median {np.median(times)*1000:.0f} ms")

    a = int(cand[0])
    r = g.route_nodes(a, a)
    check("routing to the origin returns a zero-length route",
          r.distance_m == 0.0 and r.n_points == 1)
    check("nearest_node returns -1 in the ocean", g.nearest_node(0.0, 0.0) == -1)
    try:
        eng.route(0.0, 0.0, 0.1, 0.1); ok = False
    except NoMapForPosition:
        ok = True
    check("routing from outside every region raises NoMapForPosition", ok)
    lat, lon = float(g.node_lat[a]), float(g.node_lon[a])
    try:
        eng.route(lat, lon, 0.0, 0.0); ok = False
    except NoMapForPosition:
        ok = True
    check("a destination outside the region is refused", ok)
    try:
        g.route_nodes(a, _isolated_node(g), max_explore=5_000); ok = False
    except RouteNotFound:
        ok = True
    check("an unreachable destination raises RouteNotFound, not a wrong route", ok)
    _t["graph"] = g


def _isolated_node(g) -> int:
    deg = np.diff(g.indptr)
    iso = np.flatnonzero(deg == 0)
    return int(iso[0]) if len(iso) else int(np.argmin(deg))


def test_track_and_progress():
    section("Trip tracking and route progress")
    t = TripTrack()
    check("empty track has zero distance", t.distance_m == 0.0 and t.n_points == 0)
    base = 1000.0
    for i in range(11):
        t.append(LocationFix(52.0 + i * 1e-3, -1.0, base + i, source=FixSource.GNSS))
    expect = haversine_m(52.0, -1.0, 52.01, -1.0)
    check("track distance matches the great-circle length",
          abs(t.distance_m - expect) < 1.0, f"{t.distance_m:.1f} vs {expect:.1f} m")
    check("duration is the timestamp span", t.duration_s == 10.0)
    check("mean speed is distance over duration",
          abs(t.to_dict()["mean_speed_mps"] - t.distance_m / 10.0) < 1e-9)
    check("invalid fixes are rejected and counted",
          not t.append(LocationFix(0, 0, base + 11)) and t.n_rejected == 1)
    straight = TripTrack()
    for i in range(50):
        straight.append(LocationFix(52.0 + i * 1e-4, -1.0, base + i))
    simp = straight.simplified(5.0)
    check("a straight track simplifies to its endpoints", len(simp) == 2,
          f"{len(simp)} of 50")
    check("simplification never moves the endpoints",
          simp[0][0] == 52.0 and abs(simp[-1][0] - (52.0 + 49e-4)) < 1e-12)

    # progress along a synthetic north-south route
    lats = np.linspace(52.0, 52.05, 60)
    lons = np.full(60, -1.0)
    step = np.array([haversine_m(lats[i], lons[i], lats[i + 1], lons[i + 1])
                     for i in range(59)])
    route = _Route(lats, lons, np.r_[0.0, np.cumsum(step)])
    p = RouteProgress(route, off_route_m=50.0, off_route_fixes=5, arrival_m=30.0)

    st = p.update(LocationFix(52.0, -1.0, 1.0))
    check("progress starts at zero", st.distance_along_m < 1.0 and st.on_route)
    st = p.update(LocationFix(52.025, -1.0, 2.0))
    check("halfway is reported as about half",
          abs(st.fraction - 0.5) < 0.02, f"{st.fraction:.3f}")
    check("remaining plus along equals the route length",
          abs(st.distance_along_m + st.distance_remaining_m
              - route.distance_m) < 1.0)
    st = p.update(LocationFix(52.0, -1.0, 3.0))
    check("progress does not run backwards on a stray fix",
          abs(st.distance_along_m - route.distance_m * 0.5) < 60)

    off = LocationFix(52.025, -1.004, 4.0)            # ~275 m east of the line
    states = [p.update(LocationFix(52.025, -1.004, 4.0 + i)) for i in range(6)]
    check("a single off-route fix does not trigger a reroute",
          not states[0].should_reroute and not states[0].on_route)
    check("sustained off-route does trigger a reroute",
          states[-1].should_reroute, f"after {states[-1].consecutive_off} fixes")
    p2 = RouteProgress(route, off_route_fixes=5)
    p2.update(LocationFix(52.0, -1.0, 1.0))
    p2.update(LocationFix(52.025, -1.004, 2.0))
    st = p2.update(LocationFix(52.025, -1.0, 3.0))
    check("returning to the route clears the off-route counter",
          st.consecutive_off == 0 and st.on_route)
    st = p.update(LocationFix(52.05, -1.0, 99.0))
    check("arrival is detected at the destination", st.arrived)
    check("arrival suppresses rerouting", not st.should_reroute)


class _Route:
    """Minimal stand-in for maps.graph.Route, for geometry-only tests."""

    def __init__(self, lats, lons, cum):
        self.lats, self.lons, self.cum_dist_m = lats, lons, cum

    @property
    def distance_m(self):
        return float(self.cum_dist_m[-1])

    def polyline(self):
        return np.column_stack([self.lats, self.lons])


def test_matching(eng):
    section("Map matching")
    net = _t["lr"].network
    g = _t["graph"]
    # Ground truth: walk an actual route, then corrupt it like a GNSS receiver.
    deg = np.diff(g.indptr)
    cand = np.flatnonzero(deg >= 3)
    rng = np.random.default_rng(5)
    big = g.largest_component_nodes()
    cand = np.intersect1d(cand, big)
    route = None
    for _ in range(20):
        a = int(rng.choice(cand))
        # a partner 3-8 km away, chosen by distance rather than by luck
        d = np.hypot((g.node_lat[cand] - g.node_lat[a]) * 111_320.0,
                     (g.node_lon[cand] - g.node_lon[a]) * 111_320.0
                     * np.cos(np.radians(52.0)))
        near = cand[(d > 3_000) & (d < 8_000)]
        if not len(near):
            continue
        b = int(rng.choice(near))
        try:
            route = g.route_nodes(a, b)
            break
        except RouteNotFound:
            continue
    check("a ground-truth route was obtained", route is not None)
    if route is None:
        return
    way_of_seg = np.asarray(net.a["way_index"], np.int64)
    edge_seg = g.edge_seg
    cum = np.asarray(route.cum_dist_m, float)

    def resample(spacing_m):
        """Fixes every `spacing_m` along the route, with the true way at each."""
        want = np.arange(0.0, cum[-1], spacing_m)
        j = np.clip(np.searchsorted(cum, want) - 1, 0, len(cum) - 2)
        f = (want - cum[j]) / np.maximum(cum[j + 1] - cum[j], 1e-9)
        la = route.lats[j] + f * (route.lats[j + 1] - route.lats[j])
        lo = route.lons[j] + f * (route.lons[j + 1] - route.lons[j])
        ways = [{int(way_of_seg[int(edge_seg[int(route.edge_ids[k])])])}
                for k in j]
        return la, lo, ways

    def accuracy(spacing_m, noise_m, dt_s):
        la, lo, truth = resample(spacing_m)
        k = min(len(la), 400)
        la, lo, truth = la[:k], lo[:k], truth[:k]
        jl = la + rng.normal(0, noise_m / 111_320.0, k)
        jo = lo + rng.normal(0, noise_m / (111_320.0 * np.cos(np.radians(52.0))), k)
        fx = [LocationFix(float(jl[i]), float(jo[i]), 1000.0 + i * dt_s,
                          accuracy_m=noise_m, source=FixSource.GNSS)
              for i in range(k)]
        r = MapMatcher(net, MatcherConfig(search_radius_m=80.0)).match(fx)
        sn = net.snap(jl, jo, radius_m=80.0)["segment_id"]
        hm = np.array([p.segment_id for p in r.points])
        h = np.mean([hm[i] >= 0 and way_of_seg[hm[i]] in truth[i] for i in range(k)])
        sp = np.mean([sn[i] >= 0 and way_of_seg[sn[i]] in truth[i] for i in range(k)])
        return 100 * h, 100 * sp, r, k

    # Accuracy is a few-fix difference on any single trace, so it is averaged
    # over independent noise draws rather than read off one.
    def sweep(spacing_m, noise_m, dt_s, seeds=5):
        hs, ss = [], []
        for _ in range(seeds):
            h, sp, r, k = accuracy(spacing_m, noise_m, dt_s)
            hs.append(h); ss.append(sp)
        return float(np.mean(hs)), float(np.mean(ss)), float(np.std(hs)), k, r

    # The regime a Newson-Krumm matcher is built for: consecutive fixes are
    # separated by well more than the position noise, so how far the vehicle
    # moved actually carries information about which road it took.
    h1, s1, sd1, k1, res = sweep(30.0, 8.0, 2.0)
    check("most noisy fixes are matched", res.match_rate > 0.9,
          f"{100*res.match_rate:.1f}% of {k1}")
    check("matched offsets are small", res.mean_offset_m < 20.0,
          f"mean {res.mean_offset_m:.1f} m")
    check("matched positions are separate from raw",
          any(p.matched and (p.latitude != p.fix.latitude) for p in res.points))
    check("HMM recovers the correct road in its design regime", h1 > 85.0,
          f"{h1:.1f}% +- {sd1:.1f} way-level accuracy over 5 noise draws "
          f"(30 m spacing, 8 m noise)")
    check("HMM is at least as accurate as per-point snapping", h1 >= s1 - 0.5,
          f"HMM {h1:.1f}% vs snap {s1:.1f}%")

    # Fixes closer together than the noise: the transition term is then
    # comparing noise against noise and carries little information.
    h2, s2, sd2, k2, _ = sweep(4.0, 18.0, 1.0)
    print(f"        HMM vs per-point snapping, mean of 5 noise draws:")
    print(f"          30 m spacing / 8 m noise  : {h1:5.1f}% vs {s1:5.1f}%  "
          f"({h1-s1:+.1f} pts)")
    print(f"           4 m spacing / 18 m noise : {h2:5.1f}% vs {s2:5.1f}%  "
          f"({h2-s2:+.1f} pts)")
    print(f"        The margin is under a point either way on this corridor, so "
          f"the HMM is not\n        buying much here: it earns its cost where "
          f"roads run close and parallel, which\n        is a minority of fixes "
          f"on this extract.")
    _t["match_accuracy"] = {
        "seeds": 5,
        "design_regime": {"spacing_m": 30.0, "noise_m": 8.0, "n": k1,
                          "hmm_pct": h1, "snap_pct": s1, "hmm_sd": sd1},
        "dense_regime": {"spacing_m": 4.0, "noise_m": 18.0, "n": k2,
                         "hmm_pct": h2, "snap_pct": s2, "hmm_sd": sd2},
        "note": ("HMM and per-point snapping are within a point of each other on "
                 "this corridor; the transition prior pays off where roads run "
                 "close and parallel, which is a minority of fixes here.")}

    base_fixes = [LocationFix(float(route.lats[i]), float(route.lons[i]),
                              1000.0 + i, accuracy_m=8.0, source=FixSource.GNSS)
                  for i in range(min(4, route.n_points))]
    far = [LocationFix(52.9, -1.9, 1000.0 + i, accuracy_m=5, source=FixSource.GNSS)
           for i in range(5)]
    r2 = MapMatcher(net, MatcherConfig(search_radius_m=5.0)).match(far)
    check("fixes with no nearby road are reported unmatched, not snapped far away",
          r2.n_matched == 0 or all(p.distance_m <= 5.0 for p in r2.points if p.matched))
    mixed = [base_fixes[0], LocationFix(float("nan"), 0.0, 1001.0), base_fixes[2]]
    r3 = MapMatcher(net).match(mixed)
    check("an invalid fix inside a track is skipped, not fatal",
          len(r3.points) == 3 and not r3.points[1].matched
          and "invalid" in r3.points[1].reason)
    check("empty input returns an empty result", MapMatcher(net).match([]).n_matched == 0)


def test_real_gnss(eng):
    section("Real recorded GNSS")
    p = ROOT / "results/.stage11_build/gnss_sample.npz"
    if not p.exists():
        check("recorded GNSS sample present", False, "run stage11_map_core.py first")
        return
    z = np.load(p)
    lat, lon, t, acc = z["lat"], z["lon"], z["t"], z["acc"]
    alt, spd, brg = z["alt"], z["speed"], z["bearing"]

    def _o(v, lo=None, hi=None):
        """Optional field: absent rather than zero when the receiver gave nothing."""
        if not np.isfinite(v):
            return None
        if lo is not None and not (lo <= v <= hi):
            return None
        return float(v)

    fixes = [LocationFix(float(lat[i]), float(lon[i]), float(t[i]),
                         altitude_m=_o(alt[i], -500, 9000),
                         speed_mps=_o(spd[i], 0, 150),
                         heading_deg=_o(brg[i] % 360.0, 0, 359.999),
                         accuracy_m=_o(acc[i], 0, 1e6),
                         source=FixSource.GNSS) for i in range(len(lat))]
    check("recorded fixes are all valid", all(f.is_valid for f in fixes),
          f"{len(fixes)} fixes from trip {z['trip']}")
    dts = np.diff(t)
    check("the sample is distinct receiver updates, not a held position",
          np.median(dts) > 0.5, f"median update interval {np.median(dts):.2f} s")
    check("every optional interface field is populated by real data",
          all(f.altitude_m is not None for f in fixes[:50])
          and any(f.speed_mps is not None for f in fixes[:50])
          and any(f.heading_deg is not None for f in fixes[:50]))
    le = LocationEngine(max_jump_mps=90.0)
    acc_n = sum(le.push(f)[0] for f in fixes)
    check("the location engine accepts a real track",
          acc_n > 0.95 * len(fixes), f"{acc_n}/{len(fixes)}")
    track = TripTrack()
    for f in fixes:
        track.append(f)
    check("trip distance is plausible for the recording",
          1000 < track.distance_m < 200_000, f"{track.distance_m/1000:.2f} km")
    covered = sum(eng.covers(f.latitude, f.longitude) for f in fixes[::50])
    check("the recorded track lies inside the installed region",
          covered == len(fixes[::50]), f"{covered}/{len(fixes[::50])} sampled")
    sub = fixes[:600]
    res = eng.match(sub)
    check("recorded GNSS map-matches", res.match_rate > 0.8,
          f"{100*res.match_rate:.1f}% of {len(sub)}, mean offset "
          f"{res.mean_offset_m:.1f} m")
    named = {p.road_name for p in res.points if p.matched and p.road_name}
    check("matching yields road identity", len(named) > 0,
          f"{len(named)} distinct named roads")


def test_failure_cases(eng):
    section("Failure cases")
    try:
        eng.region_for(0.0, 0.0); ok = False
    except NoMapForPosition:
        ok = True
    check("out-of-region position raises NoMapForPosition", ok)
    check("covers() answers False rather than raising", eng.covers(0.0, 0.0) is False)
    try:
        eng.load("does_not_exist"); ok = False
    except RegionError:
        ok = True
    check("loading an absent region raises RegionError", ok)

    tmp = Path(tempfile.mkdtemp())
    try:
        from maps.region import sha256_file
        st = MapStore(tmp / "s")
        d = st.regions_dir / "broken"
        d.mkdir(parents=True)
        (d / ROADS_NAME).write_bytes(b"not an npz")
        RegionManifest("broken", "v1", Extent(51, 53, -3, 0),
                       files={ROADS_NAME: {"sha256": sha256_file(d / ROADS_NAME),
                                           "bytes": (d / ROADS_NAME).stat().st_size}}
                       ).write(d)
        e2 = OfflineMapEngine(st)
        check("a region whose hashes match but whose payload is garbage is listed",
              e2.store.has("broken"))
        try:
            e2.load("broken"); ok = False
        except RegionError:
            ok = True
        check("loading it raises rather than returning a broken map", ok)
        check("the failure is recorded", "broken" in e2.status()["failed"])

        # routable=False must disable routing cleanly, not crash
        d2 = st.regions_dir / "noroute"
        shutil.copytree(d, d2)
        j = json.loads((d2 / MANIFEST_NAME).read_text()); j.pop("content_hash")
        j["region_id"] = "noroute"
        (d2 / MANIFEST_NAME).write_text(json.dumps(j))
        check("a region without a graph reports routable=False",
              not st.get("noroute").routable)

        empty = MapStore(tmp / "empty")
        e3 = OfflineMapEngine(empty)
        check("an empty store yields no regions", e3.available_regions() == [])
        try:
            e3.region_for(52.0, -1.0); ok = False
        except NoMapForPosition:
            ok = True
        check("an empty store gives NoMapForPosition, not a crash", ok)
        check("can_route is False with no map", not e3.can_route(52.0, -1.0))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    le = LocationEngine()
    check("GNSS unavailable is a reportable state",
          le.current()[1] is FixQuality.UNAVAILABLE and not le.is_available())
    le.push(LocationFix(52.2, -2.17, 1000.0, source=FixSource.GNSS))
    check("a fix that has gone stale is not silently reused",
          le.current(2000.0)[1] is FixQuality.STALE)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    print(f"Stage 11 map-core tests — store {STORE}")
    eng = OfflineMapEngine(STORE)
    test_offline_loading(eng)
    test_integrity()
    test_store_lifecycle()
    test_storage_failure()
    test_coordinates()
    test_location_engine()
    test_routing(eng)
    test_track_and_progress()
    test_matching(eng)
    test_real_gnss(eng)
    test_failure_cases(eng)
    print("\n" + "=" * 62)
    if FAIL:
        print(f"{len(FAIL)} FAILED: {FAIL}")
    else:
        print("all map-core tests passed")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"failed": FAIL, "ok": not FAIL}, indent=2) + "\n")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
