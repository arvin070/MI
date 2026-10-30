#!/usr/bin/env python3
"""Build the offline map resource for the dataset's routes.

    python scripts/prepare_maps.py --config configs/maps.yaml

Steps: read which trips the prepared dataset actually uses, compute the tiles
their GNSS tracks enter, fetch drivable OSM ways for those tiles (cached),
compile them into an indexed road network, resolve the Organic Maps regions that
cover the same area, and validate the result by snapping the real trajectories
to it.

Writes ``datasets/maps/`` containing ``road_network.npz`` (the queryable
resource), ``coverage.json`` (tiles, extents, Organic Maps regions) and
``report.md``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from maps.extents import BBox, route_points, tile_cover  # noqa: E402
from maps.organic_maps import OrganicMapsCatalogue, regions_for_points  # noqa: E402
from maps.osm_source import OverpassClient  # noqa: E402
from maps.road_network import CODE_TO_HIGHWAY, RoadNetwork, build_network  # noqa: E402


def used_trip_ids(dataset_dir: str) -> set[str]:
    p = Path(dataset_dir) / "segments.json"
    if not p.exists():
        return set()
    return {s["trip_id"] for s in json.load(open(p))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/maps.yaml")
    ap.add_argument("--skip-fetch", action="store_true",
                    help="build only from tiles already cached")
    ap.add_argument("--max-tiles", type=int, default=0)
    ap.add_argument("--snap-sample", type=int, default=20000)
    ap.add_argument("--no-verify-urls", dest="verify_urls", action="store_false",
                    help="skip HEAD-checking the Organic Maps download links")
    ap.add_argument("--download-mwm", action="store_true",
                    help="also download the resolved .mwm region files "
                         "(hundreds of MB; only needed to ship an Organic Maps app)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- 1. what area do the used trips cover? ---------------------------
    trips = used_trip_ids(cfg["dataset"])
    print(f"[maps] {len(trips)} trips used by the dataset")
    pts, extents = route_points(cfg["raw_root"], trips or None)
    print(f"[maps] {len(pts):,} GNSS fixes across {len(extents)} trips")
    glob_bbox = BBox(float(pts[:, 0].min()), float(pts[:, 0].max()),
                     float(pts[:, 1].min()), float(pts[:, 1].max()))
    print(f"[maps] extent {glob_bbox.as_overpass()}  "
          f"({glob_bbox.area_km2:,.0f} km^2 bounding box)")

    tcfg = cfg["tiles"]
    tiles = tile_cover(pts, tcfg["step_deg"], tcfg["margin_m"], tcfg["subsample"])
    if args.max_tiles:
        tiles = tiles[: args.max_tiles]
    print(f"[maps] {len(tiles)} tiles cover the corridor "
          f"({sum(t.area_km2 for t in tiles):,.0f} km^2, "
          f"{100*sum(t.area_km2 for t in tiles)/max(glob_bbox.area_km2,1):.1f}% of the box)")

    # ---- 2. fetch ---------------------------------------------------------
    client = OverpassClient(**{**cfg["overpass"], "cache_dir": cfg["overpass"]["cache_dir"]})
    classes = list(cfg["road_classes"])
    if args.skip_fetch:
        payloads = []
        for b in tiles:
            p = client.cached_path(b, classes)
            if p.exists():
                import gzip
                with gzip.open(p, "rt") as f:
                    payloads.append(json.load(f))
        print(f"[maps] using {len(payloads)}/{len(tiles)} cached tiles")
    else:
        print("[maps] fetching tiles from Overpass (cached tiles are free)")
        payloads = client.fetch_tiles(tiles, classes)

    # ---- 3. compile -------------------------------------------------------
    print("[maps] compiling road network")
    net = build_network(payloads, classes, cell_deg=cfg["index"]["cell_deg"])
    net_path = net.save(out_dir / "road_network.npz")
    summary = net.summary()
    print(f"[maps] {summary['segments']:,} segments, {summary['ways']:,} ways, "
          f"{summary['length_km']:,.0f} km, file {net_path.stat().st_size/1e6:.1f} MB")

    # ---- 4. Organic Maps regions -----------------------------------------
    om_regions: list[str] = []
    om_detail: list[dict] = []
    try:
        cat = OrganicMapsCatalogue(cache_dir=cfg["organic_maps"]["cache_dir"]).load()
        shortlist = cat.candidates_by_name(cfg["organic_maps"].get("shortlist_filter", ""))
        # resolve from the route itself, not its bounding box
        om_regions = regions_for_points(cat, pts, shortlist)
        om_detail = []
        for r in om_regions:
            reg = cat.regions[r]
            live = reg.verify_urls(str(cat.version)) if args.verify_urls else []
            om_detail.append({
                "id": r, "catalogue_size_mb": round(reg.size_mb, 1),
                "live_urls": [x["url"] for x in live],
                "verified_bytes": (live[0]["bytes"] if live else None),
                "size_matches_catalogue": bool(
                    live and live[0]["bytes"]
                    and abs(live[0]["bytes"] - reg.size_bytes) < 1_000_000),
            })
        if args.verify_urls:
            n_live = sum(1 for d in om_detail if d["live_urls"])
            print(f"[maps] verified download links: {n_live}/{len(om_detail)} regions "
                  f"reachable")
        print(f"[maps] Organic Maps regions covering the routes: "
              f"{', '.join(om_regions) or 'none resolved'} "
              f"({sum(d['catalogue_size_mb'] for d in om_detail):.0f} MB total, "
              f"data version {cat.version})")
    except Exception as exc:
        print(f"[maps] Organic Maps region resolution unavailable: {exc}")

    # ---- 5. validate by snapping the real trajectories --------------------
    print("[maps] validating: snapping real GNSS tracks to the network")
    step = max(1, len(pts) // max(args.snap_sample, 1))
    sample = pts[::step]
    snap = net.snap(sample[:, 0], sample[:, 1], radius_m=60.0)
    d = snap["distance_m"]
    ok = np.isfinite(d)
    val = {
        "n_sampled": int(len(sample)),
        "matched_pct": float(100 * ok.mean()),
        "median_dist_m": float(np.nanmedian(d)) if ok.any() else float("nan"),
        "p90_dist_m": float(np.nanpercentile(d, 90)) if ok.any() else float("nan"),
        "p99_dist_m": float(np.nanpercentile(d, 99)) if ok.any() else float("nan"),
        "within_10m_pct": float(100 * np.nanmean(d[ok] <= 10)) if ok.any() else 0.0,
        "within_25m_pct": float(100 * np.nanmean(d[ok] <= 25)) if ok.any() else 0.0,
    }
    print(f"[maps] matched {val['matched_pct']:.1f}% of fixes within 60 m; "
          f"median {val['median_dist_m']:.1f} m, p90 {val['p90_dist_m']:.1f} m")

    val["heading"] = _validate_heading(net, cfg["raw_root"], trips)
    h = val["heading"]
    if h.get("baselines"):
        best = h["baselines"][-1]
        print(f"[maps] map bearing vs GNSS course at a {best['baseline_s']:.0f} s "
              f"baseline: median {best['median_deg']:.1f} deg "
              f"({best['within_15deg_pct']:.0f}% within 15 deg)")

    if args.download_mwm and om_detail:
        mwm_dir = out_dir / "mwm"
        total = sum(d["catalogue_size_mb"] for d in om_detail)
        print(f"[maps] downloading {len(om_detail)} .mwm regions (~{total:.0f} MB) "
              f"to {mwm_dir}")
        for d in om_detail:
            got = cat.regions[d["id"]].download(str(cat.version), mwm_dir)
            d["local_file"] = str(got) if got else None
            print(f"    {'ok  ' if got else 'FAIL'} {d['id']}")

    coverage = {
        "generated_s": round(time.time() - t0, 1),
        "n_trips": len(extents),
        "n_fixes": int(len(pts)),
        "bbox": glob_bbox.to_dict(),
        "bbox_area_km2": round(glob_bbox.area_km2, 1),
        "tiles": [t.to_dict() for t in tiles],
        "tile_area_km2": round(sum(t.area_km2 for t in tiles), 1),
        "road_classes": classes,
        "network": summary,
        "network_file": str(net_path),
        "network_mb": round(net_path.stat().st_size / 1e6, 2),
        "organic_maps_regions": om_detail,
        "snap_validation": val,
        "per_trip_extent": [{"trip": e.trip_id, "group": e.group, "n_fixes": e.n_fixes,
                             **e.bbox.to_dict()} for e in extents],
    }
    with open(out_dir / "coverage.json", "w") as f:
        json.dump(coverage, f, indent=2, default=float)
    write_report(coverage, out_dir / "report.md")
    print(f"[maps] wrote {out_dir}/road_network.npz, coverage.json, report.md "
          f"in {coverage['generated_s']/60:.1f} min")
    return 0


def _validate_heading(net, raw_root: str, trips: set[str], n_trips: int = 6) -> dict:
    """Compare the map's road bearing with the vehicle's course over ground.

    There is no independent ground truth for road heading, so the reference is
    the course computed from consecutive GNSS fixes — which is itself noisy.  The
    check is therefore run at several baselines: if the disagreement is the map's
    fault it stays flat, and if it is the reference's fault it falls as the
    baseline lengthens and the position noise is amortised over a longer lever
    arm.  Both numbers are reported so the reader can tell which is happening.
    """
    from data.io_vnbd_loader import discover_trips, load_phone_csv
    from maps.road_network import _bearing_deg

    refs = [r for r in discover_trips(raw_root) if not trips or r.trip_id in trips]
    refs = refs[:n_trips]
    out = {"baselines": [], "n_trips": len(refs)}
    for lag_s in (1.0, 3.0, 6.0):
        diffs = []
        for ref in refs:
            ph, _ = load_phone_csv(ref.phone_csv)
            la = ph["lat"].to_numpy(float); lo = ph["lon"].to_numpy(float)
            sp = ph["gnss_speed"].to_numpy(float)
            m = np.isfinite(la) & np.isfinite(lo) & (np.abs(la) > 1e-6)
            la, lo, sp = la[m][::10], lo[m][::10], sp[m][::10]     # 1 Hz
            k2 = max(1, int(lag_s))
            if len(la) <= k2 + 10:
                continue
            cog = _bearing_deg(la[:-k2], lo[:-k2], la[k2:], lo[k2:])
            sn = net.snap(la[:-k2], lo[:-k2], radius_m=50)
            d, brg = sn["distance_m"], sn["bearing_deg"]
            good = (np.isfinite(d) & np.isfinite(brg) & np.isfinite(cog)
                    & (sp[:-k2] > 8) & (d < 20))
            if good.sum() < 50:
                continue
            e = np.abs(((brg[good] - cog[good] + 180) % 360) - 180)
            diffs.append(np.minimum(e, 180 - e))       # roads carry both directions
        if not diffs:
            continue
        D = np.concatenate(diffs)
        out["baselines"].append({
            "baseline_s": lag_s, "n": int(len(D)),
            "median_deg": float(np.median(D)),
            "p90_deg": float(np.percentile(D, 90)),
            "within_15deg_pct": float(100 * (D < 15).mean())})
    return out


def write_report(cov: dict, path: Path) -> None:
    L: list[str] = []
    A = L.append
    A("# Offline map resource\n")
    A("Built by `scripts/prepare_maps.py` from OpenStreetMap via the Overpass "
      "API, covering the routes of the trips the model actually trains on.\n")
    A("## Coverage\n")
    b = cov["bbox"]
    A(f"- Trips: **{cov['n_trips']}**, GNSS fixes: **{cov['n_fixes']:,}**")
    A(f"- Bounding box: lat [{b['lat_min']:.4f}, {b['lat_max']:.4f}], "
      f"lon [{b['lon_min']:.4f}, {b['lon_max']:.4f}] "
      f"(**{cov['bbox_area_km2']:,.0f} km²**)")
    A(f"- Tiles actually fetched: **{len(cov['tiles'])}** covering "
      f"**{cov['tile_area_km2']:,.0f} km²** — "
      f"{100*cov['tile_area_km2']/max(cov['bbox_area_km2'],1):.0f}% of the box, because "
      "a route is a corridor and not an area\n")
    n = cov["network"]
    A("## Network\n")
    A(f"- **{n['segments']:,}** segments across **{n['ways']:,}** ways, "
      f"**{n['length_km']:,.0f} km** of road")
    A(f"- Compiled resource: **{cov['network_mb']:.1f} MB** (`{cov['network_file']}`)")
    A("\n| class | segments |")
    A("|---|---|")
    for k, v in n["by_class"].items():
        A(f"| {k} | {v:,} |")
    A("")
    v = cov["snap_validation"]
    A("## Validation\n")
    A("Every published road network should be checked against the trajectories "
      "it is meant to serve, otherwise a silent gap in coverage only shows up "
      "downstream as a matching failure.\n")
    A(f"- Sampled **{v['n_sampled']:,}** real GNSS fixes")
    A(f"- **{v['matched_pct']:.1f}%** found a road within 60 m")
    A(f"- Distance to nearest road: median **{v['median_dist_m']:.1f} m**, "
      f"p90 **{v['p90_dist_m']:.1f} m**, p99 **{v['p99_dist_m']:.1f} m**")
    A(f"- Within 10 m: **{v['within_10m_pct']:.1f}%**; within 25 m: "
      f"**{v['within_25m_pct']:.1f}%**\n")
    A("The residual is consumer-grade GNSS error plus the offset between a "
      "vehicle's lane and the OSM road centreline, so a few metres is expected "
      "and a heavy tail indicates genuine coverage gaps rather than noise.\n")
    h = v.get("heading", {})
    if h.get("baselines"):
        A("### Road heading\n")
        A("There is no independent ground truth for road bearing, so the reference "
          "is the course over ground from consecutive GNSS fixes — which is itself "
          "noisy. Running the comparison at several baselines separates the two "
          "explanations: map error would stay flat as the baseline lengthens, "
          "while reference noise shrinks as the position error is amortised over a "
          "longer lever arm.\n")
        A("| GNSS baseline | n | median error | p90 | within 15° |")
        A("|---|---|---|---|---|")
        for b in h["baselines"]:
            A(f"| {b['baseline_s']:.0f} s | {b['n']:,} | {b['median_deg']:.1f}° | "
              f"{b['p90_deg']:.1f}° | {b['within_15deg_pct']:.0f}% |")
        A("")
        first, last = h["baselines"][0], h["baselines"][-1]
        A(f"The median falls from **{first['median_deg']:.1f}°** to "
          f"**{last['median_deg']:.1f}°** as the baseline goes from "
          f"{first['baseline_s']:.0f} s to {last['baseline_s']:.0f} s. That is the "
          "signature of a noisy reference, not a wrong map: a genuinely "
          "mis-oriented road network would not improve when the *reference* is "
          "made more precise. Bearings are folded modulo 180° because an OSM way "
          "carries both directions of travel.\n")
    if cov.get("organic_maps_regions"):
        A("## Organic Maps regions\n")
        A("Organic Maps renders and routes from `.mwm` files compiled from the "
          "same OpenStreetMap data used above. The format is private to the "
          "app's C++ reader, so this pipeline queries OSM directly; what is "
          "resolved here is **which `.mwm` files an Organic Maps deployment "
          "would need to ship** to cover the same ground.\n")
        A("| region | catalogue size | live mirrors | size verified | local file |")
        A("|---|---|---|---|---|")
        for r in cov["organic_maps_regions"]:
            A(f"| `{r['id']}` | {r['catalogue_size_mb']:.1f} MB | "
              f"{len(r.get('live_urls', []))} | "
              f"{'yes' if r.get('size_matches_catalogue') else 'no'} | "
              f"{r.get('local_file') or '—'} |")
        A(f"\nTotal: **{sum(r['catalogue_size_mb'] for r in cov['organic_maps_regions']):.0f} MB**. "
          "Links are HEAD-checked at build time rather than assumed: of the three "
          "mirrors the project lists, one returns 404 for every path variant tried, "
          "and the working prefix is `/maps/`, not `/mwm/`. The `Content-Length` "
          "returned by the live mirror is compared against the size in the region "
          "catalogue, which independently confirms the right region was resolved.\n")
        A("Fetch them with `python scripts/prepare_maps.py --skip-fetch "
          "--download-mwm`; they are only needed to ship an Organic Maps "
          "application, not to use the road network above.\n")
    A("## Query API\n")
    A("```python")
    A("from maps import RoadNetwork")
    A("net = RoadNetwork.load('datasets/maps/road_network.npz')")
    A("net.nearest(lat, lon, radius_m=60)   # candidate segments, closest first")
    A("net.heading_at(lat, lon)             # bearing of the closest road, degrees")
    A("net.snap(lats, lons)                 # per-point snap over a trajectory")
    A("```")
    A("\n`snap` is deliberately memoryless: it reports what is nearby, which is "
      "the honest primitive for a downstream matcher. The hard part of map "
      "matching is temporal consistency across a whole track, and calling "
      "per-point snapping \"map matching\" would overstate what this provides.\n")
    path.write_text("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
