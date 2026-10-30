#!/usr/bin/env python3
"""Build an OMR region package from the prepared OSM road network.

    .venv/bin/python scripts/stage11_build_region.py

Reads the road network compiled by the earlier maps pipeline, derives the
routing graph, and writes a validated, hashed OMR v1 package into the map store.
This is the only place in Stage 11 that *creates* map data; everything else
consumes it. It is offline: the inputs are already on disk.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from maps.graph import RoadGraph  # noqa: E402
from maps.region import Extent, GRAPH_NAME, ROADS_NAME, write_region  # noqa: E402
from maps.road_network import RoadNetwork  # noqa: E402
from maps.store import MapStore  # noqa: E402

DEFAULT_SRC = ROOT / "datasets/maps/road_network.npz"
DEFAULT_STORE = ROOT / "datasets/mapstore"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(DEFAULT_SRC))
    ap.add_argument("--store", default=str(DEFAULT_STORE))
    ap.add_argument("--region-id", default="uk_iovnbd_corridor")
    ap.add_argument("--version", default="2026-09-05")
    ap.add_argument("--no-graph", action="store_true")
    args = ap.parse_args()

    src = Path(args.source)
    if not src.exists():
        print(f"source network not found: {src}"); return 1
    t0 = time.time()
    net = RoadNetwork.load(src)
    a = net.a
    extent = Extent(
        lat_min=float(min(a["lat1"].min(), a["lat2"].min())),
        lat_max=float(max(a["lat1"].max(), a["lat2"].max())),
        lon_min=float(min(a["lon1"].min(), a["lon2"].min())),
        lon_max=float(max(a["lon1"].max(), a["lon2"].max())))
    print(f"[1] network {net.n_segments:,} segments, {net.n_ways:,} ways "
          f"({time.time()-t0:.1f}s)")
    print(f"    extent {extent.lat_min:.4f}..{extent.lat_max:.4f} N, "
          f"{extent.lon_min:.4f}..{extent.lon_max:.4f} E")

    work = ROOT / "results" / ".stage11_build"
    work.mkdir(parents=True, exist_ok=True)
    payloads = {ROADS_NAME: src}
    stats = net.summary()
    routable = False
    if not args.no_graph:
        t1 = time.time()
        g = RoadGraph.from_network(net, verbose=True)
        gp = work / GRAPH_NAME
        g.save(gp)
        payloads[GRAPH_NAME] = gp
        stats["graph"] = g.summary()
        routable = True
        print(f"[2] graph built and saved ({time.time()-t1:.1f}s)")

    store = MapStore(args.store)
    staged = work / args.region_id
    m = write_region(staged, args.region_id, args.version, extent, payloads,
                     stats=stats, routable=routable,
                     notes=["OpenStreetMap extract covering the IO-VNBD route "
                            "corridor; a corridor, not contiguous national "
                            "coverage, so routes between distant points may be "
                            "genuinely unreachable through this region."])
    print(f"[3] package written, content hash {m.content_hash()[:16]}...")
    info = store.install(staged, overwrite=True, verify=True)
    print(f"[4] installed {info.region_id} v{info.version} -> {info.path}")
    print(json.dumps(store.summary() | {"regions": "..."}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
