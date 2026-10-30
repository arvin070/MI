#!/usr/bin/env python3
"""Download named Organic Maps regions, with verification.

    # everything in the Southern Zonal Council, plus the southern UTs
    python scripts/download_regions.py --preset south_india

    # or by explicit name / substring
    python scripts/download_regions.py --match India_Kerala India_Tamil
    python scripts/download_regions.py --list India

Each file is HEAD-checked before download, written to a ``.part`` name and moved
into place only after the byte count matches what the mirror advertised, so an
interrupted transfer can never be mistaken for a finished one.  Re-running skips
files already present at the right size.

These are Organic Maps ``.mwm`` files: a private binary format read by the
Organic Maps C++ engine.  They are map *resources* for a deployment, not
something this pipeline parses — road geometry for analysis comes from OSM via
``scripts/prepare_maps.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from maps.organic_maps import OrganicMapsCatalogue  # noqa: E402

#: The Southern Zonal Council states plus the two southern union territories.
#: Karnataka is published as two halves and Puducherry is contained within the
#: Tamil Nadu file, so neither appears as its own entry.
PRESETS: dict[str, list[str]] = {
    "south_india": [
        "India_Andhra Pradesh",
        "India_Karnataka_North",
        "India_Karnataka_South",
        "India_Kerala",
        "India_Tamil Nadu",
        "India_Telangana",
        "India_Lakshadweep",
        "India_Andaman and Nicobar Islands",
    ],
    "south_india_mainland": [
        "India_Andhra Pradesh",
        "India_Karnataka_North",
        "India_Karnataka_South",
        "India_Kerala",
        "India_Tamil Nadu",
        "India_Telangana",
    ],
    "india_all": [],          # filled at runtime from the catalogue
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--match", nargs="*", default=[],
                    help="region ids or substrings to include")
    ap.add_argument("--list", nargs="?", const="", default=None,
                    help="list matching regions and exit")
    ap.add_argument("--out", default="datasets/maps/mwm")
    ap.add_argument("--cache-dir", default="datasets/maps/organic_maps")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cat = OrganicMapsCatalogue(cache_dir=args.cache_dir).load()
    version = str(cat.version)

    if args.list is not None:
        hits = cat.candidates_by_name(args.list) if args.list else sorted(cat.regions)
        total = sum(cat.regions[r].size_mb for r in hits)
        for r in hits:
            print(f"  {r:<52s} {cat.regions[r].size_mb:8.1f} MB")
        print(f"  {len(hits)} regions, {total:,.0f} MB")
        return 0

    wanted: list[str] = []
    if args.preset:
        if args.preset == "india_all":
            wanted = [r for r in cat.candidates_by_name("India_")]
        else:
            wanted = list(PRESETS[args.preset])
    for m in args.match:
        wanted += ([m] if m in cat.regions else cat.candidates_by_name(m))
    wanted = sorted(dict.fromkeys(wanted))
    if not wanted:
        print("nothing selected; use --preset, --match or --list", file=sys.stderr)
        return 1

    unknown = [r for r in wanted if r not in cat.regions]
    if unknown:
        print(f"unknown regions: {unknown}", file=sys.stderr)
        return 1

    total_mb = sum(cat.regions[r].size_mb for r in wanted)
    print(f"[regions] {len(wanted)} regions, {total_mb:,.0f} MB, "
          f"map data version {version}")
    for r in wanted:
        print(f"    {r:<52s} {cat.regions[r].size_mb:8.1f} MB")
    if args.dry_run:
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results, t0 = [], time.time()
    for i, rid in enumerate(wanted, 1):
        reg = cat.regions[rid]
        live = reg.verify_urls(version)
        if not live:
            print(f"  [{i}/{len(wanted)}] {rid}: no reachable mirror", flush=True)
            results.append({"id": rid, "ok": False, "reason": "no live mirror"})
            continue
        print(f"  [{i}/{len(wanted)}] {rid} ({reg.size_mb:.1f} MB, "
              f"{len(live)} live mirror(s))", flush=True)
        path = reg.download(version, out_dir)
        ok = path is not None and path.exists()
        results.append({
            "id": rid, "ok": ok, "path": str(path) if ok else None,
            "bytes": path.stat().st_size if ok else None,
            "catalogue_bytes": reg.size_bytes,
            "size_matches": bool(ok and abs(path.stat().st_size - reg.size_bytes) < 1_000_000),
            "urls": [x["url"] for x in live],
        })

    good = [r for r in results if r["ok"]]
    got_mb = sum(r["bytes"] or 0 for r in good) / 1e6
    print(f"[regions] {len(good)}/{len(wanted)} downloaded, {got_mb:,.0f} MB "
          f"in {(time.time()-t0)/60:.1f} min -> {out_dir}")
    bad = [r for r in results if not r["ok"]]
    if bad:
        print(f"[regions] failed: {[r['id'] for r in bad]}", file=sys.stderr)
    mismatch = [r["id"] for r in good if not r["size_matches"]]
    if mismatch:
        print(f"[regions] size mismatch vs catalogue: {mismatch}", file=sys.stderr)

    manifest = out_dir / "manifest.json"
    prev = json.load(open(manifest)) if manifest.exists() else {}
    prev.setdefault("regions", {})
    prev["map_data_version"] = version
    for r in results:
        prev["regions"][r["id"]] = r
    prev["total_bytes"] = sum(v.get("bytes") or 0 for v in prev["regions"].values())
    with open(manifest, "w") as f:
        json.dump(prev, f, indent=2)
    print(f"[regions] manifest: {manifest}")
    return 0 if len(good) == len(wanted) else 1


if __name__ == "__main__":
    raise SystemExit(main())
