"""Organic Maps region resolution and map-file locations.

Organic Maps ships its offline maps as ``.mwm`` files, one per region, compiled
from OpenStreetMap by the project's ``generator_tool``.  The format is private to
the app's C++ reader, so this module does **not** attempt to parse it — the road
geometry this pipeline queries comes from OSM directly, which is the same
upstream.  What this module does provide is the deployment-facing half:

* which Organic Maps regions cover the dataset's routes,
* the size and download URL of each region's ``.mwm``,
* the mirrors the project publishes,

so an application that embeds Organic Maps knows exactly which map files to ship
alongside the model, and a reviewer can check that the road network used for
evaluation and the maps used at runtime describe the same places.

Region borders come from the project's ``data/borders/*.poly`` files (the
standard osmosis polygon format), and the hierarchy from ``data/countries.json``.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .extents import BBox

__all__ = ["OrganicMapsCatalogue", "Region", "regions_for_bbox",
           "regions_for_points", "MIRRORS"]

_RAW = "https://raw.githubusercontent.com/organicmaps/organicmaps/master"
COUNTRIES_URL = f"{_RAW}/data/countries.json"
BORDER_URL = _RAW + "/data/borders/{name}.poly"

#: mirrors the project lists on https://cdn.organicmaps.app/, with the path
#: prefix that actually serves the files.  These are probed rather than trusted:
#: ``verify_urls`` HEADs each candidate, because a published-but-dead link is
#: worse than no link, and at least one of the listed mirrors returns 404 for
#: every path variant tried.
MIRRORS = [
    "https://cdn.organicmaps.app/maps",
    "https://omaps.wfr.software/maps",
    "https://omaps.webfreak.org/maps",
]


@dataclass
class Region:
    """One downloadable Organic Maps region."""

    id: str
    size_bytes: int = 0
    polygons: list[np.ndarray] = field(default_factory=list)
    _bb: list | None = field(default=None, repr=False, compare=False)

    @property
    def size_mb(self) -> float:
        return self.size_bytes / 1e6

    def contains(self, lat, lon):
        """Point-in-region test; accepts scalars or arrays of coordinates."""
        la = np.atleast_1d(np.asarray(lat, float))
        lo = np.atleast_1d(np.asarray(lon, float))
        inside = np.zeros(la.shape, bool)
        for poly, bb in zip(self.polygons, self._bboxes()):
            todo = ~inside
            if not todo.any():
                break
            # cheap rectangle rejection before the ray cast: most regions are
            # nowhere near most points, and the ray cast is the expensive part
            near = todo & (lo >= bb[0]) & (lo <= bb[1]) & (la >= bb[2]) & (la <= bb[3])
            if not near.any():
                continue
            idx = np.flatnonzero(near)
            inside[idx] |= _point_in_poly_vec(la[idx], lo[idx], poly)
        return bool(inside[0]) if np.ndim(lat) == 0 else inside

    def _bboxes(self):
        if self._bb is None:
            self._bb = [np.array([p[:, 0].min(), p[:, 0].max(),
                                  p[:, 1].min(), p[:, 1].max()])
                        for p in self.polygons]
        return self._bb

    def download_urls(self, version: str | None = None) -> list[str]:
        """Candidate ``.mwm`` URLs.

        The data version is a dated directory that changes with every map
        release, so it is a parameter rather than something to hard-code; when
        omitted the mirror root is returned for the caller to list.
        """
        name = urllib.parse.quote(f"{self.id}.mwm")
        if version is None:
            return [f"{m}/" for m in MIRRORS]
        return [f"{m}/{version}/{name}" for m in MIRRORS]

    def verify_urls(self, version: str, timeout: int = 25) -> list[dict]:
        """HEAD each candidate URL and keep the ones that actually serve the file.

        The reported ``bytes`` is a second, independent confirmation that the
        right region was resolved: it should match the size the catalogue lists.
        """
        out = []
        for url in self.download_urls(version):
            try:
                req = urllib.request.Request(
                    url, method="HEAD",
                    headers={"User-Agent": "iovnbd-dead-reckoning/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if r.status == 200:
                        n = r.headers.get("Content-Length")
                        out.append({"url": url, "status": 200,
                                    "bytes": int(n) if n else None})
            except Exception:
                continue                      # a dead mirror is simply not listed
        return out

    def download(self, version: str, dest_dir: Path, timeout: int = 600,
                 progress: bool | None = None) -> Path | None:
        """Fetch the region's ``.mwm`` to ``dest_dir`` from the first live mirror.

        The file is written to a temporary name and moved into place only on a
        complete, size-checked transfer, so an interrupted download can never be
        mistaken for a finished one on the next run.
        """
        # carriage-return progress is for a terminal; writing it to a log file
        # produces one unreadable multi-megabyte line, so default to the terminal
        if progress is None:
            progress = sys.stdout.isatty()
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        final = dest_dir / f"{self.id}.mwm"
        for cand in self.verify_urls(version):
            expect = cand.get("bytes")
            if final.exists() and expect and final.stat().st_size == expect:
                return final
            tmp = final.with_suffix(".mwm.part")
            try:
                req = urllib.request.Request(
                    cand["url"], headers={"User-Agent": "iovnbd-dead-reckoning/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                    got = 0
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        if progress and expect:
                            print(f"\r    {self.id}: {got/1e6:7.1f} / {expect/1e6:.1f} MB",
                                  end="", flush=True)
                if progress:
                    print()
                if expect and got != expect:
                    tmp.unlink(missing_ok=True)
                    continue
                tmp.replace(final)
                return final
            except Exception:
                tmp.unlink(missing_ok=True)
                continue
        return None


def _point_in_poly_vec(lat: np.ndarray, lon: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorised even-odd ray cast; ``poly`` is (N, 2) as (lon, lat).

    Region borders carry tens of thousands of coastline vertices.  Looping in
    Python over regions x points x vertices takes minutes for a question that
    answers in well under a second when the crossing test runs over whole arrays.
    """
    x = np.asarray(lon, float)[:, None]
    y = np.asarray(lat, float)[:, None]
    xi, yi = poly[:, 0][None, :], poly[:, 1][None, :]
    xj, yj = np.roll(poly[:, 0], 1)[None, :], np.roll(poly[:, 1], 1)[None, :]
    straddles = (yi > y) != (yj > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = np.where(np.abs(yj - yi) > 1e-15, yj - yi, 1e-15)
        xint = (xj - xi) * (y - yi) / denom + xi
    return ((straddles & (x < xint)).sum(axis=1) % 2).astype(bool)


def _parse_poly(text: str) -> list[np.ndarray]:
    """Parse an osmosis ``.poly`` file into a list of (N, 2) lon/lat rings."""
    rings: list[np.ndarray] = []
    cur: list[tuple[float, float]] = []
    in_ring = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "END":
            if in_ring and cur:
                rings.append(np.asarray(cur, float))
            cur, in_ring = [], False
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                cur.append((float(parts[0]), float(parts[1])))
                in_ring = True
                continue
            except ValueError:
                pass
        # anything else is a file name or a ring label
    return rings


@dataclass
class OrganicMapsCatalogue:
    """The Organic Maps region tree, cached locally."""

    cache_dir: Path = Path("datasets/maps/organic_maps")
    regions: dict[str, Region] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get(self, url: str, dest: Path) -> str:
        if dest.exists():
            return dest.read_text()
        req = urllib.request.Request(
            url, headers={"User-Agent": "iovnbd-dead-reckoning/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            text = r.read().decode("utf-8", "replace")
        dest.write_text(text)
        return text

    def load(self) -> "OrganicMapsCatalogue":
        """Fetch (once) and flatten the region hierarchy."""
        text = self._get(COUNTRIES_URL, self.cache_dir / "countries.json")
        tree = json.loads(text)

        def walk(node: dict) -> None:
            rid = node.get("id")
            kids = node.get("g", [])
            if rid and not kids:                      # leaves are downloadable
                self.regions[rid] = Region(rid, int(node.get("s", 0) or 0))
            for k in kids:
                walk(k)

        walk(tree)
        self.version = tree.get("v")
        return self

    def load_borders(self, region_ids: list[str]) -> None:
        """Fetch the polygon borders for specific regions."""
        for rid in region_ids:
            r = self.regions.get(rid)
            if r is None or r.polygons:
                continue
            safe = rid.replace("/", "_")
            dest = self.cache_dir / f"{safe}.poly"
            try:
                text = self._get(BORDER_URL.format(name=urllib.parse.quote(rid)), dest)
                r.polygons = _parse_poly(text)
            except Exception:
                # a missing border file only costs exact resolution, not the run
                r.polygons = []

    def regions_containing(self, lat: float, lon: float) -> list[str]:
        return [rid for rid, r in self.regions.items()
                if r.polygons and bool(np.any(r.contains(lat, lon)))]

    def candidates_by_name(self, *needles: str) -> list[str]:
        """Regions whose id contains every needle (case-insensitive)."""
        out = []
        for rid in self.regions:
            low = rid.lower()
            if all(n.lower() in low for n in needles):
                out.append(rid)
        return sorted(out)


def regions_for_points(cat: OrganicMapsCatalogue, points: np.ndarray,
                       shortlist: list[str] | None = None,
                       max_points: int = 600) -> list[str]:
    """Regions containing any of the supplied (lat, lon) points.

    Resolving from the *route* rather than from its bounding box matters: the
    corpus spans a 206 x 105 km box but the vehicle only occupies a thin
    corridor inside it, and sampling the box returns regions the vehicle never
    enters — which would have a deployment shipping hundreds of megabytes of
    maps for roads it never drives.

    Borders are downloaded only for a shortlist, because testing against all
    ~1200 regions would mean fetching ~1200 polygon files for an answer a name
    filter narrows to a handful.
    """
    ids = shortlist if shortlist is not None else list(cat.regions)
    cat.load_borders(ids)
    P = np.asarray(points, float)
    if len(P) > max_points:
        P = P[:: max(1, len(P) // max_points)]
    hit: set[str] = set()
    for rid in ids:
        r = cat.regions[rid]
        if not r.polygons:
            continue
        if bool(np.any(r.contains(P[:, 0], P[:, 1]))):
            hit.add(rid)
    return sorted(hit)


def regions_for_bbox(cat: OrganicMapsCatalogue, bbox: BBox,
                     shortlist: list[str] | None = None,
                     grid: int = 12) -> list[str]:
    """Regions overlapping a bounding box.

    Kept for the case where only an extent is known; prefer
    :func:`regions_for_points` when the actual track is available, since a box
    over a long corridor overlaps regions the route never touches.
    """
    lats = np.linspace(bbox.lat_min, bbox.lat_max, grid)
    lons = np.linspace(bbox.lon_min, bbox.lon_max, grid)
    pts = np.array([(la, lo) for la in lats for lo in lons])
    return regions_for_points(cat, pts, shortlist)
