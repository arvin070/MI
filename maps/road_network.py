"""Compiled road network: geometry, attributes, spatial index, queries.

An Overpass response is verbose JSON with one dictionary per way and one per
coordinate.  This module turns a set of tiles into flat typed arrays — the
representation everything downstream actually wants:

* ``lat1/lon1/lat2/lon2``  one entry per **segment** (a consecutive pair of way
  nodes), because matching is always against a straight piece of road, never a
  whole way;
* per-segment ``way_index`` into deduplicated way attributes (class, name,
  one-way, speed limit), so attributes cost one small array rather than being
  repeated per segment;
* a :class:`~maps.spatial_index.GridIndex`.

Ways are deduplicated across tiles by OSM id: adjacent tiles overlap by the
margin, so the same road arrives more than once.

The result saves to a single ``.npz`` and loads memory-mapped, so a consumer
pays no parsing cost and no network access.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .extents import haversine_m
from .road_classes import DRIVABLE_CLASSES
from .spatial_index import GridIndex

__all__ = ["RoadNetwork", "build_network", "HIGHWAY_CODES", "MatchCandidate"]

#: stable integer codes, ordered roughly by importance
HIGHWAY_CODES = {c: i for i, c in enumerate(
    ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
     "residential", "living_street", "road", "service", "track",
     "motorway_link", "trunk_link", "primary_link", "secondary_link",
     "tertiary_link", "other"])}
CODE_TO_HIGHWAY = {v: k for k, v in HIGHWAY_CODES.items()}

#: fallback design speeds (km/h) when a way carries no maxspeed tag
DEFAULT_SPEED_KMH = {
    "motorway": 112, "trunk": 96, "primary": 96, "secondary": 80, "tertiary": 64,
    "unclassified": 48, "residential": 48, "living_street": 20, "road": 48,
    "service": 20, "track": 20, "motorway_link": 80, "trunk_link": 64,
    "primary_link": 64, "secondary_link": 48, "tertiary_link": 48, "other": 48,
}


def _parse_maxspeed(value: str | None, highway: str) -> float:
    """OSM ``maxspeed`` to km/h, falling back to a class default."""
    if not value:
        return float(DEFAULT_SPEED_KMH.get(highway, 48))
    v = str(value).strip().lower()
    try:
        if v.endswith("mph"):
            return float(v.replace("mph", "").strip()) * 1.609344
        if v.endswith("knots"):
            return float(v.replace("knots", "").strip()) * 1.852
        return float(v.split()[0])
    except (ValueError, IndexError):
        # "GB:national", "walk", "signals", ... are common and not numeric
        return float(DEFAULT_SPEED_KMH.get(highway, 48))


def _parse_oneway(tags: dict) -> int:
    v = str(tags.get("oneway", "")).strip().lower()
    if v in ("yes", "true", "1"):
        return 1
    if v in ("-1", "reverse"):
        return -1
    if tags.get("junction") in ("roundabout", "circular"):
        return 1
    if tags.get("highway") in ("motorway", "motorway_link", "trunk_link"):
        return 1
    return 0


@dataclass
class MatchCandidate:
    """One road segment near a query point."""

    segment_id: int
    distance_m: float
    bearing_deg: float          # direction of travel along the segment, 0 = north
    highway: str
    oneway: int
    speed_kmh: float
    way_id: int
    name: str
    lat: float                  # projected point on the segment
    lon: float


def _bearing_deg(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.degrees(np.arctan2(y, x)) % 360.0


class RoadNetwork:
    """Queryable road network compiled from OSM tiles."""

    def __init__(self, arrays: dict, names: list[str], index: GridIndex | None = None):
        self.a = arrays
        self.names = names
        self.index = index or GridIndex.build(
            arrays["lat1"], arrays["lon1"], arrays["lat2"], arrays["lon2"])

    # -- properties -------------------------------------------------------
    @property
    def n_segments(self) -> int:
        return len(self.a["lat1"])

    @property
    def n_ways(self) -> int:
        return len(self.a["way_id"])

    def summary(self) -> dict:
        cls = self.a["way_class"]
        counts = {CODE_TO_HIGHWAY.get(int(c), "?"): int((cls == c).sum())
                  for c in np.unique(cls)}
        return {"segments": self.n_segments, "ways": self.n_ways,
                "length_km": float(self.a["length_m"].sum() / 1000),
                "by_class": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}

    # -- queries ----------------------------------------------------------
    def nearest(self, lat: float, lon: float, radius_m: float = 60.0,
                max_results: int = 5, classes: list[str] | None = None
                ) -> list[MatchCandidate]:
        """Road segments near a point, closest first.

        Distance is to the *segment*, not to its endpoints: a fix beside the
        middle of a long straight would otherwise be reported hundreds of metres
        from a road it is sitting on.
        """
        cand = self.index.candidates(lat, lon, radius_m)
        if cand.size == 0:
            return []
        a = self.a
        la1, lo1 = a["lat1"][cand], a["lon1"][cand]
        la2, lo2 = a["lat2"][cand], a["lon2"][cand]
        # local equirectangular projection: exact enough over tens of metres
        kx = 111_320.0 * np.cos(np.radians(lat))
        ky = 111_320.0
        px, py = (lon - lo1) * kx, (lat - la1) * ky
        vx, vy = (lo2 - lo1) * kx, (la2 - la1) * ky
        vv = vx * vx + vy * vy
        t = np.where(vv > 1e-12, (px * vx + py * vy) / np.maximum(vv, 1e-12), 0.0)
        t = np.clip(t, 0.0, 1.0)
        dx, dy = px - t * vx, py - t * vy
        dist = np.sqrt(dx * dx + dy * dy)

        keep = dist <= radius_m
        if classes is not None:
            allow = {HIGHWAY_CODES.get(c, HIGHWAY_CODES["other"]) for c in classes}
            keep &= np.isin(a["way_class"][cand], list(allow))
        cand, dist, t = cand[keep], dist[keep], t[keep]
        if cand.size == 0:
            return []
        order = np.argsort(dist)[:max_results]
        out = []
        for k in order:
            s = int(cand[k])
            w = int(a["way_index"][s])
            proj_lat = float(a["lat1"][s] + t[k] * (a["lat2"][s] - a["lat1"][s]))
            proj_lon = float(a["lon1"][s] + t[k] * (a["lon2"][s] - a["lon1"][s]))
            cls = CODE_TO_HIGHWAY.get(int(a["way_class"][s]), "other")
            out.append(MatchCandidate(
                segment_id=s, distance_m=float(dist[k]),
                bearing_deg=float(a["bearing"][s]), highway=cls,
                oneway=int(a["way_oneway"][w]), speed_kmh=float(a["way_speed"][w]),
                way_id=int(a["way_id"][w]),
                name=self.names[w] if w < len(self.names) else "",
                lat=proj_lat, lon=proj_lon))
        return out

    def heading_at(self, lat: float, lon: float, radius_m: float = 40.0
                   ) -> float | None:
        """Bearing of the closest road, or ``None`` if nothing is near."""
        c = self.nearest(lat, lon, radius_m, 1)
        return c[0].bearing_deg if c else None

    def snap(self, lats, lons, radius_m: float = 60.0) -> dict:
        """Snap a trajectory to the network, point by point.

        Deliberately memoryless — no transition model, no Viterbi. It reports
        what is nearby, which is the honest primitive for a downstream matcher to
        build on; presenting per-point snapping as map matching would overstate
        it, because the hard part of matching is the temporal consistency this
        does not attempt.
        """
        lats = np.asarray(lats, float)
        lons = np.asarray(lons, float)
        n = len(lats)
        out = {"distance_m": np.full(n, np.nan), "bearing_deg": np.full(n, np.nan),
               "speed_kmh": np.full(n, np.nan), "segment_id": np.full(n, -1, np.int64),
               "lat": np.full(n, np.nan), "lon": np.full(n, np.nan),
               "class_code": np.full(n, -1, np.int16)}
        for i in range(n):
            if not (np.isfinite(lats[i]) and np.isfinite(lons[i])):
                continue
            c = self.nearest(lats[i], lons[i], radius_m, 1)
            if not c:
                continue
            m = c[0]
            out["distance_m"][i] = m.distance_m
            out["bearing_deg"][i] = m.bearing_deg
            out["speed_kmh"][i] = m.speed_kmh
            out["segment_id"][i] = m.segment_id
            out["lat"][i] = m.lat
            out["lon"][i] = m.lon
            out["class_code"][i] = HIGHWAY_CODES.get(m.highway, HIGHWAY_CODES["other"])
        return out

    # -- persistence ------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self.a)
        payload.update(self.index.to_dict())
        payload["way_name"] = np.array(self.names, dtype=object)
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RoadNetwork":
        z = np.load(path, allow_pickle=True)
        arrays = {k: z[k] for k in z.files
                  if not k.startswith("index_") and k != "way_name"}
        names = [str(x) for x in z["way_name"]]
        return cls(arrays, names, GridIndex.from_dict(z))


def build_network(tiles: list[dict], classes: list[str] | None = None,
                  cell_deg: float = 0.005, verbose: bool = True) -> RoadNetwork:
    """Compile Overpass tile responses into a :class:`RoadNetwork`."""
    classes = set(classes or DRIVABLE_CLASSES)
    seen: set[int] = set()
    way_id, way_class, way_oneway, way_speed, names = [], [], [], [], []
    la1, lo1, la2, lo2, w_idx = [], [], [], [], []

    for tile in tiles:
        for el in tile.get("elements", []):
            if el.get("type") != "way":
                continue
            wid = int(el.get("id", -1))
            if wid in seen:
                continue                      # tiles overlap by their margin
            tags = el.get("tags", {}) or {}
            hw = tags.get("highway")
            if hw not in classes:
                continue
            geom = el.get("geometry") or []
            if len(geom) < 2:
                continue
            seen.add(wid)
            wi = len(way_id)
            way_id.append(wid)
            way_class.append(HIGHWAY_CODES.get(hw, HIGHWAY_CODES["other"]))
            way_oneway.append(_parse_oneway(tags))
            way_speed.append(_parse_maxspeed(tags.get("maxspeed"), hw))
            names.append(str(tags.get("name", ""))[:64])
            for p, q in zip(geom[:-1], geom[1:]):
                la1.append(p["lat"]); lo1.append(p["lon"])
                la2.append(q["lat"]); lo2.append(q["lon"])
                w_idx.append(wi)

    if not la1:
        raise ValueError("no drivable ways found in the supplied tiles")

    a = {
        "lat1": np.asarray(la1, np.float64), "lon1": np.asarray(lo1, np.float64),
        "lat2": np.asarray(la2, np.float64), "lon2": np.asarray(lo2, np.float64),
        "way_index": np.asarray(w_idx, np.int32),
        "way_id": np.asarray(way_id, np.int64),
        "way_class": np.zeros(len(w_idx), np.int16),
        "way_oneway": np.asarray(way_oneway, np.int8),
        "way_speed": np.asarray(way_speed, np.float32),
    }
    a["way_class"] = np.asarray(way_class, np.int16)[a["way_index"]]
    a["length_m"] = haversine_m(a["lat1"], a["lon1"], a["lat2"], a["lon2"]).astype(np.float32)
    a["bearing"] = _bearing_deg(a["lat1"], a["lon1"], a["lat2"], a["lon2"]).astype(np.float32)

    if verbose:
        print(f"  compiled {len(way_id):,} ways -> {len(la1):,} segments "
              f"({a['length_m'].sum()/1000:,.0f} km)", flush=True)
    idx = GridIndex.build(a["lat1"], a["lon1"], a["lat2"], a["lon2"], cell_deg)
    return RoadNetwork(a, names, idx)
