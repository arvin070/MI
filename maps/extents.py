"""Geographic extent of the dataset and the map tiles needed to cover it.

Routes are lines, not areas: the corpus spans a 206 x 105 km box but the vehicle
only ever occupies a thin corridor inside it.  Fetching the bounding box would
download two orders of magnitude more road network than the trajectories can
ever touch, so coverage is computed as the set of tiles the GNSS track actually
enters, each grown by a metric margin so roads just outside a tile are still
present for matching.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["RouteExtent", "route_points", "trip_extents", "tile_cover", "BBox"]

EARTH_R = 6371008.8


@dataclass(frozen=True)
class BBox:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    def expand_metres(self, margin_m: float) -> "BBox":
        dlat = margin_m / 111_320.0
        mid = np.radians((self.lat_min + self.lat_max) / 2.0)
        dlon = margin_m / (111_320.0 * max(np.cos(mid), 1e-6))
        return BBox(self.lat_min - dlat, self.lat_max + dlat,
                    self.lon_min - dlon, self.lon_max + dlon)

    @property
    def area_km2(self) -> float:
        mid = np.radians((self.lat_min + self.lat_max) / 2.0)
        return ((self.lat_max - self.lat_min) * 111.32
                * (self.lon_max - self.lon_min) * 111.32 * float(np.cos(mid)))

    def as_overpass(self) -> str:
        """Overpass orders a bounding box as (south, west, north, east)."""
        return f"{self.lat_min:.6f},{self.lon_min:.6f},{self.lat_max:.6f},{self.lon_max:.6f}"

    def to_dict(self) -> dict:
        return {"lat_min": self.lat_min, "lat_max": self.lat_max,
                "lon_min": self.lon_min, "lon_max": self.lon_max}


@dataclass
class RouteExtent:
    trip_id: str
    group: str
    bbox: BBox
    n_fixes: int


def _valid(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Drop non-finite and null-island fixes.

    A GNSS receiver with no fix commonly reports exactly (0, 0); keeping those
    would stretch every bounding box to the Gulf of Guinea.
    """
    return (np.isfinite(lat) & np.isfinite(lon)
            & (np.abs(lat) > 1e-6) & (np.abs(lon) > 1e-6)
            & (np.abs(lat) <= 90.0) & (np.abs(lon) <= 180.0))


def route_points(root: str, trip_ids: set[str] | None = None) -> tuple[np.ndarray, list[RouteExtent]]:
    """All GNSS fixes on the trips used by the dataset, plus per-trip extents."""
    from data.io_vnbd_loader import discover_trips, load_phone_csv

    pts: list[np.ndarray] = []
    extents: list[RouteExtent] = []
    for ref in discover_trips(root):
        if trip_ids is not None and ref.trip_id not in trip_ids:
            continue
        ph, _ = load_phone_csv(ref.phone_csv)
        lat = ph["lat"].to_numpy(dtype=float)
        lon = ph["lon"].to_numpy(dtype=float)
        m = _valid(lat, lon)
        if m.sum() < 10:
            continue
        la, lo = lat[m], lon[m]
        pts.append(np.column_stack([la, lo]))
        extents.append(RouteExtent(
            ref.trip_id, ref.group,
            BBox(float(la.min()), float(la.max()), float(lo.min()), float(lo.max())),
            int(m.sum())))
    P = np.vstack(pts) if pts else np.zeros((0, 2))
    return P, extents


def trip_extents(root: str, trip_ids: set[str] | None = None) -> list[RouteExtent]:
    return route_points(root, trip_ids)[1]


def tile_cover(points: np.ndarray, step_deg: float = 0.1,
               margin_m: float = 400.0, subsample: int = 5) -> list[BBox]:
    """Tiles the route actually enters, each grown by ``margin_m``.

    Only tiles containing at least one fix are returned — a ring of neighbouring
    tiles would multiply the download by roughly 2.5x for roads the vehicle never
    came near.  The metric margin instead widens each real tile just enough that
    a road running alongside its edge is still available to a matcher.
    """
    if len(points) == 0:
        return []
    P = points[::max(1, int(subsample))]
    keys = np.unique(np.column_stack([
        np.floor(P[:, 0] / step_deg).astype(np.int64),
        np.floor(P[:, 1] / step_deg).astype(np.int64)]), axis=0)
    out = []
    for a, b in keys:
        out.append(BBox(a * step_deg, (a + 1) * step_deg,
                        b * step_deg, (b + 1) * step_deg).expand_metres(margin_m))
    return out


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in metres, vectorised."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
