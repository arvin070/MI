"""Trip polylines and progress along a computed route.

Two separate things live here and are deliberately not merged:

``TripTrack`` is the record of where the vehicle actually went -- an append-only
polyline of accepted fixes with cumulative distance and duration. It exists
whether or not a route was ever requested.

``RouteProgress`` measures a trip against a :class:`maps.graph.Route`: how far
along, how far remains, and whether the vehicle has left the route far enough
and for long enough to justify recomputing it. Off-route detection is
hysteretic on purpose. A single fix 60 m from the line is a bad fix; five in a
row is a wrong turn, and only the second one is worth rerouting for.

Nothing here produces manoeuvre instructions. Progress and rerouting are not
turn-by-turn guidance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from maps.location import LocationFix, haversine_m


@dataclass
class TripTrack:
    """Append-only polyline of where the vehicle went."""

    simplify_tolerance_m: float = 0.0     # 0 keeps every point
    lats: list = field(default_factory=list)
    lons: list = field(default_factory=list)
    times: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    cum_m: list = field(default_factory=list)
    n_rejected: int = 0

    def append(self, fix: LocationFix) -> bool:
        if not fix.is_valid:
            self.n_rejected += 1
            return False
        if self.lats:
            d = haversine_m(self.lats[-1], self.lons[-1], fix.latitude, fix.longitude)
            self.cum_m.append(self.cum_m[-1] + d)
        else:
            self.cum_m.append(0.0)
        self.lats.append(fix.latitude)
        self.lons.append(fix.longitude)
        self.times.append(fix.timestamp)
        self.sources.append(fix.source.value)
        return True

    # -- summary ------------------------------------------------------------
    @property
    def n_points(self) -> int:
        return len(self.lats)

    @property
    def distance_m(self) -> float:
        return self.cum_m[-1] if self.cum_m else 0.0

    @property
    def duration_s(self) -> float:
        return (self.times[-1] - self.times[0]) if len(self.times) > 1 else 0.0

    def polyline(self) -> np.ndarray:
        return np.column_stack([self.lats, self.lons]) if self.lats else np.zeros((0, 2))

    def simplified(self, tolerance_m: float | None = None) -> np.ndarray:
        """Douglas-Peucker, for storage and drawing. Never used for measurement."""
        tol = self.simplify_tolerance_m if tolerance_m is None else tolerance_m
        p = self.polyline()
        if tol <= 0 or len(p) < 3:
            return p
        keep = np.zeros(len(p), bool)
        keep[0] = keep[-1] = True
        stack = [(0, len(p) - 1)]
        lat0 = float(np.mean(p[:, 0]))
        kx = 111_320.0 * np.cos(np.radians(lat0))
        xy = np.column_stack([p[:, 1] * kx, p[:, 0] * 111_320.0])
        while stack:
            i, j = stack.pop()
            if j <= i + 1:
                continue
            a, b = xy[i], xy[j]
            ab = b - a
            L = np.hypot(*ab)
            seg = xy[i + 1:j]
            if L < 1e-9:
                d = np.hypot(*(seg - a).T)
            else:
                w = seg - a
                # 2-D cross product; numpy 2 dropped the 2-vector form of np.cross
                d = np.abs(ab[0] * w[:, 1] - ab[1] * w[:, 0]) / L
            k = int(np.argmax(d))
            if d[k] > tol:
                keep[i + 1 + k] = True
                stack += [(i, i + 1 + k), (i + 1 + k, j)]
        return p[keep]

    def to_dict(self) -> dict:
        return {"n_points": self.n_points, "distance_m": self.distance_m,
                "duration_s": self.duration_s, "rejected_fixes": self.n_rejected,
                "sources": sorted(set(self.sources)),
                "mean_speed_mps": (self.distance_m / self.duration_s)
                if self.duration_s > 0 else None}


@dataclass
class ProgressState:
    on_route: bool
    distance_along_m: float
    distance_remaining_m: float
    fraction: float
    offset_m: float
    nearest_index: int
    should_reroute: bool
    consecutive_off: int
    arrived: bool

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class RouteProgress:
    """Tracks a vehicle against a route and decides when to recompute it."""

    def __init__(self, route, off_route_m: float = 50.0,
                 off_route_fixes: int = 5, arrival_m: float = 30.0):
        self.route = route
        self.off_route_m = off_route_m
        self.off_route_fixes = off_route_fixes
        self.arrival_m = arrival_m
        self.consecutive_off = 0
        self.max_along_m = 0.0
        self.last: ProgressState | None = None
        p = route.polyline()
        self._lat = p[:, 0]
        self._lon = p[:, 1]
        self._cum = np.asarray(route.cum_dist_m, float)
        lat0 = float(np.mean(self._lat)) if len(self._lat) else 0.0
        self._kx = 111_320.0 * np.cos(np.radians(lat0))
        self._x = self._lon * self._kx
        self._y = self._lat * 111_320.0

    def update(self, fix: LocationFix) -> ProgressState:
        """Project a fix onto the route and report progress."""
        if not fix.is_valid or len(self._lat) < 2:
            st = ProgressState(False, self.max_along_m,
                               max(self.route.distance_m - self.max_along_m, 0.0),
                               0.0, float("nan"), -1, False, self.consecutive_off, False)
            self.last = st
            return st
        px, py = fix.longitude * self._kx, fix.latitude * 111_320.0
        ax, ay = self._x[:-1], self._y[:-1]
        vx, vy = self._x[1:] - ax, self._y[1:] - ay
        vv = vx * vx + vy * vy
        t = np.where(vv > 1e-12, ((px - ax) * vx + (py - ay) * vy)
                     / np.maximum(vv, 1e-12), 0.0)
        t = np.clip(t, 0.0, 1.0)
        dx, dy = px - (ax + t * vx), py - (ay + t * vy)
        d = np.hypot(dx, dy)
        i = int(np.argmin(d))
        offset = float(d[i])
        along = float(self._cum[i] + t[i] * (self._cum[i + 1] - self._cum[i]))
        # Progress does not run backwards on a noisy fix; a genuine reversal
        # shows up as an off-route condition instead.
        self.max_along_m = max(self.max_along_m, along)
        remaining = max(self.route.distance_m - self.max_along_m, 0.0)

        off = offset > self.off_route_m
        self.consecutive_off = self.consecutive_off + 1 if off else 0
        arrived = (remaining <= self.arrival_m
                   or haversine_m(fix.latitude, fix.longitude,
                                  self._lat[-1], self._lon[-1]) <= self.arrival_m)
        st = ProgressState(
            on_route=not off, distance_along_m=self.max_along_m,
            distance_remaining_m=remaining,
            fraction=(self.max_along_m / self.route.distance_m)
            if self.route.distance_m > 0 else 1.0,
            offset_m=offset, nearest_index=i,
            should_reroute=self.consecutive_off >= self.off_route_fixes and not arrived,
            consecutive_off=self.consecutive_off, arrived=bool(arrived))
        self.last = st
        return st

    def adopt(self, route) -> None:
        """Switch to a recomputed route and reset progress against it."""
        self.__init__(route, self.off_route_m, self.off_route_fixes, self.arrival_m)
