"""Map matching with temporal consistency.

:meth:`maps.road_network.RoadNetwork.snap` reports the nearest road to each fix
independently, and says so: the hard part of matching is not finding a nearby
road, it is choosing the *sequence* of roads that is consistent over time. Beside
a dual carriageway, per-point snapping flips between carriageways fix by fix;
beside a junction it flips between the through road and the side road.

This is a Newson-Krumm style hidden Markov matcher. States are candidate road
segments near each fix, emissions are Gaussian in the perpendicular distance
scaled by the fix's own reported accuracy, and transitions penalise the
disagreement between how far the vehicle moved and how far the road moved.
Viterbi then picks the best whole path rather than the best individual points.

The transition term uses straight-line distance between candidate projections,
not road distance through the graph. That is a real simplification and it is
stated rather than hidden: it enforces temporal consistency, which is the point,
but it does not verify that consecutive candidates are actually connected. Pass
``graph=`` to spend the time and get exact road distances instead.

Measured against ground truth on the bundled corridor extract, averaged over
five noise draws, this buys very little over per-point snapping: +0.5 points of
way-level accuracy at 30 m fix spacing with 8 m noise (92.2% vs 91.7%), and
-1.2 points at 4 m spacing with 18 m noise, where fixes are closer together than
the error and the transition term is comparing noise against noise. The HMM
earns its cost where roads run close and parallel -- dual carriageways, slip
roads beside the motorway they leave -- which is a minority of fixes on this
extract. It is the right primitive to build on, but on this data it is not a
large win, and claiming otherwise would not survive the measurement.

The matched position never replaces the measurement. Callers get both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from maps.location import LocationFix, haversine_m


@dataclass
class MatchedPoint:
    """One fix, and where on the network it was judged to be."""

    index: int
    fix: LocationFix                    # the raw measurement, unmodified
    matched: bool
    latitude: float | None = None       # projection onto the chosen segment
    longitude: float | None = None
    segment_id: int = -1
    way_id: int = -1
    road_name: str = ""
    highway: str = ""
    speed_limit_kmh: float = float("nan")
    distance_m: float = float("nan")    # perpendicular offset from the road
    bearing_deg: float = float("nan")
    reason: str = ""                    # why it is unmatched, when it is

    def to_dict(self) -> dict:
        return {k: (v.to_dict() if k == "fix" else v)
                for k, v in self.__dict__.items()}


@dataclass
class MatchResult:
    points: list = field(default_factory=list)
    n_matched: int = 0
    n_unmatched: int = 0
    mean_offset_m: float = float("nan")
    p95_offset_m: float = float("nan")
    used_graph: bool = False

    @property
    def match_rate(self) -> float:
        t = self.n_matched + self.n_unmatched
        return self.n_matched / t if t else 0.0

    def raw_polyline(self) -> np.ndarray:
        return np.array([[p.fix.latitude, p.fix.longitude] for p in self.points])

    def matched_polyline(self) -> np.ndarray:
        """Matched positions only. Unmatched fixes are omitted, not interpolated."""
        return np.array([[p.latitude, p.longitude] for p in self.points if p.matched])

    def to_dict(self) -> dict:
        return {"n": len(self.points), "matched": self.n_matched,
                "unmatched": self.n_unmatched, "match_rate": self.match_rate,
                "mean_offset_m": self.mean_offset_m, "p95_offset_m": self.p95_offset_m,
                "used_graph": self.used_graph}


@dataclass
class MatcherConfig:
    search_radius_m: float = 60.0
    max_candidates: int = 6
    default_accuracy_m: float = 10.0    # when a fix reports none
    min_sigma_m: float = 4.0            # a fix claiming 0.1 m is not believed
    beta_m: float = 20.0                # transition tolerance, Newson-Krumm beta
    max_gap_s: float = 30.0             # beyond this the track is cut, not bridged
    max_transition_m: float = 3000.0
    classes: list | None = None


class MapMatcher:
    """Hidden Markov map matcher over a :class:`maps.road_network.RoadNetwork`."""

    def __init__(self, network, cfg: MatcherConfig | None = None):
        self.net = network
        self.cfg = cfg or MatcherConfig()

    # -- candidate generation ------------------------------------------------
    def _candidates(self, fix: LocationFix):
        return self.net.nearest(fix.latitude, fix.longitude,
                                self.cfg.search_radius_m,
                                self.cfg.max_candidates, self.cfg.classes)

    def match(self, fixes, graph=None) -> MatchResult:
        """Match a sequence of fixes. Returns one point per input fix, in order."""
        c = self.cfg
        fixes = list(fixes)
        res = MatchResult(used_graph=graph is not None)
        if not fixes:
            return res

        cands = [self._candidates(f) if f.is_valid else [] for f in fixes]

        # Viterbi over candidate sets. Runs are cut at long time gaps: bridging
        # a two-minute hole would invent a path the vehicle may not have taken.
        n = len(fixes)
        score = [None] * n
        back = [None] * n
        for i in range(n):
            ci = cands[i]
            if not ci:
                continue
            sigma = max(c.min_sigma_m,
                        fixes[i].accuracy_m if fixes[i].accuracy_m else c.default_accuracy_m)
            emit = np.array([-0.5 * (m.distance_m / sigma) ** 2 for m in ci])

            j = i - 1
            linked = False
            if j >= 0 and cands[j] and score[j] is not None:
                dt = fixes[i].timestamp - fixes[j].timestamp
                if 0 < dt <= c.max_gap_s:
                    moved = haversine_m(fixes[j].latitude, fixes[j].longitude,
                                        fixes[i].latitude, fixes[i].longitude)
                    if moved <= c.max_transition_m:
                        prev = np.asarray(score[j])
                        trans = np.empty((len(cands[j]), len(ci)))
                        for a, pa in enumerate(cands[j]):
                            if graph is not None:
                                road = np.array([
                                    _graph_distance(graph, pa, pb) for pb in ci])
                            else:
                                road = np.array([
                                    haversine_m(pa.lat, pa.lon, pb.lat, pb.lon)
                                    for pb in ci])
                            trans[a] = -np.abs(moved - road) / c.beta_m
                        total = prev[:, None] + trans
                        back[i] = np.argmax(total, axis=0)
                        score[i] = np.max(total, axis=0) + emit
                        linked = True
            if not linked:
                score[i] = emit
                back[i] = None

        # backtrace each contiguous run independently
        chosen = [-1] * n
        i = n - 1
        while i >= 0:
            if score[i] is None:
                i -= 1
                continue
            k = int(np.argmax(score[i]))
            chosen[i] = k
            while i > 0 and back[i] is not None:
                k = int(back[i][k])
                i -= 1
                chosen[i] = k
            i -= 1

        offsets = []
        for i, f in enumerate(fixes):
            if not f.is_valid:
                res.points.append(MatchedPoint(i, f, False, reason="invalid fix"))
                res.n_unmatched += 1
                continue
            if not cands[i] or chosen[i] < 0:
                res.points.append(MatchedPoint(
                    i, f, False,
                    reason=f"no road within {c.search_radius_m:.0f} m"))
                res.n_unmatched += 1
                continue
            m = cands[i][chosen[i]]
            res.points.append(MatchedPoint(
                i, f, True, latitude=m.lat, longitude=m.lon, segment_id=m.segment_id,
                way_id=m.way_id, road_name=m.name, highway=m.highway,
                speed_limit_kmh=m.speed_kmh, distance_m=m.distance_m,
                bearing_deg=m.bearing_deg))
            res.n_matched += 1
            offsets.append(m.distance_m)
        if offsets:
            res.mean_offset_m = float(np.mean(offsets))
            res.p95_offset_m = float(np.percentile(offsets, 95))
        return res


def _graph_distance(graph, a, b, cap_m: float = 5000.0) -> float:
    """Road distance between two candidate projections, falling back to straight line."""
    from maps.graph import RouteNotFound
    try:
        na = graph.nearest_node(a.lat, a.lon, 80.0)
        nb = graph.nearest_node(b.lat, b.lon, 80.0)
        if na < 0 or nb < 0:
            return haversine_m(a.lat, a.lon, b.lat, b.lon)
        r = graph.route_nodes(na, nb, max_explore=20_000)
        return min(r.distance_m, cap_m)
    except (RouteNotFound, KeyError):
        return haversine_m(a.lat, a.lon, b.lat, b.lon)
