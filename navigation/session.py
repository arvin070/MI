"""Offline navigation lifecycle: Stage-12 position -> progress -> guidance/reroute."""
from dataclasses import dataclass
from enum import Enum
import math

from fusion.engine import FusionState, FusionOutput
from maps.graph import RouteNotFound
from maps.location import haversine_m
from maps.region import RegionError
from navigation.matching import DirectedMatcher, NavigationMatch
from navigation.routing import RoutingRegion


class NavigationState(str, Enum):
    IDLE = 'IDLE'
    ACTIVE = 'ACTIVE'
    POSITION_UNAVAILABLE = 'POSITION_UNAVAILABLE'
    POSITION_UNCERTAIN = 'POSITION_UNCERTAIN'
    MATCH_UNAVAILABLE = 'MATCH_UNAVAILABLE'
    OFF_ROUTE = 'OFF_ROUTE'
    REROUTED = 'REROUTED'
    NO_ROUTE = 'NO_ROUTE'
    MAP_UNAVAILABLE = 'MAP_UNAVAILABLE'
    ARRIVED = 'ARRIVED'
    ROUTE_END = 'ROUTE_END'


@dataclass(frozen=True)
class NavigationOutput:
    state: NavigationState
    fused: FusionOutput | None
    match: NavigationMatch | None
    route: object | None
    route_revision: int
    distance_along_m: float
    remaining_m: float | None
    travelled_m: float
    remaining_time_s: float | None
    next_maneuver: object | None
    maneuver_distance_m: float | None
    message: str
    raw_gnss: object | None = None
    prediction: object | None = None  # reserved for future G2 consumption; never an override


class OfflineNavigator:
    def __init__(self, region: RoutingRegion | None, *, map_error=''):
        self.region = region
        self.map_error = map_error
        self.matcher = DirectedMatcher(region) if region is not None else None
        self.route = None
        self.destination = None
        self.revision = 0
        self.along = 0.
        self.travelled = 0.
        self.last_t = None
        self.last_progress_t = None
        self.off_since = None
        self.off_count = 0
        self.last_reroute_t = -math.inf
        self.latest = None
        self.arrived = False
        self._leg_occurrences = {}

    @classmethod
    def load(cls, directory):
        try:
            return cls(RoutingRegion.load(directory))
        except (RegionError, ValueError, OSError) as e:
            return cls(None, map_error=str(e))

    def _quality(self, fused, now):
        if fused is None or fused.fix is None or fused.state == FusionState.UNAVAILABLE:
            return NavigationState.POSITION_UNAVAILABLE, 'no live fused position; route retained'
        f = fused.fix
        if (not f.is_valid or not math.isfinite(now) or not 0 <= now-f.timestamp <= 2. or
            fused.timestamp != f.timestamp):
            return NavigationState.POSITION_UNAVAILABLE, 'invalid, future or stale fused position; route retained'
        if (fused.radius95_m is None or not math.isfinite(fused.radius95_m) or
            not 0 < fused.radius95_m <= 45. or fused.state == FusionState.DEGRADED):
            return NavigationState.POSITION_UNCERTAIN, 'position uncertainty too large for guidance or rerouting'
        return None

    def _adopt(self, plan):
        self.route = plan
        self.revision += 1
        self.along = 0.
        self.last_progress_t = None
        self.off_since = None; self.off_count = 0
        self.arrived = False
        self._leg_occurrences = {}
        for i, leg in enumerate(plan.legs):
            self._leg_occurrences.setdefault(leg.edge_id, []).append(i)

    def _output(self, state, fused, match, message, raw=None, prediction=None):
        remaining = None if self.route is None else max(0., self.route.distance_m-self.along)
        next_turn = None; turn_distance = None; eta = None
        if self.route is not None:
            eta = 0.
            for i, leg in enumerate(self.route.legs):
                left = max(0., self.route.cumulative_m[i+1]-max(self.along, self.route.cumulative_m[i]))
                eta += left/leg.distance_m*leg.duration_s
            if state in (NavigationState.ACTIVE, NavigationState.REROUTED):
                next_turn = next((m for m in self.route.maneuvers if
                                  m.kind != 'depart' and m.distance_along_m >= self.along-.1), None)
                turn_distance = None if next_turn is None else max(0., next_turn.distance_along_m-self.along)
        out = NavigationOutput(state, fused, match, self.route, self.revision, self.along,
                               remaining, self.travelled, eta, next_turn, turn_distance,
                               message, raw, prediction)
        self.latest = out
        return out

    def start(self, destination, fused, *, now=None):
        now = fused.timestamp if now is None and fused is not None else now
        if self.region is None:
            return self._output(NavigationState.MAP_UNAVAILABLE, fused, None, self.map_error)
        bad = self._quality(fused, now)
        if bad:
            return self._output(bad[0], fused, None, bad[1])
        try:
            plan = self.region.route((fused.fix.latitude, fused.fix.longitude), destination)
        except (RouteNotFound, RegionError, ValueError, TypeError) as e:
            return self._output(NavigationState.NO_ROUTE, fused, None, str(e))
        self.destination = tuple(destination)
        self.travelled = 0.
        self.last_t = None
        self.last_reroute_t = -math.inf
        self.matcher.reset()
        self._adopt(plan)
        return self.update(fused, now=now)

    def _progress(self, matched):
        p = matched.position
        possibilities = []
        for i in self._leg_occurrences.get(p.edge_id, []):
            leg = self.route.legs[i]
            lo, hi = sorted((leg.start_fraction, leg.end_fraction))
            if lo-1e-6 <= p.fraction <= hi+1e-6:
                f = (p.fraction-leg.start_fraction)/(leg.end_fraction-leg.start_fraction)
                along = self.route.cumulative_m[i]+f*leg.distance_m
                possibilities.append(along)
        if not possibilities:
            return None
        along = min(possibilities, key=lambda x: abs(x-self.along))
        # Prevent a projection near a later loop from skipping route sections.
        t = matched.fused.timestamp
        if self.last_progress_t is not None:
            if t-self.last_progress_t > 15 and len(possibilities) == 1:
                return along  # reacquire unambiguous progress, not distance travelled through a gap
            dt = min(15., t-self.last_progress_t)
            max_step = max(30., (matched.fused.fix.speed_mps or 0)*dt+2*matched.fused.radius95_m)
            if abs(along-self.along) > max_step:
                return None
        return along

    def _route_offset(self, fix):
        # Used only for deviation evidence, never to fabricate a guidance edge.
        import numpy as np
        p = np.asarray(self.route.geometry)
        if len(p) == 1:
            return haversine_m(fix.latitude, fix.longitude, *p[0])
        kx = 111320*math.cos(math.radians(fix.latitude))
        a = np.column_stack([(p[:-1, 1]-fix.longitude)*kx, (p[:-1, 0]-fix.latitude)*111320])
        b = np.column_stack([(p[1:, 1]-p[:-1, 1])*kx, (p[1:, 0]-p[:-1, 0])*111320])
        den = np.sum(b*b, axis=1)
        frac = np.clip(-np.sum(a*b, axis=1)/np.maximum(den, 1e-12), 0, 1)
        return float(np.min(np.linalg.norm(a+frac[:, None]*b, axis=1)))

    def update(self, fused, *, now=None, raw_gnss=None, prediction=None):
        now = fused.timestamp if now is None and fused is not None else now
        if self.region is None:
            return self._output(NavigationState.MAP_UNAVAILABLE, fused, None, self.map_error, raw_gnss, prediction)
        if self.route is None:
            return self._output(NavigationState.IDLE, fused, None, 'no active route', raw_gnss, prediction)
        bad = self._quality(fused, now)
        if bad:
            self.off_since = None; self.off_count = 0
            return self._output(bad[0], fused, None, bad[1], raw_gnss, prediction)
        if self.arrived:
            return self._output(NavigationState.ARRIVED, fused, None, 'destination reached; start a new route to resume', raw_gnss, prediction)
        if self.last_t is not None and fused.timestamp <= self.last_t:
            return self._output(NavigationState.POSITION_UNAVAILABLE, fused, None,
                                'duplicate/backward timestamp ignored', raw_gnss, prediction)
        if self.last_t is not None and fused.timestamp-self.last_t > 15:
            self.off_since = None; self.off_count = 0
        self.last_t = fused.timestamp
        match = self.matcher.match(fused, self._leg_occurrences)
        if match.position is None:
            self.off_since = None; self.off_count = 0
            return self._output(NavigationState.MATCH_UNAVAILABLE, fused, match, match.reason, raw_gnss, prediction)
        if match.transition_m is not None:
            self.travelled += match.transition_m
        along = self._progress(match)
        destination_offset = haversine_m(fused.fix.latitude, fused.fix.longitude, *self.destination)
        if not self.route.legs:
            along = 0.
        if along is not None:
            self.along = max(self.along, along)  # suppress small GPS backward jitter
            self.last_progress_t = fused.timestamp
            self.off_since = None; self.off_count = 0
            remaining = self.route.distance_m-self.along
            near_end = remaining <= 15. and fused.radius95_m <= 20.
            if near_end and destination_offset <= 20.:
                self.arrived = True
                state = NavigationState.ARRIVED
            elif near_end:
                state = NavigationState.ROUTE_END
            else:
                state = NavigationState.ACTIVE
            return self._output(state, fused, match, 'progress on directed road route', raw_gnss, prediction)
        # Deviation must exceed uncertainty, persist >=3 seconds and 3 fixes.
        offset = self._route_offset(fused.fix)
        threshold = max(25., fused.radius95_m+10.)
        wrong_direction = any(leg.segment_id == match.position.segment_id and
                              leg.edge_id != match.position.edge_id for leg in self.route.legs)
        meaningful = offset > threshold or (wrong_direction and (fused.fix.speed_mps or 0) > 2.)
        if meaningful:
            if self.off_since is None:
                self.off_since = fused.timestamp
            self.off_count += 1
        else:
            self.off_since = None; self.off_count = 0
        if (self.off_count >= 3 and fused.timestamp-self.off_since >= 3 and
            fused.timestamp-self.last_reroute_t >= 10):
            self.last_reroute_t = fused.timestamp
            try:
                goal = self.region.snap(self.destination)
                plan = self.region.plan(match.position, goal, self.destination)
                self._adopt(plan)  # preserve travelled distance and matcher continuity
                self.last_progress_t = fused.timestamp
                return self._output(NavigationState.REROUTED, fused, match,
                                    'offline reroute adopted', raw_gnss, prediction)
            except (RouteNotFound, RegionError) as e:
                return self._output(NavigationState.NO_ROUTE, fused, match,
                                    'reroute failed; previous route retained: '+str(e), raw_gnss, prediction)
        return self._output(NavigationState.OFF_ROUTE, fused, match,
                            'deviation pending; guidance suppressed', raw_gnss, prediction)
