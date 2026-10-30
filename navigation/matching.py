"""Causal directed road matcher with graph-only transition distances."""
from dataclasses import dataclass, replace
import math

from maps.graph import RouteNotFound
from maps.location import bearing_deg, haversine_m
from navigation.routing import RoadPosition


@dataclass(frozen=True)
class NavigationMatch:
    fused: object                    # original Stage-12 FusionOutput, unmodified
    position: RoadPosition | None
    reason: str
    transition_m: float | None = None
    score_margin: float | None = None


class DirectedMatcher:
    """Bounded causal candidate scoring, not a batch Viterbi smoother.

    Nearby projections are scored by uncertainty, course, and road-path distance
    from the last accepted candidate. An unreachable transition stays impossible.
    Long gaps explicitly reacquire; no distance is invented across them.
    """
    def __init__(self, region):
        self.region = region
        self.last = None

    def reset(self):
        self.last = None

    def match(self, fused, preferred_edges=()):
        fix = fused.fix
        if fix is None:
            return NavigationMatch(fused, None, 'position unavailable')
        candidates = self.region.candidates(fix.latitude, fix.longitude, radius=60., limit=4)
        previous = self.last
        dt = None if previous is None else fix.timestamp-previous.fused.fix.timestamp
        if dt is not None and dt <= 0:
            return NavigationMatch(fused, None, 'duplicate or backward position')
        linked = previous is not None and dt <= 15.
        moved = (haversine_m(previous.fused.fix.latitude, previous.fused.fix.longitude,
                            fix.latitude, fix.longitude) if linked else 0.)
        sigma = max(3., fix.accuracy_m or 10.)
        scored = []
        for p in candidates:
            if p.offset_m > max(12., min(45., 2*sigma)):
                continue
            for edge in self.region.directions(p):
                directed = replace(p, edge_id=edge)
                score = .5*(p.offset_m/sigma)**2
                if previous is None and edge in preferred_edges:
                    score -= .1  # direction tie only at acquisition; never snaps to route
                if fix.heading_deg is not None and (fix.speed_mps or 0) >= 1.:
                    g = self.region.graph; u = self.region.sources[edge]; v = g.indices[edge]
                    bearing = bearing_deg(g.node_lat[u], g.node_lon[u], g.node_lat[v], g.node_lon[v])
                    error = abs((bearing-fix.heading_deg+180)%360-180)
                    if error > 100:
                        continue
                    score += .5*(error/30.)**2
                transition = None
                if linked:
                    # Allow a bounded backward jitter on the same directed edge.
                    # It is not treated as legal reverse travel or travelled metres.
                    prev = previous.position
                    f0 = self.region.edge_fraction(edge, prev.fraction) if prev.edge_id == edge else 0
                    f1 = self.region.edge_fraction(edge, p.fraction)
                    jitter = ((f0-f1)*self.region.graph.weight[edge] if prev.edge_id == edge else float('inf'))
                    if 0 <= jitter <= min(10., sigma):
                        transition = 0.
                    else:
                        try:
                            _, transition, _ = self.region.path(prev, directed, max_explore=4000,
                                cap_m=min(2000., moved+max(50., 4*sigma, (fix.speed_mps or 0)*dt)))
                        except RouteNotFound:
                            continue
                    score += abs(transition-moved)/max(10., sigma*2)
                scored.append((score, edge, directed, transition))
        if not scored:
            return NavigationMatch(fused, None, 'no plausible connected road candidate')
        scored.sort(key=lambda x: (x[0], x[1]))
        best = scored[0]
        # Ignore opposite directions on the same undirected geometry when
        # reporting spatial ambiguity; direction is resolved by course/history.
        competitors = [s[0] for s in scored[1:] if s[2].segment_id != best[2].segment_id and
                       haversine_m(s[2].latitude, s[2].longitude, best[2].latitude, best[2].longitude) > 5.]
        margin = min(competitors)-best[0] if competitors else None
        if margin is not None and margin < .25:
            return NavigationMatch(fused, None, 'ambiguous parallel-road candidates', score_margin=margin)
        out = NavigationMatch(fused, best[2], 'graph matched' if linked else 'acquired without bridging gap',
                              best[3], margin)
        self.last = out
        return out
