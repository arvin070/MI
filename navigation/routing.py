"""Strict offline routing over Stage-11 directed CSR road edges.

Endpoints project onto existing segments; partial edges use their actual
geometry and direction. No nearest-component resnap or straight-line fallback.
"""
from dataclasses import dataclass
import heapq
import math
from pathlib import Path

import numpy as np

from maps.graph import RoadGraph, RouteNotFound
from maps.location import haversine_m, bearing_deg
from maps.region import RegionError, RegionManifest, validate_region
from maps.road_network import RoadNetwork, CODE_TO_HIGHWAY


@dataclass(frozen=True)
class RoadPosition:
    segment_id: int
    fraction: float                  # in stored segment direction
    latitude: float
    longitude: float
    offset_m: float = 0.
    edge_id: int | None = None       # directed constraint, for live matching


@dataclass(frozen=True)
class Leg:
    edge_id: int
    segment_id: int
    way_id: int
    name: str
    highway: str
    start_fraction: float
    end_fraction: float
    start: tuple
    end: tuple
    distance_m: float
    duration_s: float
    end_node: int | None


@dataclass(frozen=True)
class Maneuver:
    kind: str
    instruction: str
    distance_along_m: float
    node_id: int | None
    incoming_edge: int | None
    outgoing_edge: int | None
    angle_deg: float | None
    road_name: str


@dataclass(frozen=True)
class Intersection:
    node_id: int
    distance_along_m: float
    incoming_edge: int
    outgoing_edge: int
    alternatives: tuple             # actual outgoing CSR edge IDs


@dataclass(frozen=True)
class RoutePlan:
    legs: tuple[Leg, ...]
    geometry: tuple
    cumulative_m: tuple
    maneuvers: tuple[Maneuver, ...]
    intersections: tuple[Intersection, ...]
    distance_m: float
    duration_s: float
    origin: RoadPosition
    destination: RoadPosition
    requested_destination: tuple
    explored: int
    region_id: str
    eta_basis: str = 'map speed or Stage-11 road-class default; no traffic or junction delay'
    limitations: tuple = (
        'Stage-11 graph topology uses rounded coordinate identity; original OSM node IDs are absent',
        'No turn restriction relations, access profiles, lane guidance or roundabout exit numbering',
        'Route is confined to one downloaded region; endpoint offsets are not road connectors',
    )


class RoutingRegion:
    def __init__(self, network, graph, extent, region_id='test'):
        self.net, self.graph, self.extent, self.region_id = network, graph, extent, region_id
        self._validate()
        g, a = graph, network.a
        self.sources = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
        seg = g.edge_seg
        forward = ((np.abs(g.node_lat[self.sources]-a['lat1'][seg]) < 2e-7) &
                   (np.abs(g.node_lon[self.sources]-a['lon1'][seg]) < 2e-7))
        from maps.extents import haversine_m as distances
        # Bound validation working memory on million-edge offline regions.
        for lo in range(0, g.n_edges, 65536):
            hi = min(g.n_edges, lo+65536)
            src, dst = self.sources[lo:hi], g.indices[lo:hi]
            geo = distances(g.node_lat[src], g.node_lon[src], g.node_lat[dst], g.node_lon[dst])
            if np.any(g.weight[lo:hi]+1e-6 < .99*geo):
                raise RegionError('edge lengths violate the routing heuristic lower bound')
        self.forward = np.full(network.n_segments, -1, np.int64)
        self.reverse = np.full(network.n_segments, -1, np.int64)
        ids = np.arange(g.n_edges)
        self.forward[seg[forward]] = ids[forward]
        self.reverse[seg[~forward]] = ids[~forward]
        # Reject graph/geometry disagreement instead of manufacturing connectors.
        for mask, lat, lon, endlat, endlon in (
            (forward, 'lat1', 'lon1', 'lat2', 'lon2'),
            (~forward, 'lat2', 'lon2', 'lat1', 'lon1')):
            ix = ids[mask]; ss = seg[ix]
            if (np.any(np.abs(g.node_lat[self.sources[ix]]-a[lat][ss]) > 2e-7) or
                np.any(np.abs(g.node_lon[self.sources[ix]]-a[lon][ss]) > 2e-7) or
                np.any(np.abs(g.node_lat[g.indices[ix]]-a[endlat][ss]) > 2e-7) or
                np.any(np.abs(g.node_lon[g.indices[ix]]-a[endlon][ss]) > 2e-7)):
                raise RegionError('graph edge does not follow source road geometry')

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        check = validate_region(directory, deep=True)
        if not check['ok']:
            raise RegionError('; '.join(check['errors']))
        manifest = RegionManifest.read(directory)
        if 'roads.npz' not in manifest.files:
            raise RegionError('region has no declared roads payload')
        try:
            net = RoadNetwork.load(directory/'roads.npz')
            # Build locally if the valid region has no stored graph. Never download.
            graph = (RoadGraph.load(directory/'graph.npz') if 'graph.npz' in manifest.files
                     else RoadGraph.from_network(net))
            return cls(net, graph, manifest.extent, manifest.region_id)
        except (ValueError, IndexError, KeyError, OSError) as e:
            raise RegionError(f'invalid routing payload: {e}') from e

    def _validate(self):
        g, a = self.graph, self.net.a
        if (g.n_nodes == 0 or g.indptr.shape != (g.n_nodes+1,) or g.indptr[0] != 0 or
            g.indptr[-1] != g.n_edges or np.any(np.diff(g.indptr) < 0) or
            g.node_lon.shape != g.node_lat.shape or g.weight.shape != g.indices.shape or
            g.edge_seg.shape != g.indices.shape or not np.isfinite(g.node_lat).all() or
            not np.isfinite(g.node_lon).all() or not np.isfinite(g.weight).all() or
            np.any(g.weight <= 0) or np.any(g.indices < 0) or np.any(g.indices >= g.n_nodes) or
            np.any(g.edge_seg < 0) or np.any(g.edge_seg >= self.net.n_segments)):
            raise RegionError('malformed CSR graph')
        for key in ('lat1', 'lon1', 'lat2', 'lon2', 'length_m', 'bearing'):
            if not np.isfinite(a[key]).all():
                raise RegionError('nonfinite road geometry')
        if not np.allclose(g.weight, a['length_m'][g.edge_seg], rtol=1e-5, atol=1e-3):
            raise RegionError('graph weights disagree with source segment lengths')
        if np.any(a['length_m'] <= 0):
            raise RegionError('zero-length road segment')
        if np.any(a['way_index'] < 0) or np.any(a['way_index'] >= self.net.n_ways):
            raise RegionError('invalid segment way reference')
        if not np.isfinite(a['way_speed']).all() or np.any(a['way_speed'] <= 0):
            raise RegionError('invalid map speed')

    def directions(self, position):
        edges = (int(self.forward[position.segment_id]), int(self.reverse[position.segment_id]))
        return [e for e in edges if e >= 0 and (position.edge_id is None or position.edge_id == e)]

    def edge_fraction(self, edge, fraction):
        return fraction if self.forward[self.graph.edge_seg[edge]] == edge else 1-fraction

    def point(self, segment, fraction):
        a = self.net.a
        return (float(a['lat1'][segment]+fraction*(a['lat2'][segment]-a['lat1'][segment])),
                float(a['lon1'][segment]+fraction*(a['lon2'][segment]-a['lon1'][segment])))

    def candidates(self, lat, lon, radius=60., limit=6):
        if not (math.isfinite(lat) and math.isfinite(lon) and self.extent.contains(lat, lon)):
            return []
        out = []
        for c in self.net.nearest(lat, lon, radius, limit):
            a, seg = self.net.a, c.segment_id
            dy = a['lat2'][seg]-a['lat1'][seg]; dx = a['lon2'][seg]-a['lon1'][seg]
            frac = ((c.lat-a['lat1'][seg])/dy if abs(dy) > abs(dx)
                    else (c.lon-a['lon1'][seg])/dx)
            out.append(RoadPosition(seg, float(np.clip(frac, 0, 1)), c.lat, c.lon, c.distance_m))
        return out

    def snap(self, coordinate, radius=60.):
        if len(coordinate) != 2 or not all(math.isfinite(v) for v in coordinate):
            raise RouteNotFound('invalid coordinate')
        if not self.extent.contains(*coordinate):
            raise RouteNotFound('position outside downloaded region')
        candidates = self.candidates(*coordinate, radius=radius)
        if not candidates:
            raise RouteNotFound(f'no road within {radius:g} m; endpoint is not connected')
        return candidates[0]

    def route(self, origin, destination, max_explore=250000):
        start, goal = self.snap(origin), self.snap(destination)
        return self.plan(start, goal, tuple(destination), max_explore=max_explore)

    def path(self, start, goal, max_explore=250000, cap_m=float('inf')):
        """A* with virtual partial-edge endpoints; returns directed edge slices.

        Float32 Stage-11 lengths need a slightly reduced haversine heuristic.
        The 0.99 factor keeps it below the stored road lengths at OSM precision.
        """
        g = self.graph
        starts, goals = self.directions(start), self.directions(goal)
        if not starts or not goals:
            raise RouteNotFound('endpoint has no legal directed edge')
        best, result = cap_m, None
        for e in set(starts)&set(goals):
            f0, f1 = self.edge_fraction(e, start.fraction), self.edge_fraction(e, goal.fraction)
            if f1 >= f0:
                d = (f1-f0)*g.weight[e]
                if d <= best:
                    best, result = float(d), [(e, f0, f1)]
        target = {}
        for e in goals:
            n = int(self.sources[e]); f = self.edge_fraction(e, goal.fraction)
            target.setdefault(n, []).append((float(f*g.weight[e]), e, f))
        dist, previous, seeds, queue = {}, {}, {}, []
        def heuristic(n):
            return .99*haversine_m(g.node_lat[n], g.node_lon[n], goal.latitude, goal.longitude)
        for e in starts:
            f = self.edge_fraction(e, start.fraction); n = int(g.indices[e]); d = float((1-f)*g.weight[e])
            if d < dist.get(n, float('inf')):
                dist[n] = d; seeds[n] = (e, f, 1.)
                heapq.heappush(queue, (d+heuristic(n), d, n))
        explored = 0; end = None
        while queue:
            estimate, d, n = heapq.heappop(queue)
            if estimate > best:
                break
            if d != dist.get(n):
                continue
            explored += 1
            if explored > max_explore:
                raise RouteNotFound('offline search budget exhausted; no route claimed')
            for tail, edge, frac in target.get(n, []):
                if d+tail <= best:
                    best = d+tail; end = (n, edge, frac)
            for e in range(g.indptr[n], g.indptr[n+1]):
                m = int(g.indices[e]); nd = d+float(g.weight[e])
                if nd < min(best, dist.get(m, float('inf'))):
                    dist[m] = nd; previous[m] = (n, e)
                    seeds.pop(m, None)
                    heapq.heappush(queue, (nd+heuristic(m), nd, m))
        if end is not None:
            n, edge, frac = end
            tail = [(edge, 0., frac)]
            while n in previous:
                p, e = previous[n]; tail.append((e, 0., 1.)); n = p
            tail.append(seeds[n])
            result = list(reversed(tail))
        if result is None:
            raise RouteNotFound('no connected directed road path within search limits')
        return result, float(best), explored

    def plan(self, start, goal, requested_destination=None, max_explore=250000):
        slices, distance, explored = self.path(start, goal, max_explore)
        a, g = self.net.a, self.graph
        legs = []
        for edge, f0, f1 in slices:
            if f1-f0 < 1e-10:
                continue
            seg = int(g.edge_seg[edge]); way = int(a['way_index'][seg])
            forward = self.forward[seg] == edge
            s, t = (f0, f1) if forward else (1-f0, 1-f1)
            d = float((f1-f0)*g.weight[edge])
            legs.append(Leg(edge, seg, int(a['way_id'][way]), self.net.names[way],
                            CODE_TO_HIGHWAY.get(int(a['way_class'][seg]), 'road'),
                            s, t, self.point(seg, s), self.point(seg, t), d,
                            d/(float(a['way_speed'][way])/3.6),
                            int(g.indices[edge]) if abs(f1-1) < 1e-8 else None))
        cumulative = [0.]
        for leg in legs:
            cumulative.append(cumulative[-1]+leg.distance_m)
        geometry = tuple([legs[0].start]+[l.end for l in legs]) if legs else ((start.latitude, start.longitude),)
        instructions, intersections = self.guidance(legs, cumulative)
        return RoutePlan(tuple(legs), geometry, tuple(cumulative), tuple(instructions),
                         tuple(intersections), cumulative[-1], sum(l.duration_s for l in legs),
                         start, goal, requested_destination or (goal.latitude, goal.longitude),
                         explored, self.region_id)

    def guidance(self, legs, cumulative):
        if not legs:
            return [Maneuver('arrive', 'Road route ends here', 0., None, None, None, None, '')], []
        first = legs[0]
        instructions = [Maneuver('depart', 'Follow '+(first.name or 'the mapped road'), 0.,
                                 None, None, first.edge_id, None, first.name)]
        intersections = []
        g = self.graph
        for i, (before, after) in enumerate(zip(legs[:-1], legs[1:]), 1):
            node = before.end_node
            if node is None or node != self.sources[after.edge_id]:
                raise RegionError('route edges are not connected at a graph node')
            alternatives = tuple(int(e) for e in range(g.indptr[node], g.indptr[node+1])
                                 if g.indices[e] != self.sources[before.edge_id])
            reversing = (before.segment_id == after.segment_id and before.edge_id != after.edge_id)
            if len(alternatives) < 2 and not reversing:
                continue  # curve/shape vertex is not an invented intersection
            if len(alternatives) >= 2:
                intersections.append(Intersection(node, cumulative[i], before.edge_id,
                                                  after.edge_id, alternatives))
            incoming = bearing_deg(*before.start, *before.end)
            outgoing = bearing_deg(*after.start, *after.end)
            angle = (outgoing-incoming+180)%360-180
            magnitude = abs(angle)
            if magnitude >= 150:
                kind, text = 'uturn', 'Make a U-turn'
            elif magnitude >= 45:
                kind = 'right' if angle > 0 else 'left'; text = 'Turn '+kind
            elif magnitude >= 20:
                kind = 'slight_right' if angle > 0 else 'slight_left'
                text = 'Keep '+('right' if angle > 0 else 'left')
            else:
                kind, text = 'continue', 'Continue'
            text += ' onto '+(after.name or 'the mapped road')
            instructions.append(Maneuver(kind, text, cumulative[i], node, before.edge_id,
                                         after.edge_id, angle, after.name))
        instructions.append(Maneuver('arrive', 'Road route ends here', cumulative[-1],
                                     legs[-1].end_node, legs[-1].edge_id, None, None, legs[-1].name))
        return instructions, intersections
