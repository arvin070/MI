"""Routing topology: a real road graph, and shortest paths over it.

The segment table produced by :mod:`maps.road_network` is geometry without
connectivity -- enough to ask "what road am I on", not enough to ask "how do I
get there". This module recovers the topology. OSM ways that meet at a junction
share the *same node coordinates*, so grouping endpoints by exact rounded
position reconstructs the node set: on the bundled extract, 2.00 M endpoints
collapse to 971 k nodes of which 153 k are true junctions between distinct ways.

Routing is A* over a CSR adjacency with a haversine heuristic. The heuristic is
admissible (great-circle distance never exceeds road distance), so the result is
a genuine shortest path, not a plausible-looking one.

What this is not: turn-by-turn navigation. There are no manoeuvre instructions,
no lane guidance, no traffic, and no voice. It computes routes, distances,
progress along them, and when to recompute. Calling that navigation would
overstate it.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from maps.location import bearing_deg, haversine_m

NODE_PRECISION = 7        # ~1 cm; OSM coordinates are stored to this precision


@dataclass
class Route:
    """A computed path through the graph."""

    node_ids: np.ndarray            # (N,) graph node indices, in order
    lats: np.ndarray                # (N,) polyline latitudes
    lons: np.ndarray
    cum_dist_m: np.ndarray          # (N,) distance from the start at each vertex
    edge_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    explored: int = 0
    start_snap_m: float = 0.0        # how far the origin moved to reach a road
    goal_snap_m: float = 0.0
    resnapped: bool = False          # an endpoint was off the routable network

    @property
    def distance_m(self) -> float:
        return float(self.cum_dist_m[-1]) if len(self.cum_dist_m) else 0.0

    @property
    def n_points(self) -> int:
        return len(self.lats)

    def polyline(self) -> np.ndarray:
        return np.column_stack([self.lats, self.lons])

    def to_dict(self) -> dict:
        return {"n_points": self.n_points, "distance_m": self.distance_m,
                "explored_nodes": int(self.explored),
                "start_snap_m": float(self.start_snap_m),
                "goal_snap_m": float(self.goal_snap_m),
                "resnapped_to_routable_network": bool(self.resnapped),
                "start": [float(self.lats[0]), float(self.lons[0])] if self.n_points else None,
                "end": [float(self.lats[-1]), float(self.lons[-1])] if self.n_points else None}


class RouteNotFound(RuntimeError):
    """No path exists within the search budget, or an endpoint is unreachable."""


class RoadGraph:
    """Directed road graph with CSR adjacency."""

    def __init__(self, node_lat, node_lon, indptr, indices, weight, edge_seg):
        self.node_lat = np.asarray(node_lat, np.float64)
        self.node_lon = np.asarray(node_lon, np.float64)
        self.indptr = np.asarray(indptr, np.int64)
        self.indices = np.asarray(indices, np.int64)
        self.weight = np.asarray(weight, np.float64)
        self.edge_seg = np.asarray(edge_seg, np.int64)
        self._cell = None

    # -- construction --------------------------------------------------------
    @classmethod
    def from_network(cls, net, respect_oneway: bool = True,
                     verbose: bool = False) -> "RoadGraph":
        a = net.a
        lat1, lon1 = np.asarray(a["lat1"], np.float64), np.asarray(a["lon1"], np.float64)
        lat2, lon2 = np.asarray(a["lat2"], np.float64), np.asarray(a["lon2"], np.float64)
        n_seg = len(lat1)
        pts = np.round(np.concatenate([
            np.column_stack([lat1, lon1]), np.column_stack([lat2, lon2])]),
            NODE_PRECISION)
        uniq, inv = np.unique(pts, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        u, v = inv[:n_seg], inv[n_seg:]
        w = np.asarray(a["length_m"], np.float64).copy()
        # A zero-length segment would make a shortest path ambiguous and can
        # loop the search; clamp rather than drop, so node indices stay aligned.
        w[~np.isfinite(w) | (w <= 0)] = 1e-3

        oneway = np.asarray(a["way_oneway"], np.int64)[np.asarray(a["way_index"], np.int64)]
        seg = np.arange(n_seg, dtype=np.int64)
        # oneway: 0 = both ways, 1 = forward only, -1 = reverse only
        fwd = np.ones(n_seg, bool) if not respect_oneway else (oneway >= 0)
        rev = np.ones(n_seg, bool) if not respect_oneway else (oneway <= 0)
        src = np.concatenate([u[fwd], v[rev]])
        dst = np.concatenate([v[fwd], u[rev]])
        ew = np.concatenate([w[fwd], w[rev]])
        es = np.concatenate([seg[fwd], seg[rev]])

        order = np.argsort(src, kind="stable")
        src, dst, ew, es = src[order], dst[order], ew[order], es[order]
        n_nodes = len(uniq)
        indptr = np.zeros(n_nodes + 1, np.int64)
        np.add.at(indptr, src + 1, 1)
        np.cumsum(indptr, out=indptr)
        if verbose:
            print(f"    graph: {n_nodes:,} nodes, {len(src):,} directed edges")
        return cls(uniq[:, 0], uniq[:, 1], indptr, dst, ew, es)

    # -- properties -----------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        return len(self.node_lat)

    @property
    def n_edges(self) -> int:
        return len(self.indices)

    def summary(self) -> dict:
        deg = np.diff(self.indptr)
        return {"nodes": self.n_nodes, "directed_edges": self.n_edges,
                "isolated_nodes": int((deg == 0).sum()),
                "mean_out_degree": float(deg.mean()),
                "total_edge_km": float(self.weight.sum() / 1000)}

    # -- nearest node ----------------------------------------------------------
    def _cells(self, cell_deg: float = 0.01):
        if self._cell is None:
            ky = np.floor(self.node_lat / cell_deg).astype(np.int64)
            kx = np.floor(self.node_lon / cell_deg).astype(np.int64)
            key = ky * 1_000_003 + kx
            order = np.argsort(key, kind="stable")
            uk, start = np.unique(key[order], return_index=True)
            self._cell = (cell_deg, uk, start, order, key[order])
        return self._cell

    def nearest_node(self, lat: float, lon: float, radius_m: float = 300.0,
                     component: int | None = None) -> tuple[int, float] | int:
        """Graph node closest to a point, or ``-1`` if nothing is within radius.

        ``component`` restricts the answer to one connected component, which is
        what routing needs: the nearest road may be a driveway stub that goes
        nowhere. Returns ``(node, distance_m)`` when a component is requested,
        so the caller can see how far the snap had to reach.
        """
        lab = None
        if component is not None:
            _, lab, _ = self.components()
        cell_deg, uk, start, order, keys = self._cells()
        best, best_d = -1, float("inf")
        r_cells = max(1, int(np.ceil((radius_m / 111_320.0) / cell_deg)))
        ky0 = int(np.floor(lat / cell_deg)); kx0 = int(np.floor(lon / cell_deg))
        for dy in range(-r_cells, r_cells + 1):
            for dx in range(-r_cells, r_cells + 1):
                k = (ky0 + dy) * 1_000_003 + (kx0 + dx)
                i = np.searchsorted(uk, k)
                if i >= len(uk) or uk[i] != k:
                    continue
                j0 = start[i]
                j1 = start[i + 1] if i + 1 < len(start) else len(order)
                idx = order[j0:j1]
                if lab is not None:
                    idx = idx[lab[idx] == component]
                    if not len(idx):
                        continue
                dlat = (self.node_lat[idx] - lat) * 111_320.0
                dlon = (self.node_lon[idx] - lon) * 111_320.0 * np.cos(np.radians(lat))
                d = np.hypot(dlat, dlon)
                m = int(np.argmin(d))
                if d[m] < best_d:
                    best_d, best = float(d[m]), int(idx[m])
        node = best if best_d <= radius_m else -1
        if component is None:
            return node
        return node, (best_d if node >= 0 else float("inf"))

    def routable_component(self) -> int:
        """The component a route can actually be computed in: the largest one."""
        _, _, sizes = self.components()
        return int(np.argmax(sizes))

    # -- routing ----------------------------------------------------------------
    def route(self, start_lat: float, start_lon: float,
              goal_lat: float, goal_lon: float,
              max_explore: int | None = None, snap_radius_m: float = 300.0) -> Route:
        s = self.nearest_node(start_lat, start_lon, snap_radius_m)
        g = self.nearest_node(goal_lat, goal_lon, snap_radius_m)
        if s < 0:
            raise RouteNotFound(f"no road within {snap_radius_m:.0f} m of the origin")
        if g < 0:
            raise RouteNotFound(f"no road within {snap_radius_m:.0f} m of the destination")

        ds = haversine_m(start_lat, start_lon, self.node_lat[s], self.node_lon[s])
        dg = haversine_m(goal_lat, goal_lon, self.node_lat[g], self.node_lon[g])
        resnapped = False
        if not self.same_component(s, g):
            # The nearest road is often a stub -- a driveway, a car-park aisle, a
            # short unconnected fragment at the edge of the extract. A trip that
            # starts in one is not unroutable; its start is just not on the
            # routable network yet. Re-snap onto the largest component and say so,
            # rather than reporting a road that exists as unreachable.
            comp = self.routable_component()
            _, lab, _ = self.components()
            r2 = max(snap_radius_m, 1000.0)
            if lab[s] != comp:
                s2, ds2 = self.nearest_node(start_lat, start_lon, r2, component=comp)
                if s2 >= 0:
                    s, ds, resnapped = s2, ds2, True
            if lab[g] != comp:
                g2, dg2 = self.nearest_node(goal_lat, goal_lon, r2, component=comp)
                if g2 >= 0:
                    g, dg, resnapped = g2, dg2, True
            if not self.same_component(s, g):
                raise RouteNotFound(
                    "origin and destination are in different connected components "
                    "of this extract, and neither could be re-snapped onto the "
                    "routable network")

        r = self.route_nodes(s, g, max_explore)
        r.start_snap_m, r.goal_snap_m, r.resnapped = float(ds), float(dg), resnapped
        return r

    def budget_for(self, s: int, g: int) -> int:
        """How many nodes A* may expand for this pair.

        Measured on the bundled extract, exact A* expands roughly 2,900 nodes
        per straight-line kilometre and at worst about 4,300. A fixed constant
        therefore either wastes time on short routes or silently fails long
        ones -- a 150 km route needs over half a million expansions. Scaling the
        budget with the distance actually being asked about makes "budget
        exhausted" mean what it says: the search is not converging, rather than
        the route merely being long.
        """
        km = haversine_m(self.node_lat[s], self.node_lon[s],
                         self.node_lat[g], self.node_lon[g]) / 1000.0
        return int(min(self.n_nodes, 50_000 + 6_000 * km))

    def route_nodes(self, s: int, g: int, max_explore: int | None = None) -> Route:
        """A* with a haversine heuristic, which is admissible on a road graph."""
        if max_explore is None:
            max_explore = self.budget_for(s, g)
        if s == g:
            return Route(np.array([s]), self.node_lat[[s]], self.node_lon[[s]],
                         np.zeros(1))
        glat, glon = float(self.node_lat[g]), float(self.node_lon[g])

        def h(n: int) -> float:
            return haversine_m(self.node_lat[n], self.node_lon[n], glat, glon)

        dist = {s: 0.0}
        prev: dict[int, tuple[int, int]] = {}
        seen: set[int] = set()
        pq = [(h(s), 0.0, s)]
        explored = 0
        while pq:
            _, d, n = heapq.heappop(pq)
            if n in seen:
                continue
            seen.add(n)
            explored += 1
            if n == g:
                return self._rebuild(s, g, prev, explored)
            if explored > max_explore:
                connected = ""
                try:
                    if not self.same_component(s, g):
                        connected = " (the two points are in different connected "\
                                    "components of this extract)"
                except Exception:                      # noqa: BLE001
                    pass
                raise RouteNotFound(
                    f"search budget of {max_explore:,} nodes exhausted{connected}")
            for e in range(self.indptr[n], self.indptr[n + 1]):
                m = int(self.indices[e])
                if m in seen:
                    continue
                nd = d + float(self.weight[e])
                if nd < dist.get(m, float("inf")):
                    dist[m] = nd
                    prev[m] = (n, int(e))
                    heapq.heappush(pq, (nd + h(m), nd, m))
        raise RouteNotFound("the destination is not reachable from the origin")

    def _rebuild(self, s: int, g: int, prev: dict, explored: int) -> Route:
        nodes, edges = [g], []
        while nodes[-1] != s:
            p, e = prev[nodes[-1]]
            nodes.append(p); edges.append(e)
        nodes.reverse(); edges.reverse()
        n = np.array(nodes, np.int64)
        lats, lons = self.node_lat[n], self.node_lon[n]
        step = np.array([haversine_m(lats[i], lons[i], lats[i + 1], lons[i + 1])
                         for i in range(len(n) - 1)])
        return Route(n, lats, lons, np.r_[0.0, np.cumsum(step)],
                     np.array(edges, np.int64), explored)

    # -- connectivity ---------------------------------------------------------
    def components(self):
        """Weakly connected components, cached.

        A corridor extract is not one connected road system: it is the roads
        near a set of driven routes, so two junctions picked at random are often
        genuinely unreachable from one another. Callers that want a route
        between arbitrary points need to know that, and a router that pretended
        otherwise would just burn its search budget.
        """
        if getattr(self, "_comp", None) is None:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import connected_components
            m = csr_matrix((np.ones(self.n_edges, np.int8), self.indices, self.indptr),
                           shape=(self.n_nodes, self.n_nodes))
            n, lab = connected_components(m, directed=True, connection="weak")
            self._comp = (n, lab, np.bincount(lab))
        return self._comp

    def component_summary(self) -> dict:
        n, lab, sizes = self.components()
        order = np.argsort(sizes)[::-1]
        return {"n_components": int(n),
                "largest_nodes": int(sizes[order[0]]),
                "largest_share_pct": float(100 * sizes[order[0]] / self.n_nodes),
                "top10_sizes": [int(x) for x in sizes[order[:10]]],
                "singletons": int((sizes == 1).sum())}

    def largest_component_nodes(self) -> np.ndarray:
        _, lab, sizes = self.components()
        return np.flatnonzero(lab == int(np.argmax(sizes)))

    def same_component(self, a: int, b: int) -> bool:
        _, lab, _ = self.components()
        return bool(lab[a] == lab[b])

    # -- persistence ---------------------------------------------------------
    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, node_lat=self.node_lat, node_lon=self.node_lon,
                            indptr=self.indptr, indices=self.indices,
                            weight=self.weight, edge_seg=self.edge_seg)
        return p

    @classmethod
    def load(cls, path) -> "RoadGraph":
        z = np.load(path)
        need = {"node_lat", "node_lon", "indptr", "indices", "weight", "edge_seg"}
        missing = need - set(z.files)
        if missing:
            raise ValueError(f"{path} is not a road graph; missing {sorted(missing)}")
        return cls(z["node_lat"], z["node_lon"], z["indptr"], z["indices"],
                   z["weight"], z["edge_seg"])
