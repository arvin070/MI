"""The offline map engine: the one object an application talks to.

Ties the store, the road network, the routing graph and the matcher together and
enforces the rules that matter when there is no network:

* nothing is fetched, ever -- this module imports no HTTP client;
* a position outside every installed region is a stated condition, not a crash;
* a corrupt or missing region degrades the engine, it does not take it down;
* routing is offered only where a routable region is actually loaded.

Regions are loaded lazily and kept, because a 1 M-segment network costs about a
third of a second to read and there is no reason to pay that twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from maps.region import GRAPH_NAME, ROADS_NAME, RegionError, validate_region
from maps.store import InstalledRegion, MapStore


class NoMapForPosition(RegionError):
    """The position is outside every installed region."""


class RoutingUnavailable(RegionError):
    """A route was asked for where no routable region is loaded."""


@dataclass
class LoadedRegion:
    info: InstalledRegion
    network: object = None
    graph: object = None
    errors: list = field(default_factory=list)

    @property
    def region_id(self) -> str:
        return self.info.region_id

    @property
    def routable(self) -> bool:
        return self.graph is not None


class OfflineMapEngine:
    """Offline map access over an installed region store."""

    def __init__(self, store: MapStore | str | Path, validate: bool = False):
        self.store = store if isinstance(store, MapStore) else MapStore(store, create=False)
        self._loaded: dict[str, LoadedRegion] = {}
        self._failed: dict[str, str] = {}
        self.validate_on_load = validate

    # -- availability --------------------------------------------------------
    def available_regions(self) -> list[InstalledRegion]:
        return self.store.list_regions()

    def status(self) -> dict:
        regions = self.available_regions()
        return {"store": str(self.store.root),
                "installed": [r.region_id for r in regions],
                "routable": [r.region_id for r in regions if r.routable],
                "loaded": sorted(self._loaded),
                "failed": dict(self._failed),
                "stale_staging": self.store.stale_staging(),
                "network_used": False}

    # -- loading --------------------------------------------------------------
    def load(self, region_id: str) -> LoadedRegion:
        """Load a region into memory. Raises only if it cannot be used at all."""
        if region_id in self._loaded:
            return self._loaded[region_id]
        info = self.store.get(region_id)
        if info is None:
            raise RegionError(f"region {region_id!r} is not installed")
        if self.validate_on_load:
            rep = validate_region(info.path, deep=True)
            if not rep["ok"]:
                self._failed[region_id] = "; ".join(rep["errors"])
                raise RegionError(f"region {region_id!r} failed validation: "
                                  f"{self._failed[region_id]}")
        from maps.road_network import RoadNetwork
        lr = LoadedRegion(info)
        try:
            lr.network = RoadNetwork.load(info.path / ROADS_NAME)
        except Exception as e:                       # noqa: BLE001 - any read failure
            self._failed[region_id] = f"roads: {e}"
            raise RegionError(f"region {region_id!r}: cannot read roads: {e}") from e
        gp = info.path / GRAPH_NAME
        if gp.exists():
            from maps.graph import RoadGraph
            try:
                lr.graph = RoadGraph.load(gp)
            except Exception as e:                   # noqa: BLE001
                # A bad graph costs routing, not the map. Record and carry on.
                lr.errors.append(f"graph unreadable, routing disabled: {e}")
        self._loaded[region_id] = lr
        return lr

    def unload(self, region_id: str) -> bool:
        return self._loaded.pop(region_id, None) is not None

    def region_for(self, lat: float, lon: float, margin_deg: float = 0.0) -> LoadedRegion:
        """The loaded region covering a point, loading it if necessary."""
        cands = self.store.regions_covering(lat, lon, margin_deg)
        if not cands:
            raise NoMapForPosition(
                f"({lat:.5f}, {lon:.5f}) is outside all "
                f"{len(self.available_regions())} installed region(s)")
        last = None
        for c in cands:
            try:
                return self.load(c.region_id)
            except RegionError as e:
                last = e
        raise RegionError(f"every region covering ({lat:.5f}, {lon:.5f}) failed "
                          f"to load: {last}")

    def covers(self, lat: float, lon: float, margin_deg: float = 0.0) -> bool:
        return bool(self.store.regions_covering(lat, lon, margin_deg))

    # -- queries ---------------------------------------------------------------
    def nearest_roads(self, lat: float, lon: float, radius_m: float = 60.0,
                      max_results: int = 5):
        return self.region_for(lat, lon).network.nearest(lat, lon, radius_m, max_results)

    def matcher(self, lat: float, lon: float, cfg=None):
        from maps.matching import MapMatcher
        return MapMatcher(self.region_for(lat, lon).network, cfg)

    def match(self, fixes, use_graph: bool = False, cfg=None):
        """Map-match a sequence. The raw fixes are carried through untouched."""
        first = next((f for f in fixes if f.is_valid), None)
        if first is None:
            from maps.matching import MatchResult
            return MatchResult()
        lr = self.region_for(first.latitude, first.longitude)
        from maps.matching import MapMatcher
        return MapMatcher(lr.network, cfg).match(
            fixes, graph=lr.graph if use_graph else None)

    # -- routing ----------------------------------------------------------------
    def route(self, start_lat: float, start_lon: float,
              goal_lat: float, goal_lon: float, **kw):
        lr = self.region_for(start_lat, start_lon)
        if lr.graph is None:
            raise RoutingUnavailable(
                f"region {lr.region_id!r} has no routing graph; "
                f"map queries and matching still work")
        if not lr.info.extent.contains(goal_lat, goal_lon):
            raise NoMapForPosition(
                f"destination ({goal_lat:.5f}, {goal_lon:.5f}) is outside "
                f"region {lr.region_id!r}")
        return lr.graph.route(start_lat, start_lon, goal_lat, goal_lon, **kw)

    def can_route(self, lat: float, lon: float) -> bool:
        try:
            return self.region_for(lat, lon).graph is not None
        except RegionError:
            return False
