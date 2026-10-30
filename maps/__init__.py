"""Offline map pipeline and map/navigation core.

Relationship to Organic Maps
----------------------------
Organic Maps renders and routes from ``.mwm`` files, which its ``generator_tool``
compiles from OpenStreetMap. ``.mwm`` is a private binary format read by the
app's own C++ code, so a Python pipeline cannot query it directly and there is
no value in pretending otherwise. This package therefore works from the same
upstream data -- OSM -- and :mod:`maps.organic_maps` resolves which Organic Maps
regions cover the dataset and where their ``.mwm`` files are published, so a
deployment that ships Organic Maps knows exactly which map files it needs.

Two halves, deliberately separated
----------------------------------
The **acquisition** modules (:mod:`maps.osm_source`, :mod:`maps.organic_maps`)
talk to the network. The **core** modules (:mod:`maps.region`, :mod:`maps.store`,
:mod:`maps.location`, :mod:`maps.graph`, :mod:`maps.matching`, :mod:`maps.trip`,
:mod:`maps.engine`, :mod:`maps.road_network`) never do.

Names are therefore resolved lazily. Importing them eagerly here would pull
``urllib`` -- and through it ``http.client`` and ``ssl`` -- into every process
that touches the map core, which would make "this core has no network client" a
claim that could not survive an import audit. It is checked by one in
``scripts/stage11_map_core.py``.
"""

from importlib import import_module

_LAZY = {
    # acquisition -- these do use the network
    "RouteExtent": "extents", "route_points": "extents",
    "tile_cover": "extents", "trip_extents": "extents",
    "OrganicMapsCatalogue": "organic_maps", "Region": "organic_maps",
    "regions_for_bbox": "organic_maps", "regions_for_points": "organic_maps",
    "OverpassClient": "osm_source", "DRIVABLE_CLASSES": "osm_source",
    # core -- these do not
    "RoadNetwork": "road_network", "MatchCandidate": "road_network",
    "build_network": "road_network", "GridIndex": "spatial_index",
    "Extent": "region", "RegionManifest": "region", "validate_region": "region",
    "MapStore": "store", "InstalledRegion": "store",
    "LocationFix": "location", "LocationEngine": "location",
    "FixSource": "location", "FixQuality": "location",
    "RoadGraph": "graph", "Route": "graph", "RouteNotFound": "graph",
    "MapMatcher": "matching", "MatcherConfig": "matching",
    "TripTrack": "trip", "RouteProgress": "trip",
    "OfflineMapEngine": "engine", "NoMapForPosition": "engine",
}

__all__ = sorted(_LAZY)


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'maps' has no attribute {name!r}")
    return getattr(import_module(f".{mod}", __name__), name)


def __dir__():
    return __all__
