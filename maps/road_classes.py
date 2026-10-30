"""OSM highway classes, shared by the acquisition and core halves.

This exists so that :mod:`maps.road_network` -- which is on the offline core
path -- does not have to import :mod:`maps.osm_source` to reach a list of
strings. That single import pulled ``urllib``, and through it ``http.client``
and ``ssl``, into every process that touched the map core, which made "the core
holds no network client" false. Constants belong somewhere neutral.
"""

from __future__ import annotations

#: Road classes a car can actually drive on, in rough descending importance.
DRIVABLE_CLASSES = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "unclassified", "residential", "living_street", "road",
    "motorway_link", "trunk_link", "primary_link", "secondary_link",
    "tertiary_link",
]

#: Plus the classes that exist but are not useful for matching a road vehicle.
ALL_ROAD_CLASSES = DRIVABLE_CLASSES + ["service", "track"]
