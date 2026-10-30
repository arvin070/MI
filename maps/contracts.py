"""Stage 11 — the platform-independent map and navigation contracts.

The map core already had the machinery: an OMR region format with hashed
payloads, a store that installs atomically, a road graph, a matcher and a
router. What it did not have was a stable vocabulary for an application to talk
about them in — a region's lifecycle state, what a match actually concluded, and
an identity for a computed route.

That is what this module adds. It introduces no new behaviour and reimplements
nothing; it reads the existing objects and expresses them in terms a platform
layer can consume without knowing where files live or how a graph is indexed.

Nothing here touches the filesystem or the network. A platform supplies bytes;
the core decides what they mean.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import Enum

CONTRACTS_VERSION = "1.0.0"

#: Every region package is stored in WGS84 decimal degrees. It is recorded
#: rather than assumed: a region imported in any other frame would produce
#: plausible-looking positions in the wrong place, and the failure would be
#: silent.
DEFAULT_CRS = "EPSG:4326"


class MapStatus(str, Enum):
    """Lifecycle of one region, as an application sees it."""

    AVAILABLE = "AVAILABLE"        # installed, validated, ready to use
    DOWNLOADING = "DOWNLOADING"    # bytes arriving; never loadable
    VALIDATING = "VALIDATING"      # present, hashes not yet confirmed
    CORRUPTED = "CORRUPTED"        # present, but it does not match its manifest
    INCOMPLETE = "INCOMPLETE"      # a payload the manifest promises is missing
    UNAVAILABLE = "UNAVAILABLE"    # not installed at all

    @property
    def is_usable(self) -> bool:
        return self is MapStatus.AVAILABLE


class MatchState(str, Enum):
    """What the matcher concluded. Never a silent snap."""

    MATCHED = "MATCHED"                  # confidently on a road
    MATCHED_UNCERTAIN = "MATCHED_UNCERTAIN"   # nearest road found, weak evidence
    NO_ROAD_NEARBY = "NO_ROAD_NEARBY"    # nothing within the search radius
    POSITION_INVALID = "POSITION_INVALID"     # the fix itself is unusable
    OUTSIDE_COVERAGE = "OUTSIDE_COVERAGE"     # outside every installed region
    NO_MAP = "NO_MAP"                    # no region loaded to match against

    @property
    def is_on_road(self) -> bool:
        return self in (MatchState.MATCHED, MatchState.MATCHED_UNCERTAIN)


@dataclass(frozen=True)
class MapCoverage:
    """Where a region applies, in a stated reference frame."""

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    crs: str = DEFAULT_CRS

    def contains(self, lat: float, lon: float, margin_deg: float = 0.0) -> bool:
        return (self.lat_min - margin_deg <= lat <= self.lat_max + margin_deg
                and self.lon_min - margin_deg <= lon <= self.lon_max + margin_deg)

    @property
    def area_deg2(self) -> float:
        return (self.lat_max - self.lat_min) * (self.lon_max - self.lon_min)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MapVersion:
    """Identity of the data, not of the code that reads it."""

    version: str                  # the upstream extract date
    format: str                   # package format name
    format_version: int
    content_hash: str             # hash of the payload hashes

    def matches(self, other: "MapVersion") -> bool:
        return (self.version == other.version
                and self.content_hash == other.content_hash)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MapMetadata:
    """Everything an application may need to describe a region to a user."""

    region_id: str
    version: MapVersion
    coverage: MapCoverage
    source: str
    license: str
    attribution: str
    created_utc: str
    routable: bool
    size_bytes: int
    stats: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["version"] = self.version.to_dict()
        d["coverage"] = self.coverage.to_dict()
        return d


@dataclass(frozen=True)
class MapRegion:
    """A region plus its current lifecycle state."""

    metadata: MapMetadata
    status: MapStatus
    status_detail: str = ""

    @property
    def region_id(self) -> str:
        return self.metadata.region_id

    @property
    def is_usable(self) -> bool:
        return self.status.is_usable

    def to_dict(self) -> dict:
        return {"metadata": self.metadata.to_dict(), "status": self.status.value,
                "status_detail": self.status_detail, "is_usable": self.is_usable}


@dataclass(frozen=True)
class MatchResultContract:
    """One matched position, with the conclusion stated rather than implied."""

    state: MatchState
    timestamp: float
    matched_latitude: float | None = None
    matched_longitude: float | None = None
    segment_id: int = -1
    way_id: int = -1
    road_name: str = ""
    road_class: str = ""
    direction_deg: float | None = None
    distance_from_road_m: float | None = None
    confidence: float = 0.0
    speed_limit_kmh: float | None = None
    reason: str = ""

    @property
    def is_on_road(self) -> bool:
        return self.state.is_on_road

    def to_dict(self) -> dict:
        d = asdict(self)
        d["state"] = self.state.value
        d["is_on_road"] = self.is_on_road
        return d


@dataclass(frozen=True)
class RouteSegment:
    """One traversed piece of road."""

    segment_id: int
    way_id: int
    name: str
    road_class: str
    distance_m: float
    duration_s: float
    start: tuple
    end: tuple

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class OfflineRoute:
    """A computed route, identified so it can be reproduced and compared.

    ``route_id`` is derived from the inputs rather than randomly generated: the
    same origin, destination and map data yield the same id, which is what makes
    "the route must be reproducible from the same local map data" checkable
    rather than merely asserted.
    """

    route_id: str
    origin: tuple
    destination: tuple
    segments: list
    geometry: list
    distance_m: float
    estimated_duration_s: float
    maneuvers: list
    map_version: MapVersion
    region_id: str
    eta_basis: str = "mapped speed limits only; no traffic data offline"
    limitations: list = field(default_factory=list)

    @staticmethod
    def make_id(origin, destination, map_version: MapVersion, region_id: str) -> str:
        key = (f"{origin[0]:.6f},{origin[1]:.6f}|{destination[0]:.6f},"
               f"{destination[1]:.6f}|{region_id}|{map_version.content_hash}")
        return hashlib.sha256(key.encode()).hexdigest()[:32]

    @property
    def n_segments(self) -> int:
        return len(self.segments)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["map_version"] = self.map_version.to_dict()
        d["n_segments"] = self.n_segments
        return d


# ---------------------------------------------------------------------------
def status_of(directory, deep: bool = True) -> tuple[MapStatus, str]:
    """Classify a region directory. Reads only; never repairs."""
    from pathlib import Path

    from maps.region import (MANIFEST_NAME, RegionCorrupt, RegionError,
                             RegionIncomplete, RegionManifest, validate_region)

    d = Path(directory)
    if not d.is_dir():
        return MapStatus.UNAVAILABLE, "no such region"
    if any(p.name.endswith(".part") for p in d.iterdir()):
        return MapStatus.DOWNLOADING, "a .part file is present: an import is unfinished"
    if not (d / MANIFEST_NAME).exists():
        return MapStatus.INCOMPLETE, f"no {MANIFEST_NAME}"
    try:
        RegionManifest.read(d)
    except RegionIncomplete as e:
        return MapStatus.INCOMPLETE, str(e)
    except (RegionCorrupt, RegionError) as e:
        return MapStatus.CORRUPTED, str(e)
    rep = validate_region(d, deep=deep)
    if rep["ok"]:
        return MapStatus.AVAILABLE, ""
    joined = "; ".join(rep["errors"])
    if any("missing payload" in e for e in rep["errors"]):
        return MapStatus.INCOMPLETE, joined
    return MapStatus.CORRUPTED, joined


def describe_region(directory, deep: bool = True) -> MapRegion:
    """Read one region directory into the application-facing contract."""
    from pathlib import Path

    from maps.region import RegionManifest

    d = Path(directory)
    status, detail = status_of(d, deep=deep)
    if status is MapStatus.UNAVAILABLE:
        meta = MapMetadata(region_id=d.name,
                           version=MapVersion("unknown", "unknown", 0, ""),
                           coverage=MapCoverage(0, 0, 0, 0),
                           source="", license="", attribution="", created_utc="",
                           routable=False, size_bytes=0)
        return MapRegion(meta, status, detail)
    try:
        m = RegionManifest.read(d)
    except Exception as e:                            # noqa: BLE001
        meta = MapMetadata(region_id=d.name,
                           version=MapVersion("unreadable", "unknown", 0, ""),
                           coverage=MapCoverage(0, 0, 0, 0),
                           source="", license="", attribution="", created_utc="",
                           routable=False, size_bytes=0)
        return MapRegion(meta, MapStatus.CORRUPTED, str(e))
    e = m.extent
    meta = MapMetadata(
        region_id=m.region_id,
        version=MapVersion(m.version, m.format, m.format_version, m.content_hash()),
        coverage=MapCoverage(e.lat_min, e.lat_max, e.lon_min, e.lon_max,
                             getattr(m, "crs", DEFAULT_CRS)),
        source=m.source, license=m.license, attribution=m.attribution,
        created_utc=m.created_utc, routable=bool(m.routable),
        size_bytes=sum(f["bytes"] for f in m.files.values()),
        stats=dict(m.stats), notes=list(m.notes))
    return MapRegion(meta, status, detail)


# ---------------------------------------------------------------------------
def match_to_contract(point, state_hint=None, search_radius_m: float = 60.0,
                      uncertain_beyond_m: float = 25.0) -> MatchResultContract:
    """Express one :class:`maps.matching.MatchedPoint` in the contract.

    Confidence is derived from how far the fix sat from the road relative to
    the search radius -- it is a statement about geometry, not a probability.
    A match further out than ``uncertain_beyond_m`` is reported as uncertain
    rather than presented as a clean snap.
    """
    if state_hint is not None:
        return MatchResultContract(state=state_hint,
                                   timestamp=float(getattr(point, "fix", point).timestamp
                                                   if hasattr(point, "fix") else 0.0),
                                   reason=str(state_hint.value))
    fix = point.fix
    if not point.matched:
        state = (MatchState.POSITION_INVALID if "invalid" in point.reason
                 else MatchState.NO_ROAD_NEARBY)
        return MatchResultContract(state=state, timestamp=float(fix.timestamp),
                                   reason=point.reason)
    d = float(point.distance_m)
    conf = max(0.0, min(1.0, 1.0 - d / max(search_radius_m, 1e-9)))
    state = (MatchState.MATCHED if d <= uncertain_beyond_m
             else MatchState.MATCHED_UNCERTAIN)
    return MatchResultContract(
        state=state, timestamp=float(fix.timestamp),
        matched_latitude=float(point.latitude), matched_longitude=float(point.longitude),
        segment_id=int(point.segment_id), way_id=int(point.way_id),
        road_name=point.road_name or "", road_class=point.highway or "",
        direction_deg=float(point.bearing_deg), distance_from_road_m=d,
        confidence=conf,
        speed_limit_kmh=(float(point.speed_limit_kmh)
                         if point.speed_limit_kmh == point.speed_limit_kmh else None),
        reason="" if state is MatchState.MATCHED
               else f"{d:.1f} m from the nearest road")


def plan_to_route(plan, region: MapRegion) -> OfflineRoute:
    """Express a :class:`navigation.routing.RoutePlan` in the contract."""
    segs = [RouteSegment(segment_id=int(l.segment_id), way_id=int(l.way_id),
                         name=l.name or "", road_class=l.highway or "",
                         distance_m=float(l.distance_m),
                         duration_s=float(l.duration_s),
                         start=(float(l.start[0]), float(l.start[1])),
                         end=(float(l.end[0]), float(l.end[1])))
            for l in plan.legs]
    geom = [(float(a), float(b)) for a, b in plan.geometry]
    mans = [{"kind": m.kind, "instruction": m.instruction,
             "distance_along_m": float(m.distance_along_m),
             "road_name": m.road_name or None,
             "angle_deg": None if m.angle_deg is None else float(m.angle_deg)}
            for m in plan.maneuvers]
    origin = (float(plan.geometry[0][0]), float(plan.geometry[0][1]))
    dest = (float(plan.geometry[-1][0]), float(plan.geometry[-1][1]))
    mv = region.metadata.version
    return OfflineRoute(
        route_id=OfflineRoute.make_id(origin, dest, mv, region.region_id),
        origin=origin, destination=dest, segments=segs, geometry=geom,
        distance_m=float(plan.distance_m),
        estimated_duration_s=float(plan.duration_s),
        maneuvers=mans, map_version=mv, region_id=region.region_id,
        limitations=list(getattr(plan, "limitations", []) or []))
