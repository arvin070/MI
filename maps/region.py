"""OMR v1 -- the offline map region package format.

A region is a directory, not an opaque blob:

    <region_id>/
        region.json    manifest: identity, version, extent, provenance, file hashes
        roads.npz      road geometry + spatial index (maps.road_network.RoadNetwork)
        graph.npz      routing topology (maps.graph.RoadGraph), optional

Everything is open and self-describing, so a region can be validated without the
code that produced it, and a corrupt or half-written one is detectable rather
than silently loadable. Every payload file is hashed into the manifest and the
manifest records its own hash of the hashes, so tampering with a file *and* its
manifest entry still fails the check.

Source data is OpenStreetMap under ODbL. No proprietary tile service is
involved, and nothing here fetches from one.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

OMR_FORMAT = "OMR"
OMR_VERSION = 1
MANIFEST_NAME = "region.json"
ROADS_NAME = "roads.npz"
GRAPH_NAME = "graph.npz"

#: Attribution is a licence condition, not decoration: ODbL requires it to
#: travel with the data, so it lives in the manifest of every region.
OSM_LICENSE = "ODbL 1.0"
OSM_ATTRIBUTION = "© OpenStreetMap contributors"


class RegionError(RuntimeError):
    """Any failure to read, validate, or install a region."""


class RegionCorrupt(RegionError):
    """The package is present but does not match its own manifest."""


class RegionIncomplete(RegionError):
    """The package is missing files the manifest promises."""


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


@dataclass(frozen=True)
class Extent:
    """Geographic bounds, in degrees."""

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    def __post_init__(self):
        if not (-90 <= self.lat_min <= self.lat_max <= 90):
            raise RegionError(f"bad latitude bounds {self.lat_min}..{self.lat_max}")
        if not (-180 <= self.lon_min <= self.lon_max <= 180):
            raise RegionError(f"bad longitude bounds {self.lon_min}..{self.lon_max}")

    def contains(self, lat: float, lon: float, margin_deg: float = 0.0) -> bool:
        return (self.lat_min - margin_deg <= lat <= self.lat_max + margin_deg
                and self.lon_min - margin_deg <= lon <= self.lon_max + margin_deg)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Extent":
        return cls(float(d["lat_min"]), float(d["lat_max"]),
                   float(d["lon_min"]), float(d["lon_max"]))


@dataclass
class RegionManifest:
    """What a region claims to be. Checked against what it actually is."""

    region_id: str
    version: str                      # data version, e.g. an OSM extract date
    extent: Extent
    format: str = OMR_FORMAT
    format_version: int = OMR_VERSION
    #: Coordinate reference frame of every coordinate in the package. Recorded
    #: rather than assumed: a region in another frame would place the vehicle
    #: plausibly but wrongly, and nothing downstream would notice.
    crs: str = "EPSG:4326"
    source: str = "openstreetmap"
    license: str = OSM_LICENSE
    attribution: str = OSM_ATTRIBUTION
    created_utc: str = ""
    routable: bool = False            # a graph.npz is present and usable
    files: dict = field(default_factory=dict)     # name -> {sha256, bytes}
    stats: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def __post_init__(self):
        if not self.created_utc:
            self.created_utc = datetime.now(timezone.utc).isoformat()
        if isinstance(self.extent, dict):
            self.extent = Extent.from_dict(self.extent)

    # -- the manifest's own fingerprint -----------------------------------
    def content_hash(self) -> str:
        """Hash of the file hashes. Changing a payload *and* its entry is caught."""
        h = hashlib.sha256()
        for name in sorted(self.files):
            h.update(name.encode())
            h.update(self.files[name]["sha256"].encode())
        h.update(f"{self.region_id}|{self.version}|{self.format_version}".encode())
        return h.hexdigest()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["extent"] = self.extent.to_dict()
        d["content_hash"] = self.content_hash()
        return d

    def write(self, directory) -> Path:
        p = Path(directory) / MANIFEST_NAME
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return p

    @classmethod
    def read(cls, directory) -> "RegionManifest":
        p = Path(directory) / MANIFEST_NAME
        if not p.exists():
            raise RegionIncomplete(f"no {MANIFEST_NAME} in {directory}")
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise RegionCorrupt(f"{p} is not valid JSON: {e}") from e
        claimed = d.pop("content_hash", None)
        for k in ("region_id", "version", "extent", "files"):
            if k not in d:
                raise RegionCorrupt(f"{p} is missing '{k}'")
        m = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if claimed is not None and claimed != m.content_hash():
            raise RegionCorrupt(f"{p} content_hash does not match its own file list")
        if m.format != OMR_FORMAT:
            raise RegionError(f"{p} is format {m.format!r}, expected {OMR_FORMAT!r}")
        if m.format_version > OMR_VERSION:
            raise RegionError(f"{p} is format v{m.format_version}; this build reads "
                              f"up to v{OMR_VERSION}")
        return m


def validate_region(directory, deep: bool = True) -> dict:
    """Check a region against its manifest.

    ``deep`` re-hashes every payload file. That costs a second per hundred MB
    and is the only way to catch bit-rot or a truncated copy, so it is the
    default; ``deep=False`` checks presence and size only, for a fast sweep.
    """
    d = Path(directory)
    report = {"region": d.name, "path": str(d), "deep": deep,
              "ok": False, "errors": [], "checked": []}
    if not d.is_dir():
        report["errors"].append("not a directory")
        return report
    try:
        m = RegionManifest.read(d)
    except RegionError as e:
        report["errors"].append(str(e))
        return report
    report["region"] = m.region_id
    report["version"] = m.version
    report["routable"] = m.routable
    for name, meta in sorted(m.files.items()):
        f = d / name
        if not f.exists():
            report["errors"].append(f"missing payload {name}")
            continue
        size = f.stat().st_size
        if size != meta.get("bytes"):
            report["errors"].append(
                f"{name}: {size} bytes on disk, manifest says {meta.get('bytes')}")
            continue
        if deep:
            got = sha256_file(f)
            if got != meta["sha256"]:
                report["errors"].append(
                    f"{name}: sha256 {got[:12]}… != manifest {meta['sha256'][:12]}…")
                continue
        report["checked"].append(name)
    stray = {p.name for p in d.iterdir()} - set(m.files) - {MANIFEST_NAME}
    if stray:
        # Not fatal: an unexpected file cannot corrupt a hashed payload. But a
        # leftover .part is exactly what a failed install looks like, so say so.
        report["unexpected_files"] = sorted(stray)
        if any(s.endswith(".part") for s in stray):
            report["errors"].append("leftover .part file: a previous install "
                                    "did not finish")
    report["ok"] = not report["errors"]
    report["content_hash"] = m.content_hash()
    return report


def write_region(directory, region_id: str, version: str, extent: Extent,
                 payloads: dict, stats: dict | None = None,
                 routable: bool = False, notes: list | None = None) -> RegionManifest:
    """Assemble a region package atomically.

    Files are written to a sibling ``.part`` directory and moved into place only
    once every hash is recorded, so an interrupted build never leaves something
    that looks installed.
    """
    dest = Path(directory)
    stage = dest.with_name(dest.name + ".part")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        files = {}
        for name, src in payloads.items():
            src = Path(src)
            if not src.exists():
                raise RegionIncomplete(f"payload {name} missing at {src}")
            shutil.copy2(src, stage / name)
            files[name] = {"sha256": sha256_file(stage / name),
                           "bytes": (stage / name).stat().st_size}
        m = RegionManifest(region_id=region_id, version=version, extent=extent,
                           files=files, stats=stats or {}, routable=routable,
                           notes=notes or [])
        m.write(stage)
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(stage, dest)
        return m
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def free_bytes(path) -> int:
    """Space available where a region would land. Zero if the path is unusable."""
    try:
        p = Path(path)
        while not p.exists() and p != p.parent:
            p = p.parent
        return shutil.disk_usage(p).free
    except OSError:
        return 0
