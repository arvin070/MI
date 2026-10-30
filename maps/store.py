"""The offline map store: install, validate, version, update, and delete regions.

Everything here is local filesystem work. There is no network client in this
module and none is imported; acquiring bytes is the caller's business, and
:meth:`MapStore.install` takes a directory that already exists on disk. That
split is deliberate -- it is what lets the whole map core run with networking
disabled and still be honest about it.

Layout::

    <root>/
        index.json          what is installed, for a fast listing
        regions/<id>/       an OMR package (see maps.region)
        .staging/<id>/      an install in progress; never loaded
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from maps.region import (MANIFEST_NAME, RegionCorrupt, RegionError,
                         RegionIncomplete, RegionManifest, free_bytes,
                         validate_region)

INDEX_NAME = "index.json"
REGIONS_DIR = "regions"
STAGING_DIR = ".staging"


class StorageError(RegionError):
    """The filesystem would not cooperate: no space, no permission, read-only."""


@dataclass
class InstalledRegion:
    region_id: str
    version: str
    path: Path
    manifest: RegionManifest

    @property
    def extent(self):
        return self.manifest.extent

    @property
    def routable(self) -> bool:
        return bool(self.manifest.routable)

    def to_dict(self) -> dict:
        return dict(region_id=self.region_id, version=self.version,
                    path=str(self.path), routable=self.routable,
                    extent=self.extent.to_dict(),
                    bytes=sum(f["bytes"] for f in self.manifest.files.values()),
                    stats=self.manifest.stats)


class MapStore:
    """Local storage for offline map regions."""

    def __init__(self, root, create: bool = True):
        self.root = Path(root)
        self.regions_dir = self.root / REGIONS_DIR
        self.staging_dir = self.root / STAGING_DIR
        if create:
            try:
                self.regions_dir.mkdir(parents=True, exist_ok=True)
                self.staging_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise StorageError(f"cannot create map store at {self.root}: {e}") from e

    # -- discovery ---------------------------------------------------------
    def list_regions(self, deep: bool = False) -> list[InstalledRegion]:
        """Every readable region. Unreadable ones are skipped, not raised on.

        A store with one corrupt region is still a usable store; callers who
        need to know about the bad one call :meth:`validate_all`.
        """
        out = []
        if not self.regions_dir.is_dir():
            return out
        for d in sorted(self.regions_dir.iterdir()):
            if not d.is_dir() or d.name.endswith(".part"):
                continue
            try:
                m = RegionManifest.read(d)
            except RegionError:
                continue
            if deep and not validate_region(d, deep=True)["ok"]:
                continue
            out.append(InstalledRegion(m.region_id, m.version, d, m))
        return out

    def get(self, region_id: str) -> InstalledRegion | None:
        for r in self.list_regions():
            if r.region_id == region_id:
                return r
        return None

    def has(self, region_id: str) -> bool:
        return self.get(region_id) is not None

    def regions_covering(self, lat: float, lon: float,
                         margin_deg: float = 0.0) -> list[InstalledRegion]:
        """Installed regions whose extent contains a point. Empty is a valid answer."""
        return [r for r in self.list_regions()
                if r.extent.contains(lat, lon, margin_deg)]

    # -- validation ---------------------------------------------------------
    def validate_all(self, deep: bool = True) -> dict:
        reports, bad = [], []
        for d in sorted(self.regions_dir.iterdir()) if self.regions_dir.is_dir() else []:
            if not d.is_dir():
                continue
            r = validate_region(d, deep=deep)
            reports.append(r)
            if not r["ok"]:
                bad.append(d.name)
        return {"root": str(self.root), "n_regions": len(reports),
                "ok": not bad, "invalid": bad, "reports": reports,
                "stale_staging": self.stale_staging()}

    def stale_staging(self) -> list[str]:
        """Interrupted installs. Their presence is the evidence of a failure."""
        if not self.staging_dir.is_dir():
            return []
        return sorted(p.name for p in self.staging_dir.iterdir())

    def clean_staging(self) -> int:
        n = 0
        for p in (self.staging_dir.iterdir() if self.staging_dir.is_dir() else []):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            n += 1
        return n

    # -- lifecycle -----------------------------------------------------------
    def install(self, source_dir, region_id: str | None = None,
                overwrite: bool = False, verify: bool = True) -> InstalledRegion:
        """Move a prepared OMR package into the store, atomically.

        The package is validated *in staging*, before anything appears under
        ``regions/``. A region that fails validation is never installed, so a
        truncated download cannot become a loadable map.
        """
        src = Path(source_dir)
        if not src.is_dir():
            raise RegionIncomplete(f"{src} is not a directory")
        m = RegionManifest.read(src)            # raises on corrupt/incomplete
        rid = region_id or m.region_id
        dest = self.regions_dir / rid
        if dest.exists() and not overwrite:
            raise RegionError(f"region {rid!r} is already installed; "
                              f"pass overwrite=True to replace it")

        need = sum(f["bytes"] for f in m.files.values())
        have = free_bytes(self.root)
        if have and need > have:
            raise StorageError(f"region {rid!r} needs {need/1e6:.0f} MB, "
                               f"{have/1e6:.0f} MB free")

        stage = self.staging_dir / rid
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        try:
            shutil.copytree(src, stage)
        except OSError as e:
            shutil.rmtree(stage, ignore_errors=True)
            raise StorageError(f"cannot stage region {rid!r}: {e}") from e

        if verify:
            rep = validate_region(stage, deep=True)
            if not rep["ok"]:
                shutil.rmtree(stage, ignore_errors=True)
                raise RegionCorrupt(f"region {rid!r} failed validation: "
                                    f"{'; '.join(rep['errors'])}")
        try:
            if dest.exists():
                trash = self.staging_dir / f"{rid}.old"
                shutil.rmtree(trash, ignore_errors=True)
                os.replace(dest, trash)
                shutil.rmtree(trash, ignore_errors=True)
            os.replace(stage, dest)
        except OSError as e:
            shutil.rmtree(stage, ignore_errors=True)
            raise StorageError(f"cannot install region {rid!r}: {e}") from e

        m2 = RegionManifest.read(dest)
        self._reindex()
        return InstalledRegion(m2.region_id, m2.version, dest, m2)

    def remove(self, region_id: str, missing_ok: bool = False) -> bool:
        dest = self.regions_dir / region_id
        if not dest.exists():
            if missing_ok:
                return False
            raise RegionError(f"region {region_id!r} is not installed")
        try:
            shutil.rmtree(dest)
        except OSError as e:
            raise StorageError(f"cannot delete region {region_id!r}: {e}") from e
        self._reindex()
        return True

    def needs_update(self, region_id: str, available_version: str) -> bool:
        """Version comparison is string equality, deliberately.

        Map versions are extract dates, not semantic versions; ordering them is
        a guess this layer should not make. "Different from what is installed"
        is the honest question, and the caller decides what to do about it.
        """
        r = self.get(region_id)
        return r is None or r.version != available_version

    # -- index ---------------------------------------------------------------
    def _reindex(self) -> Path:
        idx = {"updated_utc": datetime.now(timezone.utc).isoformat(),
               "root": str(self.root),
               "regions": [r.to_dict() for r in self.list_regions()]}
        p = self.root / INDEX_NAME
        try:
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(idx, indent=2) + "\n")
            os.replace(tmp, p)
        except OSError as e:
            raise StorageError(f"cannot write {p}: {e}") from e
        return p

    def summary(self) -> dict:
        rs = self.list_regions()
        return {"root": str(self.root), "n_regions": len(rs),
                "routable": [r.region_id for r in rs if r.routable],
                "total_bytes": sum(sum(f["bytes"] for f in r.manifest.files.values())
                                   for r in rs),
                "free_bytes": free_bytes(self.root),
                "stale_staging": self.stale_staging(),
                "regions": [r.to_dict() for r in rs]}
