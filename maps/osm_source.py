"""Fetching road geometry from OpenStreetMap via the Overpass API.

Design notes:

* **Drivable classes only.** ``service`` ways — driveways, car-park aisles,
  alleys — are more than half of every urban tile by count and a vehicle
  trajectory almost never needs them for matching, so they are excluded by
  default; the option is exposed because a parking-focused application would
  want them.
* **Tile caching.** Each tile is written to disk keyed by its bounding box and
  query version, so a rerun costs nothing and a failed run resumes where it
  stopped.  Overpass is a free shared service; re-downloading is rude and slow.
* **Backoff.** 429 and 504 are the normal way Overpass says "too fast" or "that
  query was too big", not errors to abort on.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .extents import BBox

__all__ = ["OverpassClient", "DRIVABLE_CLASSES", "ALL_ROAD_CLASSES"]

#: highway values a car can legally and usefully drive on
# Defined in maps.road_classes so the offline core can reach them without
# importing this module, which owns the network client.
from .road_classes import ALL_ROAD_CLASSES, DRIVABLE_CLASSES  # noqa: F401
#: highway values a car can legally and usefully drive on
DRIVABLE_CLASSES = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "unclassified", "residential", "living_street", "road",
    "motorway_link", "trunk_link", "primary_link", "secondary_link",
    "tertiary_link",
]
ALL_ROAD_CLASSES = DRIVABLE_CLASSES + ["service", "track"]

_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]


@dataclass
class OverpassClient:
    cache_dir: Path = Path("datasets/maps/osm_cache")
    endpoints: list[str] = field(default_factory=lambda: list(_ENDPOINTS))
    timeout_s: int = 180
    pause_s: float = 2.0
    max_retries: int = 4
    user_agent: str = ("iovnbd-dead-reckoning/1.0 "
                       "(offline map pipeline; contact via repository)")
    query_version: str = "v2-drivable"

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_call = 0.0

    # -- cache ------------------------------------------------------------
    def _key(self, bbox: BBox, classes: list[str]) -> str:
        h = hashlib.sha1(
            f"{self.query_version}|{bbox.as_overpass()}|{','.join(sorted(classes))}"
            .encode()).hexdigest()[:16]
        return f"tile_{h}.json.gz"

    def cached_path(self, bbox: BBox, classes: list[str]) -> Path:
        return self.cache_dir / self._key(bbox, classes)

    # -- query ------------------------------------------------------------
    @staticmethod
    def build_query(bbox: BBox, classes: list[str], timeout_s: int) -> str:
        pat = "|".join(sorted(classes))
        return (f"[out:json][timeout:{timeout_s}];"
                f'way["highway"~"^({pat})$"]({bbox.as_overpass()});'
                f"out geom tags;")

    def _throttle(self) -> None:
        wait = self.pause_s - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def fetch_tile(self, bbox: BBox, classes: list[str] | None = None,
                   force: bool = False) -> dict:
        """Road ways inside ``bbox``, from cache when available."""
        classes = classes or DRIVABLE_CLASSES
        path = self.cached_path(bbox, classes)
        if path.exists() and not force:
            with gzip.open(path, "rt") as f:
                return json.load(f)

        query = self.build_query(bbox, classes, self.timeout_s)
        body = urllib.parse.urlencode({"data": query}).encode()
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            endpoint = self.endpoints[attempt % len(self.endpoints)]
            self._throttle()
            req = urllib.request.Request(
                endpoint, data=body,
                headers={"User-Agent": self.user_agent,
                         "Content-Type": "application/x-www-form-urlencoded"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s + 30) as r:
                    payload = json.loads(r.read().decode("utf-8", "replace"))
                with gzip.open(path, "wt") as f:
                    json.dump(payload, f)
                return payload
            except urllib.error.HTTPError as exc:
                last_err = exc
                # 429 = rate limited, 504 = query too heavy: both are "wait"
                sleep = min(60.0, self.pause_s * (2 ** attempt) * (5 if exc.code == 429 else 2))
                time.sleep(sleep)
            except Exception as exc:
                last_err = exc
                time.sleep(min(30.0, self.pause_s * (2 ** attempt)))
        raise RuntimeError(f"Overpass failed for {bbox.as_overpass()}: {last_err}")

    def fetch_tiles(self, boxes: list[BBox], classes: list[str] | None = None,
                    progress: bool = True) -> list[dict]:
        out = []
        for i, b in enumerate(boxes, 1):
            hit = self.cached_path(b, classes or DRIVABLE_CLASSES).exists()
            payload = self.fetch_tile(b, classes)
            out.append(payload)
            if progress:
                print(f"  tile {i:3d}/{len(boxes)} {b.as_overpass()} "
                      f"ways={len(payload.get('elements', [])):6d} "
                      f"{'(cached)' if hit else '(fetched)'}", flush=True)
        return out
