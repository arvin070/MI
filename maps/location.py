"""The location interface: one fix type, one engine, no assumptions about radios.

GNSS is a receiver, not a web service. It works in a tunnel-free sky with the
data connection switched off, in flight mode, and on a SIM-less handset. Nothing
in this module treats "offline" as "no position", and nothing here fetches
anything -- the engine consumes fixes a caller pushes in, whatever their origin.

``source`` records where a fix came from so that a fused position is never
mistaken for a measured one. Dead-reckoned and fused sources are declared here
so the Stage-12 fusion work has somewhere to put them, but this module never
invents a fix: if nothing is pushed, the engine reports unavailable.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum

EARTH_R = 6371008.8


class FixSource(str, Enum):
    """Provenance of a position. Never guessed, always carried."""

    GNSS = "gnss"                 # measured by the receiver
    NETWORK = "network"           # cell/wifi derived; needs connectivity
    DEAD_RECKONING = "dead_reckoning"   # IMU propagated, reserved for Stage 12
    FUSED = "fused"               # GNSS + DR, reserved for Stage 12
    MANUAL = "manual"             # user- or test-supplied
    UNKNOWN = "unknown"

    @property
    def is_measured(self) -> bool:
        return self in (FixSource.GNSS, FixSource.NETWORK)

    @property
    def requires_network(self) -> bool:
        return self is FixSource.NETWORK


class FixQuality(str, Enum):
    GOOD = "good"
    DEGRADED = "degraded"      # usable but weakly constrained
    STALE = "stale"            # was good, is now too old to trust
    INVALID = "invalid"        # fails a physical or structural check
    UNAVAILABLE = "unavailable"   # there is no fix at all


@dataclass(frozen=True)
class LocationFix:
    """One position report. Units are SI and stated; degrees for angles.

    ``accuracy_m`` is a horizontal 1-sigma radius. ``timestamp`` is seconds
    since the Unix epoch, UTC. Optional fields are ``None`` when the source did
    not provide them -- never zero, because zero is a legitimate speed and a
    legitimate heading, and conflating "north" with "unknown" is how heading
    bugs start.
    """

    latitude: float
    longitude: float
    timestamp: float
    altitude_m: float | None = None
    speed_mps: float | None = None
    heading_deg: float | None = None
    accuracy_m: float | None = None
    source: FixSource = FixSource.UNKNOWN
    extra: dict = field(default_factory=dict, compare=False)

    # -- validity -----------------------------------------------------------
    def problems(self) -> list[str]:
        """Everything structurally wrong with this fix. Empty means usable."""
        p = []
        for name, v in (("latitude", self.latitude), ("longitude", self.longitude),
                        ("timestamp", self.timestamp)):
            if v is None or not math.isfinite(v):
                p.append(f"{name} is not finite")
        if p:
            return p
        if not -90.0 <= self.latitude <= 90.0:
            p.append(f"latitude {self.latitude} out of range")
        if not -180.0 <= self.longitude <= 180.0:
            p.append(f"longitude {self.longitude} out of range")
        if self.timestamp <= 0:
            p.append("timestamp is not positive")
        # A receiver with no fix commonly reports exactly (0, 0). That is the
        # Gulf of Guinea, and it is never where the vehicle is.
        if abs(self.latitude) < 1e-9 and abs(self.longitude) < 1e-9:
            p.append("null-island fix (0, 0): receiver reported no position")
        for name, v, lo, hi in (("altitude_m", self.altitude_m, -500.0, 9000.0),
                                ("speed_mps", self.speed_mps, 0.0, 150.0),
                                ("accuracy_m", self.accuracy_m, 0.0, 1e6)):
            if v is not None and (not math.isfinite(v) or not lo <= v <= hi):
                p.append(f"{name} {v} out of range [{lo}, {hi}]")
        if self.heading_deg is not None:
            if not math.isfinite(self.heading_deg) or not 0.0 <= self.heading_deg < 360.0:
                p.append(f"heading_deg {self.heading_deg} out of range [0, 360)")
        return p

    @property
    def is_valid(self) -> bool:
        return not self.problems()

    def quality(self, now: float | None = None, max_age_s: float = 5.0,
                max_accuracy_m: float = 50.0) -> FixQuality:
        if not self.is_valid:
            return FixQuality.INVALID
        if now is not None and (now - self.timestamp) > max_age_s:
            return FixQuality.STALE
        if self.accuracy_m is not None and self.accuracy_m > max_accuracy_m:
            return FixQuality.DEGRADED
        return FixQuality.GOOD

    def age_s(self, now: float) -> float:
        return float(now - self.timestamp)

    def distance_to(self, other: "LocationFix") -> float:
        return haversine_m(self.latitude, self.longitude,
                           other.latitude, other.longitude)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source"] = self.source.value
        return d


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360.0


@dataclass
class LocationEngine:
    """Accepts fixes, reports the current position and how much to trust it.

    Keeps the last accepted fix and the last *measured* fix separately, so a
    later fusion stage cannot quietly overwrite the raw GNSS record with its own
    estimate. Rejected fixes are counted and the reason kept, never silently
    dropped.
    """

    max_age_s: float = 5.0
    max_accuracy_m: float = 50.0
    max_jump_mps: float = 90.0        # a fix implying faster than this is suspect

    last: LocationFix | None = field(default=None, init=False)
    last_measured: LocationFix | None = field(default=None, init=False)
    n_accepted: int = field(default=0, init=False)
    n_rejected: int = field(default=0, init=False)
    rejections: list = field(default_factory=list, init=False)

    def reset(self) -> None:
        self.last = self.last_measured = None
        self.n_accepted = self.n_rejected = 0
        self.rejections.clear()

    def push(self, fix: LocationFix) -> tuple[bool, list[str]]:
        """Offer a fix. Returns ``(accepted, reasons_for_rejection)``."""
        why = fix.problems()
        if not why and self.last is not None:
            dt = fix.timestamp - self.last.timestamp
            if dt < 0:
                why.append("timestamp goes backwards")
            elif dt > 0:
                v = fix.distance_to(self.last) / dt
                if v > self.max_jump_mps:
                    why.append(f"implied speed {v:.0f} m/s exceeds "
                               f"{self.max_jump_mps:.0f} m/s")
        if why:
            self.n_rejected += 1
            self.rejections.append({"timestamp": fix.timestamp,
                                    "source": fix.source.value, "reasons": why})
            del self.rejections[:-50]
            return False, why
        self.last = fix
        if fix.source.is_measured:
            self.last_measured = fix
        self.n_accepted += 1
        return True, []

    # -- current state -------------------------------------------------------
    def current(self, now: float | None = None) -> tuple[LocationFix | None, FixQuality]:
        if self.last is None:
            return None, FixQuality.UNAVAILABLE
        return self.last, self.last.quality(now, self.max_age_s, self.max_accuracy_m)

    def raw_gnss(self) -> LocationFix | None:
        """The last *measured* fix, untouched by any fusion or matching."""
        return self.last_measured

    def is_available(self, now: float | None = None) -> bool:
        _, q = self.current(now)
        return q in (FixQuality.GOOD, FixQuality.DEGRADED)

    def stats(self) -> dict:
        return {"accepted": self.n_accepted, "rejected": self.n_rejected,
                "has_fix": self.last is not None,
                "has_measured_fix": self.last_measured is not None,
                "recent_rejections": self.rejections[-5:]}
