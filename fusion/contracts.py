"""Stage 12 — the platform-independent position contract.

The fusion engine already produces everything downstream navigation needs, but
it produces it in the filter's own shape: a nested ``LocationFix``, a 2x2
covariance, and a single ``state`` that conflates two different questions --
*where did this estimate come from* and *how much should you trust it*.

Those are not the same question. A position can be sourced from dead reckoning
and still be trustworthy for a few seconds; a position can be sourced from a
GNSS-corrected filter and still be degraded. Collapsing them loses the
distinction exactly where a navigation layer needs it.

This module separates them and flattens the result into one struct an Android or
iOS layer can consume without importing numpy or knowing what a covariance is.
It computes no new estimate: every number here is read from the engine.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum

POSITION_CONTRACT_VERSION = "1.0.0"


class PositionSource(str, Enum):
    """Where the reported position physically came from."""

    GNSS = "GNSS"                      # receiver-dominated
    FUSED = "FUSED"                    # GNSS corrected by inertial propagation
    DEAD_RECKONING = "DEAD_RECKONING"  # inertial only; no recent GNSS
    NONE = "NONE"                      # no position at all

    @property
    def is_inertial_only(self) -> bool:
        return self is PositionSource.DEAD_RECKONING


class PositionQuality(str, Enum):
    """How far the estimate can be trusted. Mirrors the engine's own ladder."""

    GNSS = "GNSS"
    FUSED = "FUSED"
    DEAD_RECKONING = "DEAD_RECKONING"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"

    @property
    def is_usable(self) -> bool:
        return self is not PositionQuality.UNAVAILABLE

    @property
    def is_navigable(self) -> bool:
        """Good enough to drive turn-by-turn guidance from."""
        return self in (PositionQuality.GNSS, PositionQuality.FUSED,
                        PositionQuality.DEAD_RECKONING)


#: Source is a function of how recently GNSS was accepted; quality is a function
#: of how large the uncertainty has grown. The mapping is fixed so a platform
#: layer can rely on it.
_SOURCE_FOR_QUALITY = {
    PositionQuality.GNSS: PositionSource.GNSS,
    PositionQuality.FUSED: PositionSource.FUSED,
    PositionQuality.DEAD_RECKONING: PositionSource.DEAD_RECKONING,
    PositionQuality.DEGRADED: PositionSource.DEAD_RECKONING,
    PositionQuality.UNAVAILABLE: PositionSource.NONE,
}


@dataclass(frozen=True)
class Position:
    """One fused position, flat and platform-independent.

    ``position_accuracy`` is the 1-sigma horizontal standard deviation;
    ``uncertainty`` is the 95% containment radius. Both are reported because
    they answer different questions, and reporting only one invites a platform
    layer to guess the other.
    """

    timestamp: float
    latitude: float | None
    longitude: float | None
    altitude: float | None
    speed: float | None
    heading: float | None
    position_accuracy: float | None     # 1-sigma horizontal, metres
    heading_accuracy: float | None      # 1-sigma, degrees
    uncertainty: float | None           # 95% containment radius, metres
    source: PositionSource
    quality_state: PositionQuality
    map_match_state: str = "NO_MAP"
    gnss_age_s: float | None = None
    correction_m: float = 0.0
    velocity_accuracy: float | None = None
    reasons: tuple = ()

    @property
    def has_position(self) -> bool:
        return self.latitude is not None and self.longitude is not None

    @property
    def is_inertial_only(self) -> bool:
        return self.source.is_inertial_only

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source"] = self.source.value
        d["quality_state"] = self.quality_state.value
        d["reasons"] = list(self.reasons)
        return d


def to_position(out, map_match_state: str = "NO_MAP") -> Position:
    """Read a :class:`fusion.engine.FusionOutput` into the contract.

    Nothing is recomputed and nothing is filled in. Where the engine has no
    answer the field stays ``None`` -- a navigation layer must be able to tell
    "no heading" from "heading zero", and a default would destroy that.
    """
    quality = PositionQuality(out.state.value)
    source = _SOURCE_FOR_QUALITY[quality]
    fix = out.fix
    sigma = None
    if out.covariance_en is not None:
        # 1-sigma horizontal from the trace: the radius of the equivalent
        # circular error, not the larger semi-axis.
        sigma = math.sqrt(max(0.0, float(out.covariance_en[0][0]
                                         + out.covariance_en[1][1])) / 2.0)
    extra = (fix.extra or {}) if fix is not None else {}
    return Position(
        timestamp=float(out.timestamp),
        latitude=None if fix is None else float(fix.latitude),
        longitude=None if fix is None else float(fix.longitude),
        altitude=None if fix is None else fix.altitude_m,
        speed=None if fix is None else fix.speed_mps,
        heading=None if fix is None else fix.heading_deg,
        position_accuracy=sigma,
        heading_accuracy=out.heading_sigma_deg,
        uncertainty=out.radius95_m,
        source=source,
        quality_state=quality,
        map_match_state=map_match_state,
        gnss_age_s=out.gnss_age_s,
        correction_m=float(out.correction_m),
        velocity_accuracy=extra.get("velocity_sigma_mps"),
        reasons=tuple(out.reasons),
    )
