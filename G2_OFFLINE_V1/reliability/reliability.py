"""Stage 8 — the reliability layer around frozen G2_OFFLINE_V1.

Decides whether each prediction may be consumed by navigation. It never alters
the prediction: it only labels it, and every label carries the reasons behind it.

Composition, not replacement. :class:`deploy.gate.ReliabilityGate` already
implements the integrity checks and the Stage-7 sigma bands and is depended on
by Stages 9-15; this layer wraps it and adds what Stage 8 requires — stream
validity, Module-3 evidence, hysteresis, and the navigation contract.

On Module 3
-----------
Its quality channels are carried through as evidence but do **not** drive the
decision. That is an evidence-led choice, not an oversight. Measured on the
validation split at matched coverage, every channel was strictly worse than
simply tightening sigma:

    rule                      coverage   false-accept
    sigma + c_sampling>=0.999    8.41%          4.09%
    sigma alone, same coverage   8.41%          0.94%

and Stage 7 showed why: under strong noise the channels invert, because high
reported quality correlates with a stationary vehicle, which is G2's worst
regime. Gating on them would reject the better windows and keep the worse ones.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from deploy.gate import GATE_VERSION, GateConfig, GateState, ReliabilityGate

RELIABILITY_VERSION = "2.0.0"

#: Worst-wins ordering. A layer may demote; it may never promote past another.
RANK = {GateState.RELIABLE: 0, GateState.DEGRADED: 1,
        GateState.UNRELIABLE: 2, GateState.INVALID: 3}
BY_RANK = {v: k for k, v in RANK.items()}

#: Module-3 channels reported to downstream consumers. c_device is omitted: it
#: is constant 1.0 across the dataset and carries no information.
QUALITY_CHANNELS = ("c_phone", "c_sensor", "c_sampling", "c_align",
                    "c_mount", "c_motion")


@dataclass(frozen=True)
class ReliabilityConfig:
    """Frozen thresholds. Every value is derived on validation, never on test."""

    version: str = RELIABILITY_VERSION
    gate_version: str = GATE_VERSION
    # Stage-7 sigma bands, carried over unchanged.
    sigma_reliable: float = 2.344
    sigma_degraded: float = 4.121
    # Structural validity.
    speed_min: float = 0.0
    speed_max: float = 90.0
    sigma_max_valid: float = 50.0
    # Input shape. A window with the wrong channel count must be refused rather
    # than averaged over: the gate's statistics would otherwise be computed on a
    # malformed tensor and could return RELIABLE for it.
    n_channels: int = 15
    window_length: int = 30
    # Stream validity, from the Stage-9 stream layer.
    dt_min_s: float = 0.05
    dt_max_s: float = 0.30
    dt_reset_s: float = 2.0
    # Hysteresis. Demotion is immediate; promotion needs sustained evidence.
    promote_after: int = 5
    demote_after: int = 1
    # Module 3 is reported, not used for the decision.
    use_module3_for_decision: bool = False
    module3_rationale: str = (
        "measured on validation at matched coverage, every quality channel was "
        "worse than tightening sigma; Stage 7 showed they invert under noise")
    derived_on: str = "validation split, primary protocol"

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path) -> "ReliabilityConfig":
        d = json.loads(Path(path).read_text())
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class ReliabilityInput:
    """Everything the evaluator is allowed to look at for one sample."""

    timestamp: float
    window: object | None = None          # (1, C, W) normalised, or None if cold
    speed_mps: float = float("nan")
    sigma: float = float("nan")
    warm: bool = False
    # stream validity, supplied by the caller's sample validator
    dt_s: float | None = None
    sample_dropped: bool = False
    duplicate_timestamp: bool = False
    out_of_order: bool = False
    gap_s: float | None = None
    input_out_of_range: bool = False
    # Module 3, reported only
    quality: dict | None = None


@dataclass
class NavigationReading:
    """The contract. Downstream navigation receives exactly this."""

    prediction_mps: float
    uncertainty_mps: float
    reliability_state: str
    reliability_reason: list
    timestamp: float
    model_version: str
    #: Evidence, for display and logging. Never a licence to override the state.
    evidence: dict = field(default_factory=dict)

    @property
    def is_trustworthy(self) -> bool:
        """True only for RELIABLE. DEGRADED is usable but must be shown as such."""
        return self.reliability_state == GateState.RELIABLE

    @property
    def may_be_consumed(self) -> bool:
        return self.reliability_state in (GateState.RELIABLE, GateState.DEGRADED)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["is_trustworthy"] = self.is_trustworthy
        d["may_be_consumed"] = self.may_be_consumed
        return d


class ReliabilityEvaluator:
    """Deterministic. Same inputs and same prior state give the same decision."""

    def __init__(self, cfg: ReliabilityConfig, channel_names,
                 model_version: str = "G2_OFFLINE_V1"):
        self.cfg = cfg
        self.model_version = model_version
        self.gate = ReliabilityGate(
            GateConfig(sigma_reliable=cfg.sigma_reliable,
                       sigma_degraded=cfg.sigma_degraded,
                       speed_min=cfg.speed_min, speed_max=cfg.speed_max,
                       sigma_max_valid=cfg.sigma_max_valid),
            list(channel_names))
        self.reset()

    def reset(self) -> None:
        self.state = GateState.INVALID        # nothing is trusted before evidence
        self._pending = None
        self._streak = 0
        self.transitions = []
        self.counts = {s: 0 for s in GateState.ORDER}

    # -- the layers ---------------------------------------------------------
    def _structural(self, i: ReliabilityInput):
        """Hard invalidity. Checked first, and no later layer can undo it."""
        r = []
        if not i.warm or i.window is None:
            r.append("cold_buffer")
        if not np.isfinite(i.speed_mps):
            r.append("prediction_not_finite")
        if not np.isfinite(i.sigma):
            r.append("sigma_not_finite")
        elif i.sigma <= 0:
            r.append("sigma_not_positive")
        elif i.sigma > self.cfg.sigma_max_valid:
            r.append("sigma_absurd")
        if np.isfinite(i.speed_mps) and not (
                self.cfg.speed_min <= i.speed_mps <= self.cfg.speed_max):
            r.append("speed_out_of_range")
        if i.window is not None:
            w = np.asarray(i.window)
            if w.ndim != 3 or w.shape[0] != 1:
                r.append("input_rank_invalid")
            elif w.shape[1] != self.cfg.n_channels or w.shape[2] != self.cfg.window_length:
                r.append("input_shape_invalid")
            elif not np.isfinite(w).all():
                r.append("non_finite_input")
        if i.input_out_of_range:
            r.append("input_out_of_range")
        return r

    def _stream(self, i: ReliabilityInput):
        """Sample-stream faults. These demote; they never invalidate on their own
        unless the sample never reached the model."""
        r = []
        if i.sample_dropped:
            r.append("sample_dropped")
        if i.duplicate_timestamp:
            r.append("duplicate_timestamp")
        if i.out_of_order:
            r.append("timestamp_out_of_order")
        if i.gap_s is not None and i.gap_s >= self.cfg.dt_reset_s:
            r.append("long_gap_state_reset")
        elif i.gap_s is not None and i.gap_s > self.cfg.dt_max_s:
            r.append("sample_gap")
        if i.dt_s is not None and not (self.cfg.dt_min_s <= i.dt_s <= self.cfg.dt_max_s):
            r.append("irregular_sampling")
        return r

    def _envelope(self, i: ReliabilityInput):
        """Stage-7 operating envelope, expressed through the frozen gate."""
        g = self.gate.evaluate(np.asarray(i.window), np.array([i.speed_mps]),
                               np.array([i.sigma]), np.array([bool(i.warm)]))
        state = str(g["state"][0])
        reasons = [k for k, v in g["reasons"].items() if bool(np.asarray(v)[0])]
        return state, reasons, {"anomaly": float(g["anomaly"][0]),
                                "gyro_anomaly": float(g["gyro_anomaly"][0])}

    # -- the decision --------------------------------------------------------
    def evaluate(self, i: ReliabilityInput) -> NavigationReading:
        reasons, ev = [], {}
        struct = self._structural(i)
        stream = self._stream(i)
        reasons += struct + stream

        if struct:
            raw = GateState.INVALID
        else:
            env_state, env_reasons, ev = self._envelope(i)
            reasons += env_reasons
            raw = env_state
            if "long_gap_state_reset" in stream:
                raw = BY_RANK[max(RANK[raw], RANK[GateState.INVALID])]
            elif "sample_gap" in stream:
                raw = BY_RANK[max(RANK[raw], RANK[GateState.UNRELIABLE])]
            elif stream:
                raw = BY_RANK[max(RANK[raw], RANK[GateState.DEGRADED])]

        settled = self._hysteresis(raw)
        if settled != raw:
            reasons.append(f"hysteresis_holding_{settled.lower()}")

        if i.quality:
            ev["module3"] = {k: float(v) for k, v in i.quality.items()
                             if k in QUALITY_CHANNELS}
            ev["module3_used_for_decision"] = False
        ev["raw_state_before_hysteresis"] = raw
        self.counts[settled] = self.counts.get(settled, 0) + 1

        return NavigationReading(
            prediction_mps=float(i.speed_mps), uncertainty_mps=float(i.sigma),
            reliability_state=settled, reliability_reason=reasons,
            timestamp=float(i.timestamp), model_version=self.model_version,
            evidence=ev)

    def _hysteresis(self, raw: str) -> str:
        """Demote at once, promote only on sustained evidence.

        The asymmetry is deliberate. A single bad sample is enough to stop
        trusting a prediction, but one good sample is not enough to start again
        -- that is what prevents a stream sitting on a threshold from flickering
        between trusted and untrusted several times a second.
        """
        cfg = self.cfg
        if RANK[raw] > RANK[self.state]:
            self._record(self.state, raw, "demote")
            self.state, self._pending, self._streak = raw, None, 0
            return self.state
        if RANK[raw] == RANK[self.state]:
            self._pending, self._streak = None, 0
            return self.state
        # improvement: require promote_after consecutive samples at least as good
        if self._pending is not None and RANK[raw] <= RANK[self._pending]:
            self._streak += 1
        else:
            self._pending, self._streak = raw, 1
        if self._streak >= cfg.promote_after:
            self._record(self.state, self._pending, "promote")
            self.state, self._pending, self._streak = self._pending, None, 0
        return self.state

    def _record(self, frm, to, kind):
        self.transitions.append({"from": frm, "to": to, "kind": kind})
        del self.transitions[:-200]

    def summary(self) -> dict:
        total = sum(self.counts.values()) or 1
        return {"counts": dict(self.counts),
                "share_pct": {k: 100 * v / total for k, v in self.counts.items()},
                "transitions": len(self.transitions),
                "last_transitions": self.transitions[-10:],
                "state": self.state}
