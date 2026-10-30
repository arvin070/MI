"""Stage 9 — the complete offline AI data path, sensors to contract.

    raw sample -> Module 1 acquisition/validation
               -> Module 2 calibration
               -> Module 3 sensor quality
               -> preprocessing -> features -> window
               -> G2_OFFLINE_V1 -> uncertainty
               -> reliability gate -> AIReading

Composition, not reimplementation. Every stage is an already-validated
component: :class:`deploy.pipeline.InferencePipeline` carries acquisition
validation, preprocessing, windowing and the forward pass;
:class:`fusion.adapter.SensorAdapter` carries calibration;
:class:`deploy.reliability.ReliabilityEvaluator` carries the Stage-8 gate.
This module wires them in the production order and exposes one contract.

Modules 1-3 are never bypassed. A caller cannot hand this object a prepared
model input -- only raw timestamped samples -- which is the point: Stage 4
proved the model boundary, and this stage has to prove everything upstream of
it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from deploy.gate import GateState
from deploy.pipeline import InferencePipeline, SampleFlag, StreamConfig
from deploy.preprocess import FEATURE_ORDER, FeatureSpec
from deploy.reliability import (RELIABILITY_VERSION, ReliabilityConfig,
                                ReliabilityEvaluator, ReliabilityInput)

E2E_VERSION = "1.0.0"


@dataclass
class AIReading:
    """The final contract. Downstream navigation needs nothing else.

    It carries no tensors, no feature vectors and no model internals -- a
    consumer can act on this without knowing that G2 exists.
    """

    timestamp: float
    prediction_mps: float
    uncertainty_mps: float
    reliability_state: str
    reliability_reason: list
    model_version: str
    #: Diagnostics. Never a licence to override the state.
    evidence: dict = field(default_factory=dict)

    @property
    def is_trustworthy(self) -> bool:
        return self.reliability_state == GateState.RELIABLE

    @property
    def may_be_consumed(self) -> bool:
        return self.reliability_state in (GateState.RELIABLE, GateState.DEGRADED)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["is_trustworthy"] = self.is_trustworthy
        d["may_be_consumed"] = self.may_be_consumed
        return d


class EndToEndPipeline:
    """Raw timestamped samples in, labelled predictions out."""

    def __init__(self, inference, center, scale, calibration,
                 reliability_cfg: ReliabilityConfig | None = None,
                 feature_spec: FeatureSpec | None = None,
                 stream_cfg: StreamConfig | None = None,
                 model_version: str = "G2_OFFLINE_V1"):
        from fusion.adapter import SensorAdapter

        self.spec = feature_spec or FeatureSpec()
        self.stream = stream_cfg or StreamConfig()
        self.model_version = model_version
        # Module 2 — calibration, applied once to each raw sample.
        self.calibration = calibration
        self.sensors = SensorAdapter(calibration)
        # Modules 1 + preprocessing + windowing + G2 + uncertainty.
        self.inference = InferencePipeline(inference, center, scale,
                                           _NullGate(), self.spec, self.stream)
        # Stage-8 reliability layer.
        self.reliability = ReliabilityEvaluator(
            reliability_cfg or ReliabilityConfig(), FEATURE_ORDER, model_version)
        self.reset()

    def reset(self) -> None:
        self.inference.reset(full=True)
        self.reliability.reset()
        self.n_pushed = 0
        self.n_emitted = 0
        self.last_t = None

    # -- one sample ---------------------------------------------------------
    def push(self, t: float, acc, gyro, quality: dict | None = None,
             emit: bool = True) -> AIReading | None:
        """Feed one raw timestamped sample through the whole path."""
        self.n_pushed += 1

        # Module 2: calibration is applied before anything derives features.
        # Raw acceleration and bias-corrected angular rate is the combination
        # the validated pipeline uses; changing it would change G2's input.
        s = self.sensors.sample(t, acc, gyro, None)
        cal_valid = bool(s.calibration_valid)

        out = self.inference.push(t, acc, s.gyro, emit=emit)
        if not emit:
            self.last_t = t
            return None

        flags = out.flags if out is not None else 0
        warm = out is not None and np.isfinite(out.speed_mps)
        win = self.inference.pre.window()

        dt = None if self.last_t is None else t - self.last_t
        self.last_t = t

        ri = ReliabilityInput(
            timestamp=t, window=win,
            speed_mps=float(out.speed_mps) if out is not None else float("nan"),
            sigma=float(out.sigma) if out is not None else float("nan"),
            warm=bool(warm),
            dt_s=dt,
            sample_dropped=bool(flags & SampleFlag.DROPPED),
            duplicate_timestamp=bool(flags & SampleFlag.DUPLICATE),
            out_of_order=bool(flags & SampleFlag.OUT_OF_ORDER),
            gap_s=(dt if flags & SampleFlag.GAP else None),
            input_out_of_range=bool(flags & SampleFlag.OUT_OF_RANGE),
            quality=quality)
        r = self.reliability.evaluate(ri)

        ev = dict(r.evidence)
        ev["calibration_valid"] = cal_valid          # Module 2 state
        ev["stream_flags"] = SampleFlag.decode(flags)
        if not cal_valid:
            r.reliability_reason.append("calibration_invalid")
        self.n_emitted += 1
        return AIReading(timestamp=t, prediction_mps=r.prediction_mps,
                         uncertainty_mps=r.uncertainty_mps,
                         reliability_state=r.reliability_state,
                         reliability_reason=r.reliability_reason,
                         model_version=self.model_version, evidence=ev)

    # -- introspection -------------------------------------------------------
    def state_bytes(self) -> int:
        return self.inference.state_bytes()

    def summary(self) -> dict:
        return {"pushed": self.n_pushed, "emitted": self.n_emitted,
                "reliability": self.reliability.summary(),
                "stream": self.inference.stats.to_dict()}


class _NullGate:
    """Placeholder gate for the inference stage.

    ``InferencePipeline`` needs a gate to construct, but in this path the
    Stage-8 reliability layer makes the decision. Letting the inner gate also
    decide would mean two gates with two configurations disagreeing silently,
    so this one reports a neutral verdict and the real one is applied after.
    """

    def evaluate(self, x, speed, sigma, warm=None):
        n = len(np.atleast_1d(speed))
        return {"state": np.array([GateState.RELIABLE] * n, dtype=object),
                "anomaly": np.zeros(n), "gyro_anomaly": np.zeros(n),
                "peak": np.zeros(n), "saturated_frac": np.zeros(n),
                "nonfinite": np.zeros(n, bool), "invalid": np.zeros(n, bool),
                "reasons": {}}
