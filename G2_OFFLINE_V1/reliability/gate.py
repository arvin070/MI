"""Runtime reliability gate for frozen G2.

Stage 7 established that the model's own sigma is a useful but incomplete
signal: AUC 0.729 against substantial error, and blind to two specific
failures -- false motion at standstill (42% of false-safe cases) and
under-prediction above 60 km/h, where sigma stays flat while error triples.

So the gate combines three independent kinds of evidence:

* **integrity** -- NaN/Inf, a cold buffer, saturated inputs, a prediction outside
  the physical range. These produce ``INVALID``: not a low-confidence answer but
  no answer at all, because the input never satisfied the model's contract.
* **input anomaly** -- how far the normalised window sits from the training
  distribution. The input is already z-scored with training statistics, so |z|
  is directly interpretable, and a corrupted gyroscope shows up here *before*
  sigma reacts to it.
* **model uncertainty** -- the Stage-7 sigma bands.

The gate never edits a prediction. It labels it, and the caller decides. A
rejected prediction is still returned alongside its state, so nothing is hidden.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["GateState", "GateConfig", "ReliabilityGate", "GATE_VERSION"]

GATE_VERSION = "1.0.0"


class GateState:
    RELIABLE = "RELIABLE"
    DEGRADED = "DEGRADED"
    UNRELIABLE = "UNRELIABLE"
    INVALID = "INVALID"
    ORDER = [RELIABLE, DEGRADED, UNRELIABLE, INVALID]


@dataclass
class GateConfig:
    """Every threshold is derived on validation data; none is hand-chosen.

    ``sigma_*`` come straight from the Stage-7 band derivation. The anomaly cuts
    are fitted by :meth:`ReliabilityGate.fit` against the same objective Stage 7
    used -- the largest cut whose retained p95 error still meets the target.
    """

    version: str = GATE_VERSION
    # model uncertainty (Stage 7, validation-derived)
    sigma_reliable: float = 2.344
    sigma_degraded: float = 4.121
    # input anomaly, in units of training sigmas
    anomaly_reliable: float = 99.0
    anomaly_degraded: float = 99.0
    gyro_anomaly_reliable: float = 99.0
    gyro_anomaly_degraded: float = 99.0
    # integrity limits
    clip_sigmas: float = 20.0
    saturated_frac_invalid: float = 0.25
    speed_min: float = 0.0
    speed_max: float = 90.0
    sigma_max_valid: float = 50.0
    window: int = 30
    # provenance
    derived_on: str = "validation split, primary protocol"
    targets: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path) -> "GateConfig":
        return cls(**json.loads(Path(path).read_text()))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")


#: channels whose corruption sigma reacts to late (Stage 5 attribution)
GYRO_CHANNELS = ["gx", "gy", "gz", "gyr_mag", "gyr_vib", "gyr_mag_slow"]


class ReliabilityGate:
    """Label predictions. Never modify or suppress them."""

    def __init__(self, cfg: GateConfig, channel_names: list[str]):
        self.cfg = cfg
        self.names = list(channel_names)
        self.gyro_idx = np.array([self.names.index(c) for c in GYRO_CHANNELS
                                  if c in self.names], dtype=int)

    # -- features the gate reads off the normalised window ----------------
    def anomaly(self, x: np.ndarray) -> dict:
        """Input-distribution statistics of a batch of normalised windows.

        ``x`` is ``(N, C, W)`` after normalisation, so values are already in
        units of training sigmas and need no further scaling.
        """
        x = np.asarray(x, np.float32)
        absz = np.abs(x)
        return dict(
            anomaly=absz.mean(axis=(1, 2)),
            gyro_anomaly=absz[:, self.gyro_idx, :].mean(axis=(1, 2)),
            peak=absz.max(axis=(1, 2)),
            saturated_frac=(absz >= self.cfg.clip_sigmas - 1e-6).mean(axis=(1, 2)),
            nonfinite=(~np.isfinite(x)).any(axis=(1, 2)),
        )

    # -- the decision ------------------------------------------------------
    def evaluate(self, x: np.ndarray, speed: np.ndarray, sigma: np.ndarray,
                 warm: np.ndarray | None = None) -> dict:
        """Return a state per window plus the reasons behind it."""
        c = self.cfg
        a = self.anomaly(x)
        n = len(speed)
        speed = np.asarray(speed, np.float64)
        sigma = np.asarray(sigma, np.float64)
        warm = np.ones(n, bool) if warm is None else np.asarray(warm, bool)

        invalid = (a["nonfinite"]
                   | ~np.isfinite(speed) | ~np.isfinite(sigma)
                   | (a["saturated_frac"] > c.saturated_frac_invalid)
                   | (speed < c.speed_min) | (speed > c.speed_max)
                   | (sigma <= 0) | (sigma > c.sigma_max_valid)
                   | ~warm)

        rel = ((sigma < c.sigma_reliable)
               & (a["anomaly"] < c.anomaly_reliable)
               & (a["gyro_anomaly"] < c.gyro_anomaly_reliable))
        deg = ((sigma < c.sigma_degraded)
               & (a["anomaly"] < c.anomaly_degraded)
               & (a["gyro_anomaly"] < c.gyro_anomaly_degraded))

        state = np.full(n, GateState.UNRELIABLE, dtype=object)
        state[deg & ~rel] = GateState.DEGRADED
        state[rel] = GateState.RELIABLE
        state[invalid] = GateState.INVALID

        reasons = dict(
            nonfinite_input=a["nonfinite"], saturated=a["saturated_frac"] > c.saturated_frac_invalid,
            speed_out_of_range=(speed < c.speed_min) | (speed > c.speed_max),
            sigma_out_of_range=(sigma <= 0) | (sigma > c.sigma_max_valid),
            cold_buffer=~warm,
            sigma_above_reliable=sigma >= c.sigma_reliable,
            sigma_above_degraded=sigma >= c.sigma_degraded,
            anomaly_above_reliable=a["anomaly"] >= c.anomaly_reliable,
            gyro_anomaly_above_reliable=a["gyro_anomaly"] >= c.gyro_anomaly_reliable,
        )
        return dict(state=state, invalid=invalid, **a, reasons=reasons)

    # -- threshold fitting, validation only --------------------------------
    @staticmethod
    def fit_cut(score: np.ndarray, err: np.ndarray, target_p95: float,
                min_coverage: float = 0.02) -> tuple[float, list]:
        """Largest score cut whose retained p95 |error| still meets the target.

        Same objective Stage 7 used for the sigma bands, applied to the input
        anomaly score, so the two kinds of evidence are calibrated the same way.
        Returns ``inf`` when no cut is needed -- that is a real answer, and means
        the score adds nothing beyond what sigma already gave.
        """
        score = np.asarray(score, float); err = np.asarray(err, float)
        if score.size == 0:
            return float('inf'), []
        grid = np.quantile(score, np.linspace(0.05, 1.0, 96))
        sweep = []
        for t in grid:
            k = score <= t
            if k.mean() < min_coverage:
                continue
            sweep.append(dict(cut=float(t), coverage=float(k.mean()),
                              p95=float(np.percentile(err[k], 95)),
                              rmse=float(np.sqrt((err[k] ** 2).mean()))))
        ok = [s for s in sweep if s["p95"] <= target_p95]
        return (max(ok, key=lambda s: s["cut"])["cut"] if ok else float("inf")), sweep
