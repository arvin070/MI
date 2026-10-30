"""Output heads shared by every architecture.

Each head is a thin projection off a common temporal embedding, so adding one
costs a few thousand parameters rather than a second network — that is what
makes the multi-task ablation a fair comparison against the single-task
baselines.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["HeadConfig", "SpeedHead", "AttitudeHead", "MotionHead",
           "ReliabilityHead", "BiasHead", "ModelOutput"]


@dataclass
class HeadConfig:
    speed: bool = True
    uncertainty: bool = True
    attitude: bool = False
    motion: bool = False
    reliability: bool = False
    bias: bool = False
    n_motion: int = 8
    hidden: int = 0                    # 0 -> linear head
    log_var_min: float = -8.0          # sigma >= ~0.018 m/s
    log_var_max: float = 6.0           # sigma <= ~20 m/s
    speed_max: float = 90.0            # m/s, safety rail; never binds in practice
    speed_prior: float = 12.0          # m/s, output at initialisation
    log_var_prior: float = 2.0         # sigma ~ 2.7 m/s at initialisation

    def active(self) -> list[str]:
        """Names of the outputs this configuration actually emits.

        ``uncertainty`` is listed even though it is a flag on the speed head
        rather than a head of its own: to everything downstream it is a separate
        output, and omitting it here made a model that reports no sigma look
        equivalent to one that does.
        """
        names = ["speed"] if self.speed else []
        if self.speed and self.uncertainty:
            names.append("uncertainty")
        for k in ("attitude", "motion", "reliability", "bias"):
            if getattr(self, k):
                names.append(k)
        return names


def _mlp(d_in: int, d_out: int, hidden: int) -> nn.Module:
    if hidden <= 0:
        return nn.Linear(d_in, d_out)
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))


class SpeedHead(nn.Module):
    """Forward speed with an optional heteroscedastic log-variance.

    ``mu`` is passed through a softplus so the prediction is non-negative by
    construction — a vehicle's forward speed cannot be negative, and letting the
    network discover that from data wastes capacity and produces nonsense during
    extrapolation.  The log-variance is clamped with a smooth ``tanh`` rather
    than a hard clip so gradients survive at the limits, and the output layer is
    initialised at the dataset prior (see :meth:`_init_prior`).
    """

    def __init__(self, d_in: int, cfg: HeadConfig):
        super().__init__()
        self.cfg = cfg
        self.mu = _mlp(d_in, 1, cfg.hidden)
        self.log_var = _mlp(d_in, 1, cfg.hidden) if cfg.uncertainty else None
        self._init_prior()

    def _init_prior(self) -> None:
        """Zero the output weights and set the bias to the dataset prior.

        Softplus saturates towards zero on the left, where its gradient vanishes
        too, so a head initialised near that region can lock onto a constant
        zero prediction and never recover.  That is not hypothetical: the
        statistical MLP baseline did exactly this before the fix, sitting at a
        training RMSE equal to ``sqrt(E[v^2])`` for every epoch.  Starting from
        the prior mean makes the first gradient informative for every
        architecture.
        """
        def last_linear(m: nn.Module) -> nn.Linear:
            return m if isinstance(m, nn.Linear) else m[-1]

        mu_out = last_linear(self.mu)
        nn.init.zeros_(mu_out.weight)
        p = max(float(self.cfg.speed_prior), 1e-3)
        # invert softplus: b = log(exp(p) - 1), computed stably
        nn.init.constant_(mu_out.bias, float(np.log(np.expm1(p)) if p < 20 else p))
        if self.log_var is not None:
            lv_out = last_linear(self.log_var)
            nn.init.zeros_(lv_out.weight)
            lo, hi = self.cfg.log_var_min, self.cfg.log_var_max
            mid, half = (hi + lo) / 2.0, (hi - lo) / 2.0
            tgt = float(np.clip(self.cfg.log_var_prior, lo + 1e-3, hi - 1e-3))
            nn.init.constant_(lv_out.bias, half * float(np.arctanh((tgt - mid) / half)))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        mu = F.softplus(self.mu(h).squeeze(-1))
        mu = mu.clamp(max=self.cfg.speed_max)
        if self.log_var is None:
            return mu, None
        lo, hi = self.cfg.log_var_min, self.cfg.log_var_max
        mid, half = (hi + lo) / 2.0, (hi - lo) / 2.0
        lv = mid + half * torch.tanh(self.log_var(h).squeeze(-1) / half)
        return mu, lv


class AttitudeHead(nn.Module):
    """Rotation-vector correction in the vehicle frame (roll, pitch, yaw), radians.

    Predicting a rotation *vector* rather than a quaternion keeps the output
    minimal (3 numbers, no normalisation constraint) and the loss is applied on
    SO(3) via the geodesic between the implied rotations, so the discontinuity
    of Euler angles never enters.  The output is scaled by ``pi`` through a tanh
    so it can express any physically meaningful correction while staying bounded.
    """

    def __init__(self, d_in: int, cfg: HeadConfig):
        super().__init__()
        self.net = _mlp(d_in, 3, cfg.hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.pi * torch.tanh(self.net(h))


class MotionHead(nn.Module):
    """Logits over the motion taxonomy."""

    def __init__(self, d_in: int, cfg: HeadConfig):
        super().__init__()
        self.net = _mlp(d_in, cfg.n_motion, cfg.hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class ReliabilityHead(nn.Module):
    """Overall confidence plus the five sub-scores it decomposes into.

    Predicting the parts as well as the whole makes the output diagnosable: a
    filter that sees ``C_phone`` fall can ask *why* it fell, and during
    development a failure of the aggregate can be traced to the factor that
    caused it.  All outputs are logits; the caller applies the sigmoid.
    """

    SUBSCORES = ["c_sensor", "c_sampling", "c_align", "c_mount", "c_motion"]

    def __init__(self, d_in: int, cfg: HeadConfig):
        super().__init__()
        self.net = _mlp(d_in, 1 + len(self.SUBSCORES), cfg.hidden)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.net(h)
        return z[..., 0], z[..., 1:]


class BiasHead(nn.Module):
    """Residual accelerometer and gyroscope bias corrections (3 + 3)."""

    def __init__(self, d_in: int, cfg: HeadConfig):
        super().__init__()
        self.net = _mlp(d_in, 6, cfg.hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


@dataclass
class ModelOutput:
    """The deployment-facing contract, mirroring the on-device struct.

    ``speed_mps`` / ``speed_sigma`` feed a filter's velocity update;
    ``attitude_correction`` is a rotation vector in the vehicle frame;
    ``phone_reliability`` and ``alignment_confidence`` scale the measurement
    covariance.  Fields left as ``None`` are heads the configuration disabled.
    """

    speed_mps: torch.Tensor
    speed_sigma: torch.Tensor | None = None
    speed_log_var: torch.Tensor | None = None
    attitude_correction: torch.Tensor | None = None
    motion_logits: torch.Tensor | None = None
    motion_probs: torch.Tensor | None = None
    phone_reliability: torch.Tensor | None = None
    alignment_confidence: torch.Tensor | None = None
    reliability_parts: torch.Tensor | None = None
    accel_bias_correction: torch.Tensor | None = None
    gyro_bias_correction: torch.Tensor | None = None
    embedding: torch.Tensor | None = None
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.__dict__.items()
                if isinstance(v, torch.Tensor)}


class MultiHead(nn.Module):
    """Bundle of the enabled heads, applied to a shared embedding."""

    def __init__(self, d_in: int, cfg: HeadConfig):
        super().__init__()
        self.cfg = cfg
        self.speed = SpeedHead(d_in, cfg) if cfg.speed else None
        self.attitude = AttitudeHead(d_in, cfg) if cfg.attitude else None
        self.motion = MotionHead(d_in, cfg) if cfg.motion else None
        self.reliability = ReliabilityHead(d_in, cfg) if cfg.reliability else None
        self.bias = BiasHead(d_in, cfg) if cfg.bias else None

    def forward(self, h: torch.Tensor) -> ModelOutput:
        out = ModelOutput(speed_mps=torch.zeros(h.shape[0], device=h.device),
                          embedding=h)
        if self.speed is not None:
            mu, lv = self.speed(h)
            out.speed_mps = mu
            if lv is not None:
                out.speed_log_var = lv
                out.speed_sigma = torch.exp(0.5 * lv)
        if self.attitude is not None:
            out.attitude_correction = self.attitude(h)
        if self.motion is not None:
            logits = self.motion(h)
            out.motion_logits = logits
            out.motion_probs = torch.softmax(logits, dim=-1)
        if self.reliability is not None:
            zc, zp = self.reliability(h)
            out.phone_reliability = torch.sigmoid(zc)
            out.reliability_parts = torch.sigmoid(zp)
            # C_align is the third sub-score; surface it as its own field
            out.alignment_confidence = out.reliability_parts[..., 2]
            out.extra["reliability_logit"] = zc
            out.extra["reliability_part_logits"] = zp
        if self.bias is not None:
            b = self.bias(h)
            out.accel_bias_correction = b[..., :3]
            out.gyro_bias_correction = b[..., 3:]
        return out
