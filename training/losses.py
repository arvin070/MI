"""Multi-task loss terms, each logged independently.

Design notes that matter for the results:

* **Speed** uses a Gaussian negative log-likelihood in a log-variance
  parameterisation, so the variance is positive by construction and the loss is
  numerically stable.  Plain NLL has a well-known failure mode: the cheapest way
  to reduce it on a hard sample is to inflate the variance and stop fitting the
  mean, which quietly destroys accuracy while the loss keeps falling.  The
  ``beta`` term (Seitzer et al., 2022) rescales each sample's gradient by a
  detached ``sigma^(2*beta)``, which recovers MSE-like mean fitting at
  ``beta = 1`` and pure NLL at ``beta = 0``; the default 0.5 keeps calibration
  without surrendering accuracy, and the ablation reports both.
* **Attitude** is compared on SO(3), never on raw Euler components.  The chordal
  distance ``||R_pred - R_gt||_F^2`` is smooth everywhere, unlike the geodesic
  whose ``arccos`` has unbounded gradient at 0 and pi.
* **Motion** uses inverse-frequency class weights with a cap, because the
  pothole and rough-road classes are two orders of magnitude rarer than
  cruising and an unweighted objective simply never predicts them.
* **Reliability** is trained on both the aggregate and its five parts, so the
  head stays diagnosable rather than learning an opaque scalar.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["LossConfig", "MultiTaskLoss", "so3_exp_torch", "gaussian_nll",
           "chordal_rotation_loss", "geodesic_deg_torch"]


def so3_exp_torch(r: torch.Tensor) -> torch.Tensor:
    """Rotation vector -> matrix, differentiable and safe at ``|r| -> 0``."""
    th = torch.linalg.norm(r, dim=-1, keepdim=True).clamp_min(1e-8)
    k = r / th
    K = torch.zeros(*r.shape[:-1], 3, 3, device=r.device, dtype=r.dtype)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s = torch.sin(th).unsqueeze(-1)
    c = torch.cos(th).unsqueeze(-1)
    eye = torch.eye(3, device=r.device, dtype=r.dtype).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


def geodesic_deg_torch(r_pred: torch.Tensor, r_gt: torch.Tensor) -> torch.Tensor:
    """Geodesic angle in degrees between two rotation vectors (reporting only)."""
    R = so3_exp_torch(r_pred).transpose(-1, -2) @ so3_exp_torch(r_gt)
    tr = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)))


def chordal_rotation_loss(r_pred: torch.Tensor, r_gt: torch.Tensor,
                          reduction: str = "mean") -> torch.Tensor:
    """``||R_pred - R_gt||_F^2``, a smooth monotone surrogate for the geodesic."""
    d = so3_exp_torch(r_pred) - so3_exp_torch(r_gt)
    loss = (d * d).sum(dim=(-2, -1))
    return loss.mean() if reduction == "mean" else loss


def gaussian_nll(mu: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor,
                 beta: float = 0.5, reduction: str = "mean") -> torch.Tensor:
    """Heteroscedastic Gaussian NLL with beta-weighting.

    ``0.5 * (exp(-log_var) * (y - mu)^2 + log_var)``, each sample scaled by a
    detached ``sigma^(2*beta)``.
    """
    se = (target - mu) ** 2
    nll = 0.5 * (torch.exp(-log_var) * se + log_var)
    if beta > 0:
        nll = nll * torch.exp(log_var).detach() ** beta
    return nll.mean() if reduction == "mean" else nll


@dataclass
class LossConfig:
    lambda_speed: float = 1.0
    lambda_att: float = 0.2
    lambda_motion: float = 0.3
    lambda_rel: float = 0.3
    lambda_bias: float = 0.0
    uncertainty: bool = True
    nll_beta: float = 0.5
    nll_warmup_steps: int = 1000     # plain MSE first, so mu is sane before NLL starts
    speed_scale: float = 10.0        # m/s, normalises the speed term to O(1)
    class_weights: list[float] | None = None
    class_weight_cap: float = 20.0
    rel_subscore_weight: float = 0.5
    label_smoothing: float = 0.02


class MultiTaskLoss(nn.Module):
    """Weighted sum of the active task losses, with per-term logging."""

    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg
        w = None
        if cfg.class_weights is not None:
            w = torch.tensor(cfg.class_weights, dtype=torch.float32)
        self.register_buffer("class_w", w if w is not None else torch.empty(0))
        self._step = 0

    @staticmethod
    def weights_from_counts(counts, cap: float = 20.0) -> list[float]:
        """Inverse-frequency weights, normalised to mean 1 and capped."""
        import numpy as np

        c = np.asarray(counts, dtype=np.float64)
        c = np.maximum(c, 1.0)
        w = c.sum() / (len(c) * c)
        w = np.minimum(w, cap)
        return (w / w.mean()).tolist()

    def forward(self, out, batch: dict, training: bool = True
                ) -> tuple[torch.Tensor, dict[str, float]]:
        cfg = self.cfg
        logs: dict[str, float] = {}
        total = torch.zeros((), device=out.speed_mps.device)

        # ---- speed ---------------------------------------------------------
        v = batch["v"].float()
        s = cfg.speed_scale
        if out.speed_log_var is not None and cfg.uncertainty:
            if training and self._step < cfg.nll_warmup_steps:
                l_speed = F.mse_loss(out.speed_mps / s, v / s)
                logs["speed_mode"] = 0.0
            else:
                # NLL in scaled units keeps log_var comparable across speed ranges
                l_speed = gaussian_nll(out.speed_mps / s,
                                       out.speed_log_var - 2 * torch.log(
                                           torch.tensor(s, device=v.device)),
                                       v / s, beta=cfg.nll_beta)
                logs["speed_mode"] = 1.0
        else:
            l_speed = F.mse_loss(out.speed_mps / s, v / s)
            logs["speed_mode"] = 0.0
        total = total + cfg.lambda_speed * l_speed
        logs["l_speed"] = float(l_speed.detach())
        with torch.no_grad():
            err = (out.speed_mps - v)
            logs["speed_rmse"] = float(torch.sqrt((err ** 2).mean()))
            logs["speed_mae"] = float(err.abs().mean())
            if out.speed_sigma is not None:
                logs["sigma_mean"] = float(out.speed_sigma.mean())

        # ---- attitude ------------------------------------------------------
        if out.attitude_correction is not None and "att" in batch:
            l_att = chordal_rotation_loss(out.attitude_correction, batch["att"].float())
            total = total + cfg.lambda_att * l_att
            logs["l_att"] = float(l_att.detach())
            with torch.no_grad():
                logs["att_geodesic_deg"] = float(
                    geodesic_deg_torch(out.attitude_correction, batch["att"].float()).mean())

        # ---- motion --------------------------------------------------------
        if out.motion_logits is not None and "motion" in batch:
            w = self.class_w if self.class_w.numel() else None
            l_mot = F.cross_entropy(out.motion_logits, batch["motion"].long(),
                                    weight=w, label_smoothing=cfg.label_smoothing)
            total = total + cfg.lambda_motion * l_mot
            logs["l_motion"] = float(l_mot.detach())
            with torch.no_grad():
                logs["motion_acc"] = float(
                    (out.motion_logits.argmax(-1) == batch["motion"]).float().mean())

        # ---- reliability ---------------------------------------------------
        if out.phone_reliability is not None and "c_phone" in batch:
            zc = out.extra["reliability_logit"]
            l_rel = F.binary_cross_entropy_with_logits(zc, batch["c_phone"].float())
            sub_keys = ["c_sensor", "c_sampling", "c_align", "c_mount", "c_motion"]
            if out.reliability_parts is not None and all(k in batch for k in sub_keys):
                tgt = torch.stack([batch[k].float() for k in sub_keys], dim=-1)
                l_sub = F.binary_cross_entropy_with_logits(
                    out.extra["reliability_part_logits"], tgt)
                l_rel = l_rel + cfg.rel_subscore_weight * l_sub
                logs["l_rel_sub"] = float(l_sub.detach())
            total = total + cfg.lambda_rel * l_rel
            logs["l_rel"] = float(l_rel.detach())
            with torch.no_grad():
                logs["rel_mae"] = float(
                    (out.phone_reliability - batch["c_phone"]).abs().mean())

        # ---- optional bias -------------------------------------------------
        if out.gyro_bias_correction is not None and cfg.lambda_bias > 0 and "bias" in batch:
            b = batch["bias"].float()
            l_bias = F.mse_loss(torch.cat([out.accel_bias_correction,
                                           out.gyro_bias_correction], dim=-1), b)
            total = total + cfg.lambda_bias * l_bias
            logs["l_bias"] = float(l_bias.detach())

        if training:
            self._step += 1
        logs["loss"] = float(total.detach())
        return total, logs
