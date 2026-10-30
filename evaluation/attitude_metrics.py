"""Attitude-correction metrics.

The target is a rotation-vector correction expressed in the vehicle frame, so
its three components are rotations about forward, left and up — roll, pitch and
yaw.  Phase 1 showed that on IO-VNBD roughly 97% of the total alignment error is
yaw, so a single pooled angular number hides the only interesting axis; every
table below separates the three.
"""

from __future__ import annotations

import numpy as np

from data.alignment import so3_exp

__all__ = ["attitude_metrics", "geodesic_error_deg", "improvement_over_identity"]


def geodesic_error_deg(pred_rotvec: np.ndarray, true_rotvec: np.ndarray) -> np.ndarray:
    """Per-sample geodesic angle between the predicted and true corrections."""
    Rp = so3_exp(np.asarray(pred_rotvec, float))
    Rt = so3_exp(np.asarray(true_rotvec, float))
    dR = np.einsum("nji,njk->nik", Rp, Rt)
    tr = np.clip((np.trace(dR, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(tr))


def attitude_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """MAE/RMSE per axis in degrees, plus the geodesic angle."""
    p = np.degrees(np.asarray(pred, float))
    t = np.degrees(np.asarray(true, float))
    m = np.isfinite(p).all(1) & np.isfinite(t).all(1)
    p, t = p[m], t[m]
    if p.size == 0:
        return {"n": 0}
    out = {"n": int(len(p))}
    for i, ax in enumerate(["roll", "pitch", "yaw"]):
        e = p[:, i] - t[:, i]
        out[f"{ax}_mae"] = float(np.abs(e).mean())
        out[f"{ax}_rmse"] = float(np.sqrt((e ** 2).mean()))
        out[f"{ax}_median_ae"] = float(np.median(np.abs(e)))
    g = geodesic_error_deg(np.radians(p), np.radians(t))
    out["geodesic_mae"] = float(g.mean())
    out["geodesic_median"] = float(np.median(g))
    out["geodesic_p95"] = float(np.percentile(g, 95))
    return out


def improvement_over_identity(pred: np.ndarray, true: np.ndarray) -> dict:
    """Compare against predicting "no correction needed".

    The zero-correction baseline is the honest reference for this head: it is
    what a system does if it simply trusts its causal alignment estimate.  A
    correction head only earns its place by beating it.
    """
    zero = np.zeros_like(np.asarray(true, float))
    got = attitude_metrics(pred, true)
    base = attitude_metrics(zero, true)
    out = {"model": got, "identity_baseline": base}
    for k in ("geodesic_mae", "geodesic_median", "yaw_mae", "pitch_mae", "roll_mae"):
        if k in got and k in base and base[k] > 0:
            out[f"improvement_{k}_pct"] = float(100 * (base[k] - got[k]) / base[k])
    return out
