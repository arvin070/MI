"""Speed-estimation metrics, reported pooled and stratified.

Pooled error is close to meaningless on this corpus: the speed distribution is
bimodal (urban crawl and motorway cruise) and the motion classes are heavily
imbalanced, so a model can look good simply by fitting the dominant regime.
Every function here therefore also returns the breakdown by speed bin and by
motion class, and the reports quote those alongside the headline number.
"""

from __future__ import annotations

import numpy as np

__all__ = ["SPEED_BINS", "speed_metrics", "by_speed_bin", "by_group",
           "trivial_baselines"]

#: km/h edges used for every stratified speed table in this project
SPEED_BINS = [(0, 10), (10, 30), (30, 60), (60, 100), (100, 1e9)]
SPEED_BIN_NAMES = ["0-10", "10-30", "30-60", "60-100", ">100"]


def speed_metrics(pred: np.ndarray, true: np.ndarray,
                  min_rel_speed: float = 1.0) -> dict:
    """Core error statistics for one set of predictions.

    ``rel_mae`` is computed only above ``min_rel_speed`` m/s: relative error at
    a true speed near zero diverges and would dominate the average without
    saying anything useful.
    """
    p = np.asarray(pred, float)
    t = np.asarray(true, float)
    m = np.isfinite(p) & np.isfinite(t)
    p, t = p[m], t[m]
    if p.size == 0:
        return {k: float("nan") for k in
                ["n", "mae", "rmse", "median_ae", "p95_ae", "bias", "rel_mae", "r2"]}
    e = p - t
    ae = np.abs(e)
    rel_mask = t > min_rel_speed
    ss_res = float(np.sum(e ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    return {
        "n": int(p.size),
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((e ** 2).mean())),
        "median_ae": float(np.median(ae)),
        "p95_ae": float(np.percentile(ae, 95)),
        "bias": float(e.mean()),
        "rel_mae": float(np.mean(ae[rel_mask] / t[rel_mask])) if rel_mask.any() else float("nan"),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


def by_speed_bin(pred: np.ndarray, true: np.ndarray) -> dict[str, dict]:
    """Metrics per true-speed bin, in km/h."""
    kmh = np.asarray(true, float) * 3.6
    out: dict[str, dict] = {}
    for name, (lo, hi) in zip(SPEED_BIN_NAMES, SPEED_BINS):
        k = (kmh >= lo) & (kmh < hi)
        out[name] = speed_metrics(np.asarray(pred)[k], np.asarray(true)[k]) if k.any() \
            else {"n": 0}
    return out


def by_group(pred: np.ndarray, true: np.ndarray, group: np.ndarray,
             names: list[str] | None = None) -> dict[str, dict]:
    """Metrics per categorical group — motion class, device, trip, whatever."""
    g = np.asarray(group)
    out: dict[str, dict] = {}
    for u in np.unique(g):
        k = g == u
        key = names[int(u)] if names is not None and np.issubdtype(g.dtype, np.integer) \
            and int(u) < len(names) else str(u)
        out[key] = speed_metrics(np.asarray(pred)[k], np.asarray(true)[k])
    return out


def trivial_baselines(train_true: np.ndarray, test_true: np.ndarray) -> dict[str, dict]:
    """Reference floors any learned model must beat to have earned its parameters.

    Without these, an RMSE quoted in isolation is uninterpretable: on this split
    a constant predictor already reaches within 20% of a small network.
    """
    tr = np.asarray(train_true, float)
    te = np.asarray(test_true, float)
    return {
        "predict_train_mean": speed_metrics(np.full_like(te, tr.mean()), te),
        "predict_train_median": speed_metrics(np.full_like(te, np.median(tr)), te),
        "oracle_constant": speed_metrics(np.full_like(te, te.mean()), te),
    }
