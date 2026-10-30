"""Uncertainty calibration.

Producing a sigma is not the same as producing a *useful* sigma.  A model can
minimise NLL while its predictive intervals are systematically too wide or too
narrow, and a filter fed such a sigma will either ignore good measurements or
trust bad ones.  These functions test the three properties that matter:

* **calibration** — do the intervals cover what they claim?  Measured on the
  standardised residual ``z = (y - mu) / sigma``, whose second moment must be 1,
  and by empirical coverage at nominal levels.
* **sharpness** — among calibrated models, smaller sigma is better; reported so
  that a model cannot buy calibration with useless width.
* **discrimination** — does sigma actually order the errors?  A constant sigma
  equal to the global RMSE is perfectly calibrated on average and completely
  uninformative, so a Spearman correlation and an error-vs-sigma binning are
  reported alongside.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["uncertainty_metrics", "calibration_curve", "reliability_bins",
           "constant_sigma_reference"]

NOMINAL_LEVELS = [0.5, 0.68, 0.8, 0.9, 0.95, 0.99]
_Z = {0.5: 0.6745, 0.68: 0.9945, 0.8: 1.2816, 0.9: 1.6449, 0.95: 1.9600, 0.99: 2.5758}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 10:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def uncertainty_metrics(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> dict:
    mu = np.asarray(mu, float)
    sigma = np.maximum(np.asarray(sigma, float), 1e-6)
    y = np.asarray(y, float)
    m = np.isfinite(mu) & np.isfinite(sigma) & np.isfinite(y)
    mu, sigma, y = mu[m], sigma[m], y[m]
    if mu.size == 0:
        return {"n": 0}
    e = y - mu
    z = e / sigma
    nll = float(np.mean(0.5 * z ** 2 + np.log(sigma) + 0.5 * math.log(2 * math.pi)))
    cov = {f"cov{int(100*p)}": float(np.mean(np.abs(z) <= _Z[p])) for p in NOMINAL_LEVELS}
    ece = float(np.mean([abs(cov[f"cov{int(100*p)}"] - p) for p in NOMINAL_LEVELS]))
    return {
        "n": int(mu.size),
        "nll": nll,
        "z2_mean": float(np.mean(z ** 2)),
        "calibration_ratio": float(np.sqrt(np.mean(z ** 2))),   # 1.0 is calibrated
        "sharpness_mean_sigma": float(sigma.mean()),
        "sharpness_median_sigma": float(np.median(sigma)),
        "ece_coverage": ece,
        "spearman_sigma_vs_abs_err": _spearman(sigma, np.abs(e)),
        **cov,
    }


def constant_sigma_reference(mu: np.ndarray, y: np.ndarray) -> dict:
    """The strongest uninformative baseline: one global sigma set to the RMSE.

    It is perfectly calibrated on average by construction, so beating its NLL is
    the minimum bar for a heteroscedastic head to be worth having.
    """
    mu = np.asarray(mu, float)
    y = np.asarray(y, float)
    m = np.isfinite(mu) & np.isfinite(y)
    s = float(np.sqrt(np.mean((y[m] - mu[m]) ** 2)))
    return uncertainty_metrics(mu[m], np.full(m.sum(), s), y[m])


def calibration_curve(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray,
                      levels: list[float] | None = None) -> dict:
    """Nominal vs empirical coverage, for the calibration plot."""
    levels = levels or NOMINAL_LEVELS
    z = (np.asarray(y, float) - np.asarray(mu, float)) / np.maximum(
        np.asarray(sigma, float), 1e-6)
    z = z[np.isfinite(z)]
    return {"nominal": levels,
            "empirical": [float(np.mean(np.abs(z) <= _Z[p])) for p in levels]}


def reliability_bins(sigma: np.ndarray, abs_err: np.ndarray,
                     n_bins: int = 10, by_quantile: bool = True) -> dict:
    """Predicted sigma against realised error, binned — the discrimination test.

    Quantile bins by default so every bin carries comparable weight; with equal
    width, the long tail of sigma leaves the top bins nearly empty and the plot
    becomes noise.
    """
    s = np.asarray(sigma, float)
    e = np.asarray(abs_err, float)
    m = np.isfinite(s) & np.isfinite(e)
    s, e = s[m], e[m]
    if s.size < n_bins * 5:
        return {"bins": [], "note": "insufficient samples"}
    edges = (np.quantile(s, np.linspace(0, 1, n_bins + 1)) if by_quantile
             else np.linspace(s.min(), s.max(), n_bins + 1))
    edges[-1] += 1e-9
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (s >= lo) & (s < hi)
        if k.sum() < 5:
            continue
        rows.append({"sigma_lo": float(lo), "sigma_hi": float(hi), "n": int(k.sum()),
                     "mean_sigma": float(s[k].mean()),
                     "rmse": float(np.sqrt(np.mean(e[k] ** 2))),
                     "mae": float(e[k].mean())})
    return {"bins": rows, "spearman": _spearman(s, e)}
