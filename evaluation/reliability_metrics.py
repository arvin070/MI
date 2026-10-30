"""Smartphone-reliability evaluation.

``C_phone`` is trained on a constructed proxy, so the question is not whether it
reproduces that proxy but whether it behaves the way a navigation filter needs:

1. **Monotone against error** — higher confidence must mean lower speed error.
   Reported as RMSE per reliability bin plus a rank correlation.
2. **Responsive to real degradation** — it must fall when the phone is actually
   degraded (noise, dropout, handling, a worse device) and recover afterwards.
   Measured by the stress harness and summarised here.
3. **Usable as a covariance scale** — the inflation it implies must track the
   error growth it is meant to explain.
"""

from __future__ import annotations

import numpy as np

__all__ = ["RELIABILITY_BINS", "reliability_vs_error", "reliability_response",
           "recovery_time", "covariance_consistency"]

RELIABILITY_BINS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)]


def _spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return float("nan")
    ra = np.argsort(np.argsort(a[m])).astype(float)
    rb = np.argsort(np.argsort(b[m])).astype(float)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def reliability_vs_error(c_phone: np.ndarray, abs_err: np.ndarray) -> dict:
    """Speed error within each reliability band — the headline reliability table."""
    c = np.asarray(c_phone, float)
    e = np.asarray(abs_err, float)
    m = np.isfinite(c) & np.isfinite(e)
    c, e = c[m], e[m]
    rows = []
    for lo, hi in RELIABILITY_BINS:
        k = (c >= lo) & (c < hi)
        if k.sum() < 10:
            rows.append({"bin": f"{lo:.1f}-{min(hi,1.0):.1f}", "n": int(k.sum())})
            continue
        rows.append({"bin": f"{lo:.1f}-{min(hi,1.0):.1f}", "n": int(k.sum()),
                     "mean_c": float(c[k].mean()),
                     "rmse": float(np.sqrt(np.mean(e[k] ** 2))),
                     "mae": float(e[k].mean()),
                     "p95_ae": float(np.percentile(e[k], 95))})
    ordered = [r for r in rows if "rmse" in r]
    monotone = all(ordered[i]["rmse"] >= ordered[i + 1]["rmse"]
                   for i in range(len(ordered) - 1)) if len(ordered) > 1 else False
    return {"bins": rows, "spearman_c_vs_err": _spearman(c, e),
            "monotone_decreasing": bool(monotone),
            "rmse_ratio_low_to_high": (float(ordered[0]["rmse"] / ordered[-1]["rmse"])
                                       if len(ordered) > 1 and ordered[-1]["rmse"] > 0
                                       else float("nan"))}


def reliability_response(baseline_c: np.ndarray, stressed_c: np.ndarray,
                         label: str = "") -> dict:
    """How far ``C_phone`` moves between a clean and a degraded condition."""
    b = np.asarray(baseline_c, float)
    s = np.asarray(stressed_c, float)
    return {"condition": label,
            "c_clean_mean": float(np.nanmean(b)),
            "c_stressed_mean": float(np.nanmean(s)),
            "delta": float(np.nanmean(s) - np.nanmean(b)),
            "relative_drop_pct": float(100 * (np.nanmean(b) - np.nanmean(s))
                                       / max(np.nanmean(b), 1e-6))}


def recovery_time(c_series: np.ndarray, event_end: int, dt: float = 0.1,
                  baseline: float | None = None, frac: float = 0.9) -> float:
    """Seconds after a disturbance before confidence returns to ``frac`` of baseline.

    Returns NaN when it never recovers within the series, which is itself a
    reportable outcome rather than something to paper over.
    """
    c = np.asarray(c_series, float)
    if event_end >= len(c) - 1:
        return float("nan")
    base = float(np.nanmean(c[:max(1, event_end // 2)])) if baseline is None else baseline
    target = frac * base
    after = c[event_end:]
    idx = np.flatnonzero(after >= target)
    return float(idx[0] * dt) if idx.size else float("nan")


def covariance_consistency(c_phone: np.ndarray, sigma: np.ndarray,
                           abs_err: np.ndarray, mapping=None) -> dict:
    """Check the inflated variance against realised squared error.

    A filter update is consistent when ``E[(y - mu)^2 / R_eff] ~ 1``.  Values
    above 1 mean the filter would be over-confident even after inflation.
    """
    from models.reliability import ReliabilityMapping

    mapping = mapping or ReliabilityMapping()
    c = np.asarray(c_phone, float)
    s = np.maximum(np.asarray(sigma, float), 1e-6)
    e = np.asarray(abs_err, float)
    m = np.isfinite(c) & np.isfinite(s) & np.isfinite(e)
    c, s, e = c[m], s[m], e[m]
    if c.size < 50:
        return {"n": int(c.size)}
    raw = float(np.mean(e ** 2 / s ** 2))
    infl = mapping(c)
    eff = float(np.mean(e ** 2 / (s ** 2 * infl)))
    return {"n": int(c.size), "nis_raw": raw, "nis_inflated": eff,
            "lambda": float(mapping.lam), "power": float(mapping.power),
            "mean_inflation": float(infl.mean())}
