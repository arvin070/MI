"""Smartphone reliability: the deployment-side mapping and its calibration.

The network emits ``C_phone`` in [0, 1] and five sub-scores.  This module holds
what a navigation filter does with them, kept out of the network so the mapping
can be re-tuned without retraining, and an isotonic recalibrator for when the
raw head is monotone but mis-scaled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ReliabilityMapping", "inflate_covariance", "IsotonicCalibrator",
           "SUBSCORE_NAMES"]

SUBSCORE_NAMES = ["c_sensor", "c_sampling", "c_align", "c_mount", "c_motion"]


@dataclass
class ReliabilityMapping:
    """Measurement-covariance inflation from phone reliability.

    ``R_eff = R_ai * (1 + lambda * (1 - C_phone)^p)``

    The mapping is strictly positive and monotonically decreasing in
    ``C_phone``, so it can never shrink a covariance below the model's own
    estimate — a filter stays conservative when the phone is untrustworthy and
    never becomes over-confident because of this term.  ``p > 1`` keeps the
    penalty mild across the healthy range and sharp once reliability collapses.

    ``lambda`` is chosen so that ``R_eff`` matches the *observed* error ratio
    between the lowest and highest reliability bins; :meth:`fit` does that from
    evaluation data rather than leaving it as a free knob.
    """

    lam: float = 9.0
    power: float = 2.0
    c_floor: float = 0.02

    def __call__(self, c_phone: np.ndarray) -> np.ndarray:
        c = np.clip(np.asarray(c_phone, dtype=float), self.c_floor, 1.0)
        return 1.0 + self.lam * (1.0 - c) ** self.power

    def fit(self, c_phone: np.ndarray, abs_err: np.ndarray,
            n_bins: int = 5) -> "ReliabilityMapping":
        """Choose ``lambda`` so the inflation matches measured error growth.

        Compares the mean squared error in the least- and most-reliable bins;
        the ratio is what the covariance must span for the filter's innovation
        statistics to stay consistent.
        """
        c = np.asarray(c_phone, float)
        e = np.asarray(abs_err, float)
        m = np.isfinite(c) & np.isfinite(e)
        c, e = c[m], e[m]
        if c.size < 100:
            return self
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        mse = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (c >= lo) & (c < hi if hi < 1.0 else c <= hi)
            mse.append(float(np.mean(e[k] ** 2)) if k.sum() >= 30 else np.nan)
        mse = np.array(mse)
        ok = np.isfinite(mse)
        if ok.sum() < 2:
            return self
        lo_val = mse[ok][0]
        hi_val = mse[ok][-1]
        if not (hi_val > 0 and lo_val > hi_val):
            return self
        ratio = lo_val / hi_val
        c_lo = float(edges[np.flatnonzero(ok)[0]] + 0.5 / n_bins)
        self.lam = float(max(0.0, (ratio - 1.0) / max((1.0 - c_lo) ** self.power, 1e-6)))
        return self


def inflate_covariance(R_ai: np.ndarray, c_phone: np.ndarray,
                       mapping: ReliabilityMapping | None = None) -> np.ndarray:
    """Apply the reliability mapping to a model-reported variance."""
    mapping = mapping or ReliabilityMapping()
    return np.asarray(R_ai, float) * mapping(c_phone)


class IsotonicCalibrator:
    """Monotone recalibration of a confidence score against observed accuracy.

    The reliability head is trained on a constructed proxy, so its *ordering*
    can be right while its *scale* is not.  Pool-adjacent-violators fits the
    monotone map that best explains the observed relationship without assuming
    a parametric form; it is fitted on validation data only.
    """

    def __init__(self):
        self.x: np.ndarray | None = None
        self.y: np.ndarray | None = None

    def fit(self, score: np.ndarray, target: np.ndarray) -> "IsotonicCalibrator":
        s = np.asarray(score, float)
        t = np.asarray(target, float)
        m = np.isfinite(s) & np.isfinite(t)
        s, t = s[m], t[m]
        order = np.argsort(s, kind="stable")
        s, t = s[order], t[order]
        # pool adjacent violators
        vals = list(t)
        wts = [1.0] * len(t)
        i = 0
        while i < len(vals) - 1:
            if vals[i] <= vals[i + 1]:
                i += 1
                continue
            w = wts[i] + wts[i + 1]
            v = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / w
            vals[i:i + 2] = [v]
            wts[i:i + 2] = [w]
            i = max(i - 1, 0)
        out, xs = [], []
        k = 0
        for v, w in zip(vals, wts):
            cnt = int(round(w))
            out += [v] * cnt
            xs += list(s[k:k + cnt])
            k += cnt
        self.x = np.asarray(xs[: len(s)], float)
        self.y = np.asarray(out[: len(s)], float)
        return self

    def __call__(self, score: np.ndarray) -> np.ndarray:
        if self.x is None:
            return np.asarray(score, float)
        return np.interp(np.asarray(score, float), self.x, self.y,
                         left=self.y[0], right=self.y[-1])
