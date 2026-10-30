"""Streaming reference preprocessing -- the deployment-side implementation.

This is what an Android client has to do: hold a small ring buffer, update a
handful of running statistics per sample, and emit a normalised
``(1, 15, 30)`` window. It deliberately uses no pandas and no vectorised
whole-segment operations, because a device does not have the future samples that
those rely on.

The research path builds the same channels with ``pandas.DataFrame.ewm``. Every
recursion below is written to match that exactly, including pandas' bias
correction for the exponentially weighted standard deviation, which is the one
piece that is easy to get subtly wrong -- an uncorrected EW variance drifts low
early in a stream and would shift ``acc_vib`` and ``gyr_vib`` for the first few
seconds of every trip.

Units, fixed by the research pipeline and not renegotiable here:
  accelerometer  m/s^2   (gravity included, phone frame, no rotation applied)
  gyroscope      rad/s   (phone frame)
  dt             s
Channel order is ``FEATURE_ORDER`` and is load-bearing: the exported graph has
no names for its input channels, only positions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

__all__ = ["FEATURE_ORDER", "FeatureSpec", "EWMean", "EWStd", "StreamingPreprocessor"]

#: Positional channel contract for the exported model. Order must match
#: ``config.json:channel_names`` exactly.
FEATURE_ORDER = ["ax", "ay", "az", "gx", "gy", "gz",
                 "acc_mag", "gyr_mag", "acc_vib", "gyr_vib",
                 "acc_mag_slow", "gyr_mag_slow", "acc_jerk", "vib_rate", "dt_norm"]


@dataclass(frozen=True)
class FeatureSpec:
    """Constants copied from the frozen research config; never tuned here."""

    dt: float = 0.1
    vib_tau_s: float = 1.0
    slow_tau_s: float = 5.0
    jerk_lag_s: float = 0.5
    window: int = 30
    clip: float = 20.0

    def span(self, tau_s: float) -> float:
        """pandas ``ewm(span=...)`` as the research code computes it."""
        return max(2.0, 2.0 * tau_s / self.dt - 1.0)

    def alpha(self, tau_s: float) -> float:
        return 2.0 / (self.span(tau_s) + 1.0)

    @property
    def jerk_lag(self) -> int:
        return max(1, int(round(self.jerk_lag_s / self.dt)))


class EWMean:
    """``pandas.Series.ewm(span, adjust=False).mean()``, one sample at a time."""

    def __init__(self, alpha: float):
        self.a = float(alpha)
        self.value = float("nan")
        self._init = False

    def update(self, x: float) -> float:
        if not self._init:
            self.value = float(x)
            self._init = True
        else:
            self.value = self.a * float(x) + (1.0 - self.a) * self.value
        return self.value


class EWStd:
    """``pandas.Series.ewm(span, adjust=False).std()``, one sample at a time.

    Reproduces pandas' ``ewmcov`` recursion exactly. Two details are easy to get
    wrong and both shift the result by O(0.1) on real signals:

    * with ``adjust=False`` the incoming weight is ``alpha``, not 1;
    * the weight accumulators are renormalised by ``old_wt`` at the end of every
      step, which is what keeps ``adjust=False`` from drifting away from the
      adjusted form.

    The trailing ``sum_wt^2 / (sum_wt^2 - sum_wt2)`` factor is pandas' bias
    correction for an exponentially weighted *sample* standard deviation.
    Without it the first seconds of every stream read low. The first sample has
    no variance defined; pandas returns NaN and the research path replaces
    non-finite values with zero, which the caller mirrors.
    """

    def __init__(self, alpha: float):
        self.a = float(alpha)
        self.mean = 0.0
        self.cov = 0.0
        self.sum_wt = 1.0
        self.sum_wt2 = 1.0
        self.old_wt = 1.0
        self._n = 0

    def update(self, x: float) -> float:
        x = float(x)
        if self._n == 0:
            self.mean = x
            self._n = 1
            return float("nan")
        old_wt_factor = 1.0 - self.a
        new_wt = self.a                      # adjust=False
        self.sum_wt *= old_wt_factor
        self.sum_wt2 *= old_wt_factor * old_wt_factor
        self.old_wt *= old_wt_factor
        old_mean = self.mean
        if self.mean != x:                   # pandas guards constant series
            self.mean = ((self.old_wt * old_mean) + (new_wt * x)) / (self.old_wt + new_wt)
        self.cov = ((self.old_wt * (self.cov + (old_mean - self.mean) ** 2))
                    + (new_wt * (x - self.mean) ** 2)) / (self.old_wt + new_wt)
        self.sum_wt += new_wt
        self.sum_wt2 += new_wt * new_wt
        self.old_wt += new_wt
        # adjust=False renormalisation
        self.sum_wt /= self.old_wt
        self.sum_wt2 /= self.old_wt * self.old_wt
        self.old_wt = 1.0
        self._n += 1
        num = self.sum_wt * self.sum_wt
        den = num - self.sum_wt2
        if den <= 0:
            return float("nan")
        var = (num / den) * self.cov
        return float(np.sqrt(var)) if var > 0 else 0.0


@dataclass
class StreamingPreprocessor:
    """Raw IMU samples in, normalised ``(1, C, W)`` windows out.

    ``center``/``scale`` come from the frozen normaliser and are applied exactly
    as the research path does, including the +-``clip`` sigma limit. State is a
    ring buffer of ``window`` feature rows plus the running statistics -- a few
    hundred bytes, which is the point.
    """

    center: np.ndarray
    scale: np.ndarray
    spec: FeatureSpec = field(default_factory=FeatureSpec)

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, np.float64)
        self.scale = np.asarray(self.scale, np.float64)
        if self.center.shape != (len(FEATURE_ORDER),):
            raise ValueError(f"normaliser has {self.center.shape} entries, "
                             f"expected {len(FEATURE_ORDER)}")
        self.reset()

    def reset(self) -> None:
        s = self.spec
        self._acc_vib = EWStd(s.alpha(s.vib_tau_s))
        self._gyr_vib = EWStd(s.alpha(s.vib_tau_s))
        self._acc_slow = EWMean(s.alpha(s.slow_tau_s))
        self._gyr_slow = EWMean(s.alpha(s.slow_tau_s))
        self._an_hist: deque = deque(maxlen=s.jerk_lag + 1)
        self._vib_hist: deque = deque(maxlen=s.jerk_lag + 1)
        self._rows: deque = deque(maxlen=s.window)
        self.n_seen = 0

    # -- per sample -------------------------------------------------------
    def update(self, acc, gyr, dt: float | None = None) -> np.ndarray:
        """Feed one sample; return its raw (un-normalised) feature row."""
        s = self.spec
        a = np.asarray(acc, np.float64).reshape(3)
        g = np.asarray(gyr, np.float64).reshape(3)
        dt = s.dt if dt is None else float(dt)

        an = float(np.linalg.norm(a))
        gn = float(np.linalg.norm(g))
        acc_vib = self._acc_vib.update(an)
        gyr_vib = self._gyr_vib.update(gn)
        acc_slow = self._acc_slow.update(an)
        gyr_slow = self._gyr_slow.update(gn)
        acc_vib = 0.0 if not np.isfinite(acc_vib) else acc_vib
        gyr_vib = 0.0 if not np.isfinite(gyr_vib) else gyr_vib

        self._an_hist.append(an)
        self._vib_hist.append(acc_vib)
        k = s.jerk_lag
        # The research path pads the first k samples with zeros rather than
        # differencing against a shorter history; matching that matters for the
        # first half-second of a stream.
        if len(self._an_hist) > k:
            acc_jerk = (an - self._an_hist[0]) / (k * s.dt)
            vib_rate = acc_vib - self._vib_hist[0]
        else:
            acc_jerk = 0.0
            vib_rate = 0.0

        row = np.array([a[0], a[1], a[2], g[0], g[1], g[2],
                        an, gn, acc_vib, gyr_vib, acc_slow, gyr_slow,
                        acc_jerk, vib_rate, dt / s.dt], np.float64)
        self._rows.append(row)
        self.n_seen += 1
        return row

    # -- window -----------------------------------------------------------
    @property
    def ready(self) -> bool:
        return len(self._rows) == self.spec.window

    def window(self) -> np.ndarray | None:
        """Normalised ``(1, C, W)`` float32 tensor, or None until warm."""
        if not self.ready:
            return None
        raw = np.stack(self._rows, axis=0)                     # (W, C)
        z = (raw - self.center) / self.scale
        z = np.clip(z, -self.spec.clip, self.spec.clip)
        return np.ascontiguousarray(z.T[None, :, :], dtype=np.float32)

    def push(self, acc, gyr, dt: float | None = None) -> np.ndarray | None:
        self.update(acc, gyr, dt)
        return self.window()
