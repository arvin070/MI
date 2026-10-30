"""IMU preprocessing: stationary detection, bias estimation, features, normalisation.

Every routine here is causal or trip-static:

* **causal** — the value at sample *t* uses samples <= *t* only.  All windowed
  features are of this kind.
* **trip-static** — one constant per segment, estimated from a calibration
  period at the *start* of the segment (stationary bias), never from the future
  of the prediction point.

Normalisation statistics are fitted on the training split alone and stored with
the dataset, so validation and test data are transformed with train statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

__all__ = [
    "PreprocConfig", "BiasEstimate", "detect_stationary", "estimate_bias",
    "causal_features", "FEATURE_GROUPS", "Normaliser", "build_channels",
]

G0 = 9.80665


@dataclass
class PreprocConfig:
    dt: float = 0.1
    stat_win_s: float = 2.0        # window for the stationary test
    stat_acc_std: float = 0.35     # m/s^2, accel magnitude variability when still
    stat_gyr_mag: float = 0.05     # rad/s, angular rate when still
    calib_max_s: float = 120.0     # only look this far into a segment for bias
    calib_min_s: float = 3.0       # minimum stationary run to trust a bias estimate
    vib_tau_s: float = 1.0
    slow_tau_s: float = 5.0
    jerk_lag_s: float = 0.5


# --------------------------------------------------------------------------
# stationary detection and bias
# --------------------------------------------------------------------------

def detect_stationary(acc: np.ndarray, gyr: np.ndarray,
                      cfg: PreprocConfig | None = None) -> np.ndarray:
    """Boolean mask of samples where the handset is inertially still.

    Uses a *centred* window and is therefore **not** causal — it exists to find
    calibration periods offline, not to feed the model.  The causal counterpart
    is the ``stationary`` motion class predicted by the network.
    """
    cfg = cfg or PreprocConfig()
    W = max(3, int(round(cfg.stat_win_s / cfg.dt)))
    an = np.linalg.norm(np.nan_to_num(acc), axis=1)
    gn = np.linalg.norm(np.nan_to_num(gyr), axis=1)
    a_std = pd.Series(an).rolling(W, center=True, min_periods=W // 2).std().to_numpy()
    g_mag = pd.Series(gn).rolling(W, center=True, min_periods=W // 2).mean().to_numpy()
    return (np.nan_to_num(a_std, nan=1e9) < cfg.stat_acc_std) & \
           (np.nan_to_num(g_mag, nan=1e9) < cfg.stat_gyr_mag)


@dataclass
class BiasEstimate:
    """Bias constants for one segment, estimated from its opening calibration run."""

    gyro_bias: np.ndarray                 # (3,) rad/s
    accel_mag_offset: float               # m/s^2, |a| - g during stillness
    n_calib: int
    valid: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gyro_bias"] = [float(x) for x in self.gyro_bias]
        return d


def estimate_bias(acc: np.ndarray, gyr: np.ndarray,
                  cfg: PreprocConfig | None = None) -> BiasEstimate:
    """Gyro bias and accelerometer scale offset from an opening stationary run.

    Only the first ``calib_max_s`` of the segment is searched, so the estimate
    is a genuine start-up calibration rather than something that has seen the
    data it will later correct.  A gyroscope at rest reads its own bias
    directly; the accelerometer's per-axis bias is not separable from gravity
    without rotating the device, so only the magnitude offset is estimated.
    """
    cfg = cfg or PreprocConfig()
    n = len(acc)
    hi = min(n, int(round(cfg.calib_max_s / cfg.dt)))
    if hi < int(round(cfg.calib_min_s / cfg.dt)):
        return BiasEstimate(np.zeros(3), 0.0, 0, False)
    still = detect_stationary(acc[:hi], gyr[:hi], cfg)
    k = int(still.sum())
    if k < int(round(cfg.calib_min_s / cfg.dt)):
        return BiasEstimate(np.zeros(3), 0.0, k, False)
    gb = np.nanmean(gyr[:hi][still], axis=0)
    am = float(np.nanmean(np.linalg.norm(acc[:hi][still], axis=1)) - G0)
    return BiasEstimate(np.nan_to_num(gb), am, k, True)


# --------------------------------------------------------------------------
# causal features
# --------------------------------------------------------------------------

def _ewm_mean(x: np.ndarray, tau: float, dt: float) -> np.ndarray:
    span = max(2.0, 2.0 * tau / dt - 1.0)
    return pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()


def _ewm_std(x: np.ndarray, tau: float, dt: float) -> np.ndarray:
    span = max(2.0, 2.0 * tau / dt - 1.0)
    return np.nan_to_num(pd.Series(x).ewm(span=span, adjust=False).std().to_numpy())


def causal_features(acc: np.ndarray, gyr: np.ndarray,
                    cfg: PreprocConfig | None = None) -> dict[str, np.ndarray]:
    """Hand-built causal channels that summarise recent inertial activity.

    These are cheap statistics a phone can maintain in constant memory: the
    vibration energy that scales with road speed, low-frequency components that
    carry vehicle dynamics, and jerk.  They give the shallow baselines something
    to work with and let the ablation ask whether the network needs them.
    """
    cfg = cfg or PreprocConfig()
    dt = cfg.dt
    acc = np.nan_to_num(np.asarray(acc, float))
    gyr = np.nan_to_num(np.asarray(gyr, float))
    an = np.linalg.norm(acc, axis=1)
    gn = np.linalg.norm(gyr, axis=1)

    f: dict[str, np.ndarray] = {}
    f["acc_mag"] = an
    f["gyr_mag"] = gn
    f["acc_vib"] = _ewm_std(an, cfg.vib_tau_s, dt)          # road/driveline energy
    f["gyr_vib"] = _ewm_std(gn, cfg.vib_tau_s, dt)
    f["acc_mag_slow"] = _ewm_mean(an, cfg.slow_tau_s, dt)
    f["gyr_mag_slow"] = _ewm_mean(gn, cfg.slow_tau_s, dt)
    k = max(1, int(round(cfg.jerk_lag_s / dt)))
    f["acc_jerk"] = np.concatenate([np.zeros(k), (an[k:] - an[:-k]) / (k * dt)])
    f["vib_rate"] = np.concatenate([np.zeros(k), f["acc_vib"][k:] - f["acc_vib"][:-k]])
    return f


#: named groups of input channels, selectable from the config
FEATURE_GROUPS: dict[str, list[str]] = {
    # the mandatory core: raw 6-axis IMU in the phone frame
    "imu6": ["ax", "ay", "az", "gx", "gy", "gz"],
    # causal summary statistics
    "derived": ["acc_mag", "gyr_mag", "acc_vib", "gyr_vib",
                "acc_mag_slow", "gyr_mag_slow", "acc_jerk", "vib_rate"],
    # output of the causal phone-to-vehicle alignment
    "aligned": ["a_fwd", "a_left", "a_up", "omega_up", "c_align_geo"],
    # optional handset channels of unproven value on this dataset
    "aux": ["mx", "my", "mz", "gravx", "gravy", "gravz"],
    # sampling health
    "timing": ["dt_norm"],
}


def build_channels(groups: list[str], table: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Stack the requested feature groups into an ``(N, C)`` array."""
    names: list[str] = []
    for g in groups:
        if g not in FEATURE_GROUPS:
            raise KeyError(f"unknown feature group {g!r}; have {sorted(FEATURE_GROUPS)}")
        names += FEATURE_GROUPS[g]
    missing = [c for c in names if c not in table]
    if missing:
        raise KeyError(f"channels missing from table: {missing}")
    X = np.column_stack([np.nan_to_num(np.asarray(table[c], float)) for c in names])
    return X.astype(np.float32), names


# --------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------

class Normaliser:
    """Per-channel standardisation with statistics fitted on training data only.

    Robust statistics (median and a scaled IQR) are used rather than mean/std so
    that the rare large transients this dataset contains — potholes, handling
    events — do not dominate the scale and squash everything else.
    """

    def __init__(self, center: np.ndarray | None = None, scale: np.ndarray | None = None,
                 names: list[str] | None = None):
        self.center = None if center is None else np.asarray(center, np.float32)
        self.scale = None if scale is None else np.asarray(scale, np.float32)
        self.names = names or []

    #: transformed values are clipped to this many robust sigmas
    CLIP = 20.0

    def fit(self, X: np.ndarray, names: list[str] | None = None) -> "Normaliser":
        """Fit centre and scale, guarding against degenerate channels.

        Some channels are constant almost everywhere -- ``dt_norm`` is exactly
        1.0 except on the rare dropped sample -- so their inter-quartile range is
        zero.  Dividing by a tiny floor then turns a single dropout into a
        feature of order 1e6, which drives the input condition number past 1e28.
        Closed-form ridge regression absorbs that; gradient descent does not, and
        it silently cost the statistical MLP baseline a third of its accuracy.

        The scale therefore falls back to the standard deviation when the IQR is
        degenerate, then to 1.0 for a genuinely constant channel (which maps it
        to zero and lets the model ignore it), and the transform clips to
        +/-``CLIP`` sigmas so no single anomalous sample can dominate a batch.
        """
        X = np.asarray(X, np.float64)
        med = np.nanmedian(X, axis=0)
        q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
        scale = (q3 - q1) / 1.349
        std = np.nanstd(X, axis=0)
        span = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
        # relative floor: a scale below 1e-3 of the channel's own range is noise
        degenerate = ~np.isfinite(scale) | (scale <= 1e-3 * np.maximum(span, 1e-12))
        scale = np.where(degenerate, std, scale)
        constant = ~np.isfinite(scale) | (scale <= 1e-9)
        scale = np.where(constant, 1.0, scale)
        self.center = med.astype(np.float32)
        self.scale = np.maximum(scale, 1e-6).astype(np.float32)
        self.degenerate = degenerate.astype(bool)
        if names:
            self.names = list(names)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center is None:
            raise RuntimeError("Normaliser has not been fitted")
        z = (np.asarray(X, np.float32) - self.center) / self.scale
        return np.clip(z, -self.CLIP, self.CLIP).astype(np.float32)

    def to_dict(self) -> dict:
        return {"center": self.center.tolist(), "scale": self.scale.tolist(),
                "names": self.names, "clip": self.CLIP}

    @classmethod
    def from_dict(cls, d: dict) -> "Normaliser":
        n = cls(np.array(d["center"], np.float32), np.array(d["scale"], np.float32),
                d.get("names", []))
        if "clip" in d:
            n.CLIP = float(d["clip"])
        return n
