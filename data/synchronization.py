"""Phone/vehicle stream synchronisation, gap segmentation and coupling QC.

IO-VNBD ships its trips as "synchronised", but an inertial cross-check shows
that is only partly true:

* the smartphone log can contain **recording gaps** of up to several minutes
  (the logging app restarts, and its uptime counter resets mid-file);
* a **residual time offset** of up to a few seconds survives on many trips;
* on some trips the smartphone stream is **decoupled** from the vehicle
  altogether (near-zero correlation between phone gyro and CAN yaw rate at any
  lag) — those rows carry vehicle labels that do not describe the phone's
  motion and would poison training.

This module turns a raw :class:`Trip` into a list of :class:`Segment` objects:
contiguous, gap-free, lag-corrected spans with an explicit coupling score, so
that only physically consistent data reaches the windower.

Nothing here looks into the future *of the model input*: the lag and coupling
statistics are trip-level preprocessing metadata computed offline from labels,
exactly like a calibration constant.  They are never model inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .io_vnbd_loader import Trip

__all__ = [
    "Segment", "SyncConfig", "segment_on_gaps", "estimate_lag",
    "coupling_scores", "build_segments",
]


@dataclass
class SyncConfig:
    nominal_dt: float = 0.1          # s, IO-VNBD logs at 10 Hz
    gap_factor: float = 1.5          # dt above this * nominal starts a new segment
    min_segment_s: float = 30.0      # discard shorter contiguous spans
    max_lag_s: float = 30.0          # search range for the residual time offset
    lag_min_segment_s: float = 120.0 # only estimate lag on spans at least this long
    coupling_window_s: float = 2.0   # window for the vibration/speed coupling stat
    yaw_good: float = 0.60           # coupling gates
    yaw_marginal: float = 0.35
    speed_good: float = 0.30
    speed_marginal: float = 0.15
    moving_ptp: float = 2.0          # m/s; below this a span counts as stationary
    moving_mean: float = 1.0         # m/s


@dataclass
class Segment:
    """A contiguous, lag-corrected, quality-scored span of one trip."""

    trip_id: str
    seg_idx: int
    group: str
    driver: str
    vehicle: str
    start: int                 # inclusive row index into the VEHICLE frame
    stop: int                  # exclusive; phone rows are start+lag .. stop+lag
    lag: int = 0               # samples the phone stream is advanced by
    duration_s: float = 0.0
    yaw_coupling: float = float("nan")
    speed_coupling: float = float("nan")
    mount_gain: float = float("nan")
    quality: str = "unknown"   # good | marginal | rejected
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.stop - self.start

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# gap segmentation
# --------------------------------------------------------------------------

def segment_on_gaps(t: np.ndarray, cfg: SyncConfig) -> list[tuple[int, int]]:
    """Split a timestamp vector into contiguous spans at gaps and time reversals.

    A gap is any interval longer than ``gap_factor * nominal_dt``.  Windows are
    never allowed to straddle one, because the samples either side are not
    ``nominal_dt`` apart and a causal model would silently see a jump.
    """
    t = np.asarray(t, dtype=float)
    if len(t) < 2:
        return []
    dt = np.diff(t)
    cut = np.flatnonzero((dt > cfg.gap_factor * cfg.nominal_dt) | (dt <= 0.0)) + 1
    bounds = np.concatenate(([0], cut, [len(t)]))
    min_n = int(round(cfg.min_segment_s / cfg.nominal_dt))
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= min_n]


# --------------------------------------------------------------------------
# residual lag
# --------------------------------------------------------------------------

def _zs(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=float))
    x = x - x.mean()
    return x / (x.std() + 1e-12)


def _fft_xcorr(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int, float]:
    """argmax_L corr(a[t+L], b[t]); positive L means ``b`` lags ``a``."""
    a, b = _zs(a), _zs(b)
    n = len(a)
    max_lag = int(min(max_lag, n // 4))
    if max_lag < 1:
        return 0, float("nan")
    N = 1 << int(np.ceil(np.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(a, N) * np.conj(np.fft.rfft(b, N)), N) / n
    cc = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    lags = np.arange(-max_lag, max_lag + 1)
    k = int(np.argmax(cc))
    return int(lags[k]), float(cc[k])


def _gyro_yaw_proxy(gyr: np.ndarray) -> np.ndarray:
    """Scalar yaw-rate proxy from a 3-axis gyro without knowing the mounting.

    A road vehicle's angular motion is dominated by yaw, so the principal
    component of the gyro signal is the vehicle's vertical axis expressed in
    whatever frame the handset reports.  Sign is arbitrary and is resolved by
    the caller.
    """
    G = np.nan_to_num(gyr - np.nanmean(gyr, axis=0))
    C = G.T @ G / max(1, len(G))
    _, V = np.linalg.eigh(C)
    return G @ V[:, -1]


def estimate_lag(gyr: np.ndarray, yaw_rate: np.ndarray, cfg: SyncConfig) -> tuple[int, float]:
    """Residual offset, in samples, between the phone and vehicle streams.

    Positive means the phone stream must be advanced (``phone[t + lag]`` lines
    up with ``vehicle[t]``).  Both signs of the gyro proxy are tried because
    its principal component has an arbitrary sign.
    """
    proxy = _gyro_yaw_proxy(gyr)
    max_lag = int(round(cfg.max_lag_s / cfg.nominal_dt))
    best = (0, -np.inf)
    for s in (1.0, -1.0):
        L, c = _fft_xcorr(s * proxy, yaw_rate, max_lag)
        if np.isfinite(c) and c > best[1]:
            best = (L, c)
    return int(best[0]), float(best[1])


def apply_lag(arr: np.ndarray, lag: int) -> np.ndarray:
    """Advance ``arr`` by ``lag`` samples, padding the tail with NaN."""
    arr = np.asarray(arr, dtype=float)
    out = np.full_like(arr, np.nan)
    n = len(arr)
    if lag == 0:
        return arr.copy()
    if lag > 0:
        if lag < n:
            out[: n - lag] = arr[lag:]
    else:
        if -lag < n:
            out[-lag:] = arr[: n + lag]
    return out


# --------------------------------------------------------------------------
# coupling quality
# --------------------------------------------------------------------------

def coupling_scores(acc: np.ndarray, gyr: np.ndarray, yaw_rate: np.ndarray,
                    v: np.ndarray, a_long: np.ndarray, cfg: SyncConfig) -> dict:
    """How strongly does this phone stream actually observe *this* vehicle?

    * ``yaw_coupling`` — correlation between the best linear combination of the
      three gyro axes and the CAN yaw rate.  Mount-orientation agnostic, so a
      low value means the handset is not rigidly observing the vehicle (or the
      streams are misaligned), not merely that it is mounted oddly.
    * ``speed_coupling`` — Spearman correlation between windowed accelerometer
      magnitude variability (road/driveline vibration) and CAN speed.  This
      survives a loose mount, where ``yaw_coupling`` degrades.
    * ``mount_gain`` — fraction of the vehicle's longitudinal acceleration that
      reaches the handset.  ~1 is a rigid cradle; << 1 is a compliant or loose
      mount and directly predicts how hard speed estimation will be.
    """
    out = {"yaw_coupling": float("nan"), "speed_coupling": float("nan"),
           "mount_gain": float("nan")}
    m = (np.isfinite(gyr).all(1) & np.isfinite(acc).all(1)
         & np.isfinite(yaw_rate) & np.isfinite(v) & np.isfinite(a_long))
    if m.sum() < 200:
        return out

    G, A = gyr[m], acc[m]
    yr, vv, al = yaw_rate[m], v[m], a_long[m]

    # yaw coupling: least-squares gyro -> CAN yaw rate
    try:
        w, *_ = np.linalg.lstsq(np.c_[G, np.ones(len(G))], yr, rcond=None)
        pred = np.c_[G, np.ones(len(G))] @ w
        if pred.std() > 1e-9 and yr.std() > 1e-9:
            out["yaw_coupling"] = float(np.corrcoef(yr, pred)[0, 1])
    except np.linalg.LinAlgError:
        pass

    # mount gain: least-squares accel -> CAN longitudinal acceleration
    try:
        Ad = A - A.mean(0)
        wa, *_ = np.linalg.lstsq(np.c_[Ad, np.ones(len(Ad))], al, rcond=None)
        out["mount_gain"] = float(np.linalg.norm(wa[:3]))
    except np.linalg.LinAlgError:
        pass

    # speed coupling: vibration energy vs speed, rank correlation
    W = max(4, int(round(cfg.coupling_window_s / cfg.nominal_dt)))
    an = np.linalg.norm(A, axis=1)
    vib = pd.Series(an).rolling(W, min_periods=W // 2).std().to_numpy()
    mm = np.isfinite(vib) & np.isfinite(vv)
    if mm.sum() > 200 and np.ptp(vv[mm]) > 0.5:
        rv = pd.Series(vv[mm]).rank().to_numpy()
        rb = pd.Series(vib[mm]).rank().to_numpy()
        if rv.std() > 1e-9 and rb.std() > 1e-9:
            out["speed_coupling"] = float(np.corrcoef(rv, rb)[0, 1])
    return out


def _grade(sc: dict, v: np.ndarray, cfg: SyncConfig) -> str:
    """Grade a span.

    A span in which the vehicle never really moves carries no yaw or vibration
    signal, so the coupling statistics are undefined — but its speed label
    (zero) is trivially correct and the span is genuinely useful for the
    stationary class.  Such spans get their own grade so that the amount of
    stationary data entering training stays controllable, rather than being
    silently rejected for failing a test that cannot apply to them.
    """
    vv = v[np.isfinite(v)]
    if vv.size == 0:
        return "rejected"
    if float(np.ptp(vv)) < cfg.moving_ptp and float(np.mean(vv)) < cfg.moving_mean:
        return "stationary"
    yaw, spd = sc["yaw_coupling"], sc["speed_coupling"]
    yaw = -np.inf if not np.isfinite(yaw) else yaw
    spd = -np.inf if not np.isfinite(spd) else spd
    if yaw >= cfg.yaw_good and spd >= cfg.speed_good:
        return "good"
    if yaw >= cfg.yaw_marginal and spd >= cfg.speed_marginal:
        return "marginal"
    return "rejected"


# --------------------------------------------------------------------------
# top level
# --------------------------------------------------------------------------

def build_segments(trip: Trip, cfg: SyncConfig | None = None) -> list[Segment]:
    """Segment, lag-correct and quality-score one trip.

    The lag is estimated on the longest eligible segment and applied to the
    whole trip: a single logger pair cannot plausibly drift by different
    amounts within one recording, and per-segment estimation on short spans is
    dominated by noise.
    """
    cfg = cfg or SyncConfig()
    ph, ve = trip.phone, trip.vehicle
    n = min(len(ph), len(ve))
    ph = ph.iloc[:n].reset_index(drop=True)
    ve = ve.iloc[:n].reset_index(drop=True)

    spans = segment_on_gaps(ph["t"].to_numpy(), cfg)
    if not spans:
        return []

    gyr_all = ph[["gx", "gy", "gz"]].to_numpy()
    acc_all = ph[["ax", "ay", "az"]].to_numpy()
    yaw_all = ve["yaw_rate"].to_numpy()
    v_all = ve["v_speed"].to_numpy()
    al_all = ve["a_long"].to_numpy()

    # --- fallback lag, from the longest sufficiently long span ---------------
    min_lag_n = int(round(cfg.lag_min_segment_s / cfg.nominal_dt))
    eligible = [s for s in spans if s[1] - s[0] >= min_lag_n]
    trip_lag, trip_corr = 0, float("nan")
    if eligible:
        a, b = max(eligible, key=lambda s: s[1] - s[0])
        trip_lag, trip_corr = estimate_lag(gyr_all[a:b], yaw_all[a:b], cfg)

    segs: list[Segment] = []
    min_n = int(round(cfg.min_segment_s / cfg.nominal_dt))
    for i, (a, b) in enumerate(spans):
        # A gap usually means the logging app restarted, and the phone/vehicle
        # offset can differ across restarts, so estimate the lag per segment
        # whenever the span is long enough to support it.
        if b - a >= min_lag_n:
            lag, lag_corr = estimate_lag(gyr_all[a:b], yaw_all[a:b], cfg)
            src = "segment"
        else:
            lag, lag_corr, src = trip_lag, trip_corr, "trip"

        # shift the phone side of this span only
        lo, hi = a + lag, b + lag
        lo_c, hi_c = max(0, lo), min(n, hi)
        # keep phone and vehicle the same length after clipping
        off_lo, off_hi = lo_c - lo, hi - hi_c
        va, vb = a + off_lo, b - off_hi
        if vb - va < min_n:
            continue
        acc_seg, gyr_seg = acc_all[lo_c:hi_c], gyr_all[lo_c:hi_c]
        sc = coupling_scores(acc_seg, gyr_seg, yaw_all[va:vb],
                             v_all[va:vb], al_all[va:vb], cfg)
        seg = Segment(
            trip_id=trip.ref.trip_id, seg_idx=i, group=trip.ref.group,
            driver=trip.ref.driver, vehicle=trip.ref.vehicle,
            start=va, stop=vb, lag=lag,
            duration_s=float(vb - va) * cfg.nominal_dt,
            yaw_coupling=sc["yaw_coupling"], speed_coupling=sc["speed_coupling"],
            mount_gain=sc["mount_gain"],
        )
        seg.quality = _grade(sc, v_all[va:vb], cfg)
        seg.notes.append(f"{src} lag {lag:+d} samples (corr {lag_corr:.3f})")
        if off_lo or off_hi:
            seg.notes.append("truncated by lag shift")
        segs.append(seg)
    return [s for s in segs if s.n >= min_n]
