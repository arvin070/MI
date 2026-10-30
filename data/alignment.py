"""Phone-to-vehicle frame estimation, alignment confidence and mount-change detection.

The handset sits in an unknown, drifting pose.  Everything here recovers the
vehicle axes from the raw inertial streams alone — no GNSS, no CAN, no fused
orientation channel — so the same code runs offline for labelling and online,
causally, on a phone.

Physical basis
--------------
Write the vehicle frame as right-handed ``(forward, left, up)``.

* ``up`` is the direction of the long-run mean of the specific force: over
  minutes of driving the vehicle's own acceleration averages out and only
  gravity is left.
* A road vehicle's angular motion is dominated by yaw, so the principal
  eigenvector of the gyroscope covariance is the vehicle's vertical axis *as
  expressed in the gyroscope's frame*.  IO-VNBD reports the accelerometer in a
  levelled frame and the gyroscope in the raw device frame (see the Phase 1
  report), so these two "vertical" directions are tracked **separately** and
  their disagreement is exposed as a feature rather than assumed to be zero.
* Cornering gives the remaining degree of freedom: the lateral specific force
  obeys ``a_left = v * omega_up`` with ``v >= 0``.  Regressing the horizontal
  specific force on the vertical angular rate therefore recovers ``left`` up to
  a sign, and ``forward = left x up`` completes the triad.
* The sign is fixed from the negative skew of longitudinal acceleration:
  braking is sharper and larger in magnitude than acceleration.  This is a
  statistical heuristic, so its measured accuracy is reported rather than
  assumed (see ``scripts/prepare_data.py`` output).

Causality
---------
:func:`online_alignment` uses exponentially-weighted statistics computed with
``pandas.DataFrame.ewm``, which is a strictly causal IIR filter: the estimate at
sample *t* depends only on samples <= *t*.  :func:`batch_alignment` is the
non-causal counterpart, used **only** to produce attitude-correction targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "AlignConfig", "AlignmentTrack", "batch_alignment", "online_alignment",
    "rotation_from_triad", "so3_log", "so3_exp", "geodesic_deg",
]


@dataclass
class AlignConfig:
    dt: float = 0.1
    grav_tau_s: float = 20.0      # gravity direction smoothing time constant
    cov_tau_s: float = 60.0       # gyro covariance / lateral regression memory
    fast_tau_s: float = 1.0       # short smoother used for change detection
    move_tau_s: float = 3.0       # window for the mount-change statistic
    warmup_s: float = 60.0        # confidence is held low before this much history
    drift_lag_s: float = 30.0     # lag for the axis-settling statistic
    drift_tol_deg: float = 15.0   # axis motion over that lag that zeroes confidence
    excite_min: float = 0.02      # rad/s, yaw-rate activity needed to identify `left`
    move_grav_deg: float = 12.0   # gravity swing that counts as a mount change
    move_gyro: float = 0.6        # rad/s, handling-level angular rate
    axis_update_s: float = 0.5    # cadence of the causal principal-axis update
    axis_alpha: float = 0.05      # power-iteration step per update
    vib_tau_s: float = 1.0        # vibration-energy smoother for the speed proxy
    vib_diff_s: float = 1.0       # lag of the vibration-energy difference
    sign_latch: float = 0.15      # |statistic| at which the forward sign is committed
    sign_warmup_s: float = 60.0   # minimum history before the sign may be committed
    move_reset: float = 0.5       # move_score above this re-opens the sign decision


# --------------------------------------------------------------------------
# small SO(3) helpers
# --------------------------------------------------------------------------

def so3_exp(r: np.ndarray) -> np.ndarray:
    """Rotation vector -> rotation matrix (batched over a leading axis)."""
    r = np.atleast_2d(np.asarray(r, dtype=float))
    th = np.linalg.norm(r, axis=-1, keepdims=True)
    small = th[..., 0] < 1e-8
    k = np.where(th > 1e-12, r / np.where(th > 1e-12, th, 1.0), 0.0)
    K = np.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s = np.sin(th)[..., None]
    c = np.cos(th)[..., None]
    R = np.eye(3) + s * K + (1 - c) * (K @ K)
    R[small] = np.eye(3)
    return R


def so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (batched over a leading axis)."""
    R = np.asarray(R, dtype=float)
    single = R.ndim == 2
    R = R.reshape(-1, 3, 3)
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(tr)
    w = np.stack([R[:, 2, 1] - R[:, 1, 2],
                  R[:, 0, 2] - R[:, 2, 0],
                  R[:, 1, 0] - R[:, 0, 1]], axis=-1)
    denom = 2.0 * np.sin(th)
    scale = np.where(np.abs(denom) > 1e-8, th / np.where(np.abs(denom) > 1e-8, denom, 1.0), 0.5)
    out = w * scale[:, None]
    return out[0] if single else out


def geodesic_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Geodesic angle on SO(3) between two rotations, in degrees."""
    Ra = np.asarray(Ra, float).reshape(-1, 3, 3)
    Rb = np.asarray(Rb, float).reshape(-1, 3, 3)
    dR = np.einsum("nij,nkj->nik", Ra, Rb)
    tr = np.clip((np.trace(dR, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(tr))


def rotation_from_triad(fwd: np.ndarray, left: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Assemble ``R_phone_to_vehicle`` whose rows are the vehicle axes.

    ``v_vehicle = R @ v_phone``.  The triad is re-orthonormalised by Gram-Schmidt
    so the result is a true rotation even when the inputs are noisy estimates.
    """
    fwd = np.atleast_2d(fwd).astype(float)
    left = np.atleast_2d(left).astype(float)
    up = np.atleast_2d(up).astype(float)
    u = up / (np.linalg.norm(up, axis=-1, keepdims=True) + 1e-12)
    l = left - np.sum(left * u, axis=-1, keepdims=True) * u
    l /= (np.linalg.norm(l, axis=-1, keepdims=True) + 1e-12)
    f = np.cross(l, u)
    f /= (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-12)
    return np.stack([f, l, u], axis=-2)


# --------------------------------------------------------------------------
# internals
# --------------------------------------------------------------------------

def _ewm(x: np.ndarray, tau_s: float, dt: float) -> np.ndarray:
    """Causal exponentially-weighted mean along axis 0."""
    span = max(2.0, 2.0 * tau_s / dt - 1.0)
    df = pd.DataFrame(np.atleast_2d(x.T).T if x.ndim > 1 else x[:, None])
    return df.ewm(span=span, adjust=False).mean().to_numpy()


def _sym_from_products(P: np.ndarray) -> np.ndarray:
    """(N,6) upper-triangular products -> (N,3,3) symmetric matrices."""
    N = len(P)
    M = np.empty((N, 3, 3))
    M[:, 0, 0], M[:, 1, 1], M[:, 2, 2] = P[:, 0], P[:, 1], P[:, 2]
    M[:, 0, 1] = M[:, 1, 0] = P[:, 3]
    M[:, 0, 2] = M[:, 2, 0] = P[:, 4]
    M[:, 1, 2] = M[:, 2, 1] = P[:, 5]
    return M


def _products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.column_stack([a[:, 0] * b[:, 0], a[:, 1] * b[:, 1], a[:, 2] * b[:, 2],
                            a[:, 0] * b[:, 1], a[:, 0] * b[:, 2], a[:, 1] * b[:, 2]])


def _top_eigvec(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Principal eigenvector and the eigenvalue gap ratio of a batch of 3x3 SPD matrices."""
    w, V = np.linalg.eigh(C)                       # ascending
    top = V[..., -1]
    gap = (w[..., -1] - w[..., -2]) / (w[..., -1] + 1e-12)
    return top, np.clip(gap, 0.0, 1.0)


def _fix_sign(v: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Flip each row of ``v`` so it lies in the same half-space as ``ref``."""
    s = np.sign(np.sum(v * ref, axis=-1, keepdims=True))
    s[s == 0] = 1.0
    return v * s


def _causal_principal_axis(C: np.ndarray, cfg: AlignConfig) -> np.ndarray:
    """Track the principal axis of a covariance stream causally and continuously.

    Taking ``eigh`` independently at every sample gives an eigenvector whose
    sign — and, when the top two eigenvalues are close, whose identity — jumps
    around; chaining the signs then locks in whatever the first few noisy
    samples suggested.  A damped power iteration anchored on the previous
    estimate is stable instead: the sign is inherited rather than re-derived,
    and the axis moves smoothly when the covariance rotates.

    The update runs every ``axis_update_s`` and is held between updates, which
    is ample for a quasi-static mount and keeps the sequential loop short.
    """
    n = len(C)
    step = max(1, int(round(cfg.axis_update_s / cfg.dt)))
    idx = np.arange(0, n, step)
    # Seeded from the very first covariance only, so no output depends on a
    # future sample.  The estimate is poor during the warm-up, which is exactly
    # what the warm-up ramp in ``c_align`` reports.
    _, V0 = np.linalg.eigh(C[0])
    u = V0[:, -1]
    out_idx = np.empty((len(idx), 3))
    a = float(np.clip(cfg.axis_alpha, 1e-4, 1.0))
    for j, i in enumerate(idx):
        y = C[i] @ u
        ny = np.linalg.norm(y)
        if ny > 1e-15:
            u = (1.0 - a) * u + a * (y / ny)
            nu = np.linalg.norm(u)
            if nu > 1e-15:
                u = u / nu
        out_idx[j] = u
    return out_idx[np.searchsorted(idx, np.arange(n), side="right") - 1]


def _latched_sign(stat: np.ndarray, reset: np.ndarray, cfg: AlignConfig) -> np.ndarray:
    """Commit the forward/backward sign once, per mount epoch.

    ``stat`` is a causal, expanding statistic whose sign indicates the axis
    direction (positive selects -1, negative selects +1).  A real deployment
    settles this during a short calibration and holds it until the handset is
    disturbed, rather than letting the axis flip sample by sample: before the
    statistic is confident enough the running sign is used, and afterwards the
    decision is held.  ``reset`` marks the start of a new epoch — a detected
    mount change, after which the axis must be re-derived.
    """
    n = len(stat)
    warm = int(round(cfg.sign_warmup_s / cfg.dt))
    running = np.where(stat > 0, -1.0, 1.0)
    out = running.copy()
    starts = np.flatnonzero(reset)
    epochs = np.concatenate([[0], starts, [n]])
    for a, b in zip(epochs[:-1], epochs[1:]):
        if b <= a:
            continue
        seg = stat[a:b]
        idx = np.flatnonzero((np.abs(seg) >= cfg.sign_latch)
                             & (np.arange(len(seg)) >= warm))
        if idx.size:
            k = int(idx[0])
            out[a + k: b] = running[a + k]
    return out


# --------------------------------------------------------------------------
# public estimators
# --------------------------------------------------------------------------

@dataclass
class AlignmentTrack:
    """Per-sample alignment state.

    ``R_acc`` maps a vector expressed in the **accelerometer** frame into the
    vehicle frame; ``up_gyro`` is the vehicle's vertical axis expressed in the
    **gyroscope** frame, and ``omega_up`` is the vehicle yaw rate recovered from
    the gyroscope with that axis.
    """

    R_acc: np.ndarray        # (N,3,3)
    up_acc: np.ndarray       # (N,3)
    left_acc: np.ndarray     # (N,3)
    fwd_acc: np.ndarray      # (N,3)
    up_gyro: np.ndarray      # (N,3)
    omega_up: np.ndarray     # (N,) rad/s, vehicle yaw rate seen by the handset
    a_fwd: np.ndarray        # (N,) m/s^2, gravity-removed longitudinal specific force
    a_left: np.ndarray       # (N,)
    a_up: np.ndarray         # (N,)
    c_align: np.ndarray      # (N,) in [0,1]
    excitation: np.ndarray   # (N,) yaw activity supporting the lateral axis
    grav_swing_deg: np.ndarray   # (N,) recent change in gravity direction
    frame_disagree_deg: np.ndarray  # (N,) angle(up_acc, up_gyro)
    move_score: np.ndarray   # (N,) in [0,1], handset-motion evidence
    axis_drift_deg: np.ndarray | None = None  # (N,) recent motion of up_gyro
    fwd_sign_conf: float = 0.0


def _core(acc: np.ndarray, gyr: np.ndarray, cfg: AlignConfig, causal: bool,
          ref_a_long: np.ndarray | None = None,
          ref_yaw_rate: np.ndarray | None = None) -> AlignmentTrack:
    n = len(acc)
    acc = np.nan_to_num(np.asarray(acc, float), nan=0.0)
    gyr = np.nan_to_num(np.asarray(gyr, float), nan=0.0)

    if causal:
        g_mean = _ewm(acc, cfg.grav_tau_s, cfg.dt)
        g_fast = _ewm(acc, cfg.fast_tau_s, cfg.dt)
        w_mean = _ewm(gyr, cfg.cov_tau_s, cfg.dt)
    else:
        g_mean = np.repeat(acc.mean(0, keepdims=True), n, axis=0)
        g_fast = _ewm(acc, cfg.fast_tau_s, cfg.dt)
        w_mean = np.repeat(gyr.mean(0, keepdims=True), n, axis=0)

    up_acc = g_mean / (np.linalg.norm(g_mean, axis=1, keepdims=True) + 1e-12)

    # ---- vehicle vertical in the gyro frame --------------------------------
    gc = gyr - w_mean
    if causal:
        C = _sym_from_products(_ewm(_products(gc, gc), cfg.cov_tau_s, cfg.dt))
    else:
        Cf = (gc.T @ gc) / max(1, n)
        C = np.repeat(Cf[None], n, axis=0)
    _, gyro_gap = _top_eigvec(C)
    if causal:
        up_gyro = _causal_principal_axis(C, cfg)
    else:
        up_gyro, _ = _top_eigvec(C)
        up_gyro = _fix_sign(up_gyro, up_gyro[-1][None])
    omega_up = np.sum(gc * up_gyro, axis=1)

    # ---- lateral axis in the accel frame -----------------------------------
    ah = acc - g_mean
    ah = ah - np.sum(ah * up_acc, axis=1, keepdims=True) * up_acc     # horizontal part
    if causal:
        Saa = _sym_from_products(_ewm(_products(ah, ah), cfg.cov_tau_s, cfg.dt))
        Saw = _ewm(ah * omega_up[:, None], cfg.cov_tau_s, cfg.dt)
    else:
        Saa = np.repeat(((ah.T @ ah) / max(1, n))[None], n, axis=0)
        Saw = np.repeat((ah * omega_up[:, None]).mean(0, keepdims=True), n, axis=0)
    reg = 1e-6 * np.trace(Saa, axis1=-2, axis2=-1)[:, None, None] * np.eye(3) + 1e-9 * np.eye(3)
    e = np.linalg.solve(Saa + reg, Saw[..., None])[..., 0]
    e = e - np.sum(e * up_acc, axis=1, keepdims=True) * up_acc
    en = np.linalg.norm(e, axis=1, keepdims=True)
    left = np.where(en > 1e-12, e / np.where(en > 1e-12, en, 1.0), np.array([0.0, 1.0, 0.0]))
    left = left - np.sum(left * up_acc, axis=1, keepdims=True) * up_acc
    left /= (np.linalg.norm(left, axis=1, keepdims=True) + 1e-12)
    fwd = np.cross(left, up_acc)
    fwd /= (np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-12)

    # ---- confidence and mount-change evidence ------------------------------
    up_fast = g_fast / (np.linalg.norm(g_fast, axis=1, keepdims=True) + 1e-12)
    cosang = np.clip(np.sum(up_fast * up_acc, axis=1), -1.0, 1.0)
    grav_swing = np.degrees(np.arccos(cosang))
    swing_s = pd.Series(grav_swing).ewm(
        span=max(2.0, 2 * cfg.move_tau_s / cfg.dt - 1), adjust=False).mean().to_numpy()

    frame_dis = np.degrees(np.arccos(np.clip(
        np.abs(np.sum(up_acc * up_gyro, axis=1)), 0.0, 1.0)))

    exc = pd.Series(np.abs(omega_up)).ewm(
        span=max(2.0, 2 * cfg.cov_tau_s / cfg.dt - 1), adjust=False).mean().to_numpy()

    gyro_mag = pd.Series(np.linalg.norm(gyr, axis=1)).ewm(
        span=max(2.0, 2 * cfg.move_tau_s / cfg.dt - 1), adjust=False).mean().to_numpy()

    # handset motion: the gravity direction swings *and* the angular rate is at
    # handling level.  Either alone is common in normal driving (potholes swing
    # gravity; roundabouts raise the gyro), the conjunction is not.
    move = (np.clip(swing_s / cfg.move_grav_deg, 0, 1)
            * np.clip(gyro_mag / cfg.move_gyro, 0, 1))
    move_score = np.clip(move, 0.0, 1.0)

    # ---- resolve the forward/backward sign ---------------------------------
    # Braking is sharper and larger in magnitude than acceleration, so the
    # longitudinal specific force is negatively skewed when `fwd` really points
    # forward.  The decision is made from a causal expanding skew and latched
    # per mount epoch; ``ref_a_long``/``ref_yaw_rate`` override it when building
    # labels, where the vehicle logger is available and the target must be exact.
    a_f_try = np.sum(ah * fwd, axis=1)
    if ref_a_long is not None:
        m = np.isfinite(ref_a_long) & np.isfinite(a_f_try)
        c = float(np.corrcoef(a_f_try[m], ref_a_long[m])[0, 1]) if m.sum() > 100 else 0.0
        sgn = np.full(n, -1.0 if c < 0 else 1.0)
        fwd_sign_conf = float(min(1.0, abs(c) * 3))
    elif causal:
        # Vibration energy rises with road speed, so its causal time difference
        # is a label-free proxy for longitudinal acceleration.  Correlating it
        # with the candidate forward axis identifies the sign far more reliably
        # than the braking-skew heuristic, which is swamped by the compliant
        # mount on this dataset.
        vib = pd.Series(np.linalg.norm(acc, axis=1)).ewm(
            span=max(2.0, 2 * cfg.vib_tau_s / cfg.dt - 1), adjust=False).std().to_numpy()
        vib = np.nan_to_num(vib)
        k = max(1, int(round(cfg.vib_diff_s / cfg.dt)))
        dvib = np.concatenate([np.zeros(k), vib[k:] - vib[:-k]])
        prod = pd.Series(np.nan_to_num(a_f_try * dvib)).expanding().mean().to_numpy()
        scale = (pd.Series(np.nan_to_num(a_f_try ** 2)).expanding().mean().to_numpy() ** 0.5
                 * pd.Series(np.nan_to_num(dvib ** 2)).expanding().mean().to_numpy() ** 0.5)
        stat = np.nan_to_num(prod / np.maximum(scale, 1e-12))
        stat[np.arange(n) < 30] = 0.0
        reset = np.zeros(n, dtype=bool)
        reset[1:] = (move_score[1:] >= cfg.move_reset) & (move_score[:-1] < cfg.move_reset)
        # a positive correlation between the candidate forward axis and the rise
        # in vibration energy means the axis points forward, hence the negation
        sgn = _latched_sign(-stat, reset, cfg)
        fwd_sign_conf = float(np.tanh(3 * abs(stat[-1])))
    else:
        sv = a_f_try[np.isfinite(a_f_try)]
        sk = float(np.mean(((sv - sv.mean()) / (sv.std() + 1e-12)) ** 3)) if sv.size > 100 else 0.0
        sgn = np.full(n, -1.0 if sk > 0 else 1.0)
        fwd_sign_conf = float(np.tanh(abs(sk)))

    fwd = fwd * sgn[:, None]
    left = left * sgn[:, None]
    up_gyro = up_gyro * sgn[:, None]
    omega_up = omega_up * sgn

    if ref_yaw_rate is not None:                  # labelling path: exact yaw sign
        m = np.isfinite(ref_yaw_rate) & np.isfinite(omega_up)
        if m.sum() > 100 and np.corrcoef(omega_up[m], ref_yaw_rate[m])[0, 1] < 0:
            up_gyro, omega_up = -up_gyro, -omega_up

    R_acc = rotation_from_triad(fwd, left, up_acc)
    a_fwd = np.sum(ah * fwd, axis=1)
    a_left = np.sum(ah * left, axis=1)
    a_up = np.sum((acc - g_mean) * up_acc, axis=1)

    # How far the vehicle-vertical estimate has moved over the recent past.  The
    # causal tracker needs a while to settle, and until it has, the alignment is
    # not trustworthy however stable the gravity vector looks.
    k = max(1, int(round(cfg.drift_lag_s / cfg.dt)))
    prev = np.vstack([np.repeat(up_gyro[:1], min(k, n), axis=0), up_gyro[:-k]])[:n]
    axis_drift = np.degrees(np.arccos(np.clip(np.abs(np.sum(up_gyro * prev, axis=1)), 0.0, 1.0)))
    axis_drift[:k] = 180.0                      # unsettled by construction
    c_axis = np.clip(1.0 - axis_drift / cfg.drift_tol_deg, 0.0, 1.0)

    warm = np.clip(np.arange(n) * cfg.dt / max(cfg.warmup_s, 1e-6), 0.0, 1.0)
    c_exc = np.clip(exc / max(cfg.excite_min, 1e-9), 0.0, 1.0)
    c_stab = np.clip(1.0 - swing_s / cfg.move_grav_deg, 0.0, 1.0)
    c_align = (warm * c_exc * c_stab * c_axis
               * np.clip(gyro_gap, 0.0, 1.0) * (1.0 - move_score))

    return AlignmentTrack(
        R_acc=R_acc, up_acc=up_acc, left_acc=left, fwd_acc=fwd,
        up_gyro=up_gyro, omega_up=omega_up,
        a_fwd=a_fwd, a_left=a_left, a_up=a_up,
        c_align=np.clip(c_align, 0.0, 1.0), excitation=exc,
        grav_swing_deg=swing_s, frame_disagree_deg=frame_dis,
        move_score=move_score, axis_drift_deg=axis_drift,
        fwd_sign_conf=fwd_sign_conf,
    )


def online_alignment(acc: np.ndarray, gyr: np.ndarray,
                     cfg: AlignConfig | None = None) -> AlignmentTrack:
    """Strictly causal alignment track — the estimate a phone could produce live.

    Every statistic is an exponentially-weighted or expanding function of past
    samples only, so ``track.X[t]`` depends on ``acc[:t+1]`` and ``gyr[:t+1]``.
    """
    return _core(acc, gyr, cfg or AlignConfig(), causal=True)


def batch_alignment(acc: np.ndarray, gyr: np.ndarray,
                    cfg: AlignConfig | None = None,
                    ref_a_long: np.ndarray | None = None,
                    ref_yaw_rate: np.ndarray | None = None) -> AlignmentTrack:
    """Non-causal alignment over a whole span, used **only** to build targets.

    Passing the vehicle logger's ``a_long`` and ``yaw_rate`` removes the sign
    ambiguity that the causal estimator has to guess, which is what makes this a
    valid attitude-correction reference.
    """
    return _core(acc, gyr, cfg or AlignConfig(), causal=False,
                 ref_a_long=ref_a_long, ref_yaw_rate=ref_yaw_rate)
