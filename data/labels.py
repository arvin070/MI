"""Target generation: speed, motion state, attitude correction and reliability.

Label sources, in order of trust:

1. **CAN indicated vehicle speed** — the speed target.  Phase 1 showed it agrees
   with a one-parameter model of the four wheel-speed sensors to a few cm/s.  No
   finite-differenced position is used anywhere.
2. **CAN dynamics** (longitudinal/lateral acceleration, yaw rate, brake state,
   steering, gear, handbrake) — the motion-state targets.
3. **Non-causal alignment over the whole segment** — the attitude-correction
   target, as the residual between what a causal on-phone estimator produces and
   what the full segment supports.
4. **Constructed proxies** — the reliability target, since IO-VNBD carries no
   reliability annotation.

Everything derived from a heuristic is marked as such here and in the reports.
Motion classes in particular are *rule-based*: the dataset has no manual motion
annotation, so the rules below define the task rather than approximate a human
label, and the confusion pairs they can plausibly get wrong (pothole vs rough
road, turning vs handset rotation, braking vs vibration) are exactly what the
evaluation focuses on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alignment import AlignmentTrack, so3_log

__all__ = ["LabelConfig", "MOTION_CLASSES", "N_MOTION", "motion_labels",
           "speed_labels", "attitude_targets", "reliability_targets"]

#: single-label motion taxonomy, resolved by the priority order in `motion_labels`
MOTION_CLASSES = [
    "stationary",       # 0
    "normal_driving",   # 1
    "acceleration",     # 2
    "braking",          # 3
    "turning",          # 4
    "rough_road",       # 5
    "pothole_bump",     # 6
    "phone_movement",   # 7
]
N_MOTION = len(MOTION_CLASSES)


@dataclass
class LabelConfig:
    dt: float = 0.1
    # --- speed ---
    stationary_v: float = 0.5          # m/s
    wheel_slip_tol: float = 1.5        # m/s disagreement that invalidates a label
    # --- longitudinal ---
    accel_thresh: float = 1.0          # m/s^2
    brake_thresh: float = -1.0         # m/s^2
    # --- lateral ---
    turn_thresh_dps: float = 10.0      # deg/s
    # --- road surface ---
    rough_pct: float = 90.0            # per-segment percentile of vertical vibration
    rough_min_s: float = 1.5           # sustained duration for "rough road"
    pothole_mad: float = 6.0           # robust z-score of vertical jerk for an impact
    pothole_max_s: float = 0.6         # impacts are short by definition
    # --- handset movement ---
    move_score_thresh: float = 0.45
    move_min_s: float = 0.5
    # --- reliability proxy weights (must sum to 1) ---
    w_sensor: float = 0.20
    w_sampling: float = 0.15
    w_align: float = 0.25
    w_mount: float = 0.15
    w_motion: float = 0.15
    w_device: float = 0.10


# --------------------------------------------------------------------------
# speed
# --------------------------------------------------------------------------

def speed_labels(vehicle: pd.DataFrame, wheel_radius: float,
                 cfg: LabelConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Forward speed target and a validity mask.

    A sample is invalidated when the CAN speed and the wheel-speed model
    disagree by more than ``wheel_slip_tol`` — wheel spin under hard
    acceleration, lock-up under braking, or a dropped CAN frame.  Those samples
    would otherwise teach the network a speed the vehicle did not have.
    """
    cfg = cfg or LabelConfig()
    v = vehicle["v_speed"].to_numpy(dtype=float)
    ws = vehicle[["ws_fl", "ws_fr", "ws_rl", "ws_rr"]].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        v_wheel = np.nanmean(ws, axis=1) * float(wheel_radius)
    valid = np.isfinite(v) & (v >= -0.1)
    disagree = np.abs(v - v_wheel)
    valid &= ~(np.isfinite(disagree) & (disagree > cfg.wheel_slip_tol))
    return np.clip(np.nan_to_num(v), 0.0, None), valid


# --------------------------------------------------------------------------
# motion state
# --------------------------------------------------------------------------

def _sustained(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Keep only runs of ``mask`` at least ``min_len`` samples long."""
    if min_len <= 1:
        return mask
    m = mask.astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    out = np.zeros_like(mask)
    for a, b in zip(starts, stops):
        if b - a >= min_len:
            out[a:b] = True
    return out


def _short_runs(mask: np.ndarray, max_len: int) -> np.ndarray:
    """Keep only runs of ``mask`` no longer than ``max_len`` samples."""
    m = mask.astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    out = np.zeros_like(mask)
    for a, b in zip(starts, stops):
        if b - a <= max_len:
            out[a:b] = True
    return out


def motion_labels(vehicle: pd.DataFrame, track: AlignmentTrack,
                  v: np.ndarray, cfg: LabelConfig | None = None) -> np.ndarray:
    """Single motion class per sample, resolved by a fixed priority order.

    Priority, highest first:

    ``phone_movement`` — the reading cannot be trusted at all, so it overrides
    everything else; ``pothole_bump`` — a short, violent impact; ``stationary``;
    ``turning``; ``braking``; ``acceleration``; ``rough_road``; and otherwise
    ``normal_driving``.  Turning outranks the longitudinal classes because a
    navigation filter needs the heading cue more urgently than the speed cue,
    and braking outranks acceleration because brake state is directly observed
    on the CAN bus while acceleration is inferred from a threshold.
    """
    cfg = cfg or LabelConfig()
    n = len(v)
    a_long = vehicle["a_long"].to_numpy(dtype=float)
    yaw = vehicle["yaw_rate"].to_numpy(dtype=float)
    brake = vehicle["brake_on"].to_numpy(dtype=float)
    bpress = vehicle["brake_pressure"].to_numpy(dtype=float)

    lab = np.full(n, 1, dtype=np.int64)          # default: normal_driving

    # --- road surface, from the handset's vertical channel -------------------
    a_up = np.nan_to_num(track.a_up)
    vib = pd.Series(np.abs(a_up)).rolling(
        max(3, int(round(1.0 / cfg.dt))), min_periods=1).mean().to_numpy()
    thr = float(np.nanpercentile(vib, cfg.rough_pct))
    rough = _sustained(vib > thr, int(round(cfg.rough_min_s / cfg.dt)))

    med = float(np.nanmedian(a_up))
    mad = float(np.nanmedian(np.abs(a_up - med))) + 1e-9
    impact = np.abs(a_up - med) > cfg.pothole_mad * 1.4826 * mad
    pothole = _short_runs(impact, int(round(cfg.pothole_max_s / cfg.dt)))

    # --- assignment, lowest priority first so later writes win ---------------
    lab[rough] = 5
    lab[np.isfinite(a_long) & (a_long > cfg.accel_thresh)] = 2
    braking = (np.isfinite(a_long) & (a_long < cfg.brake_thresh)) | \
              (np.nan_to_num(brake) > 0.5) | (np.nan_to_num(bpress) > 5.0)
    lab[braking] = 3
    lab[np.isfinite(yaw) & (np.abs(yaw) > cfg.turn_thresh_dps)] = 4
    lab[v < cfg.stationary_v] = 0
    lab[pothole] = 6
    moved = _sustained(np.nan_to_num(track.move_score) > cfg.move_score_thresh,
                       int(round(cfg.move_min_s / cfg.dt)))
    lab[moved] = 7
    return lab


# --------------------------------------------------------------------------
# attitude correction
# --------------------------------------------------------------------------

def attitude_targets(online: AlignmentTrack, ref: AlignmentTrack) -> np.ndarray:
    """Rotation-vector correction taking the causal estimate to the reference.

    Returned as ``(N, 3)`` in the **vehicle** frame, so the components are
    rotations about forward, left and up — i.e. ``(delta_roll, delta_pitch,
    delta_yaw)`` in radians.  Defined by ``R_ref = Exp(delta) @ R_online``, which
    is what a downstream filter needs to correct its own frame estimate.
    """
    R_res = np.einsum("nij,nkj->nik", ref.R_acc, online.R_acc)
    return so3_log(R_res).astype(np.float32)


# --------------------------------------------------------------------------
# reliability
# --------------------------------------------------------------------------

def _geo_mean(parts: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Weighted geometric mean of scores in [0,1]; 1 only if every part is 1."""
    tot = sum(w for _, w in parts)
    acc = np.zeros_like(parts[0][0], dtype=np.float64)
    for c, w in parts:
        acc += (w / tot) * np.log(np.clip(c, 1e-4, 1.0))
    return np.clip(np.exp(acc), 0.0, 1.0)


def reliability_targets(track: AlignmentTrack, att_err_rad: np.ndarray,
                        dt_series: np.ndarray, acc: np.ndarray, gyr: np.ndarray,
                        mount_gain: float, device_score: float,
                        corruption: dict | None = None,
                        cfg: LabelConfig | None = None) -> dict[str, np.ndarray]:
    """Construct the six reliability sub-scores and combine them.

    IO-VNBD has no reliability annotation, so the target is built from the
    factors that *cause* a smartphone motion estimate to go wrong.  Each part is
    a score in [0,1] and they are combined by a weighted geometric mean, so the
    result reaches 1 only when every factor is healthy and one bad factor cannot
    be averaged away by five good ones.

    ``C_align`` uses the *true* alignment error rather than the estimator's own
    optimism, which is what makes this supervision rather than a restatement of
    the input.  ``corruption`` carries the per-window ground truth of any
    synthetic degradation applied during training.
    """
    cfg = cfg or LabelConfig()
    n = len(att_err_rad)
    corruption = corruption or {}

    # C_sensor -- noise floor and saturation headroom
    an = np.linalg.norm(np.nan_to_num(acc), axis=1)
    hf = np.nan_to_num(pd.Series(an).diff().to_numpy())
    noise = pd.Series(np.abs(hf)).rolling(20, min_periods=5).median().to_numpy()
    noise = np.nan_to_num(noise, nan=0.0)
    c_sensor = np.clip(1.0 - noise / 2.0, 0.0, 1.0)
    clip_frac = ((np.abs(acc) > 76.0).any(axis=1) | (np.abs(gyr) > 34.0).any(axis=1))
    c_sensor = np.where(clip_frac, 0.05, c_sensor)
    c_sensor *= float(corruption.get("sensor_scale", 1.0))

    # C_sampling -- timing regularity and dropped samples
    dts = np.nan_to_num(dt_series, nan=cfg.dt)
    jitter = np.abs(dts - cfg.dt) / cfg.dt
    c_sampling = np.clip(1.0 - jitter, 0.0, 1.0)
    c_sampling *= float(corruption.get("sampling_scale", 1.0))

    # C_alignment -- (1+cos(error))/2, so 1 aligned, 0 at 180 degrees
    c_align = np.clip((1.0 + np.cos(np.clip(att_err_rad, -np.pi, np.pi))) / 2.0, 0.0, 1.0)

    # C_mount -- how much of the vehicle actually reaches the handset, and how
    # steady the mount is right now
    steady = np.clip(1.0 - np.nan_to_num(track.grav_swing_deg) / 15.0, 0.0, 1.0)
    c_mount = np.clip(float(mount_gain) / 0.35, 0.0, 1.0) * steady

    # C_motion -- disagreement between the vehicle's motion and the handset's.
    # ``move_score`` is exactly that quantity: it fires when the gravity
    # direction swings *and* the angular rate is at handling level, a
    # conjunction that driving alone does not produce (potholes swing gravity,
    # roundabouts raise the gyro, neither does both).  When the phone is moving
    # independently of the car, no amount of signal quality makes its reading
    # informative about the vehicle.
    c_motion = np.clip(1.0 - np.nan_to_num(track.move_score), 0.0, 1.0)

    # C_device -- per-device baseline (1.0 for the recording handset)
    c_device = np.full(n, float(np.clip(device_score, 0.0, 1.0)))

    parts = {
        "c_sensor": np.asarray(c_sensor, np.float64),
        "c_sampling": np.asarray(c_sampling, np.float64),
        "c_align": np.asarray(c_align, np.float64),
        "c_mount": np.broadcast_to(np.asarray(c_mount, np.float64), (n,)).copy(),
        "c_motion": np.asarray(c_motion, np.float64),
        "c_device": c_device,
    }
    weights = [cfg.w_sensor, cfg.w_sampling, cfg.w_align,
               cfg.w_mount, cfg.w_motion, cfg.w_device]
    parts["c_phone"] = _geo_mean(list(zip(parts.values(), weights)))
    return {k: v.astype(np.float32) for k, v in parts.items()}
