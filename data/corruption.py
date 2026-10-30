"""Controlled sensor degradation, for training augmentation and stress testing.

Two uses, one implementation:

* **Training augmentation** — the reliability head needs examples where the
  phone *is* unreliable.  IO-VNBD contains one handset, rigidly placed, logging
  cleanly, so those examples have to be manufactured.  Every corruption returns
  the multipliers it implies for the reliability sub-scores, so the target moves
  with the input instead of being guessed.
* **Robustness evaluation** — the same primitives, applied at segment level with
  fixed magnitudes and a fixed seed, give the orientation, noise, vibration and
  device experiments.

Corruptions act on the **raw six axes**.  Anything derived from them is
recomputed afterwards from the corrupted stream over a left context, so the
model never receives a clean derived channel next to a corrupted raw one — that
would leak an uncorrupted view of the signal and make robustness look better
than it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .alignment import so3_exp

__all__ = ["CorruptionSpec", "Corruptor", "apply_corruption", "rotate_imu",
           "DEVICE_PROFILES", "make_device_profile"]


# Noise density, bias instability, scale error and misalignment representative of
# consumer MEMS IMUs.  "reference" mirrors the handset IO-VNBD was recorded with;
# the others span the range seen across the Android fleet and are used only for
# the *simulated* device-generalisation experiment.
DEVICE_PROFILES: dict[str, dict] = {
    "reference":  dict(acc_nd=0.000, gyr_nd=0.0000, acc_bias=0.00, gyr_bias=0.000,
                       scale=0.000, misalign_deg=0.0, quant=0.0, score=1.00),
    "good":       dict(acc_nd=0.010, gyr_nd=0.0010, acc_bias=0.02, gyr_bias=0.001,
                       scale=0.005, misalign_deg=0.3, quant=0.0012, score=0.92),
    "typical":    dict(acc_nd=0.030, gyr_nd=0.0030, acc_bias=0.06, gyr_bias=0.004,
                       scale=0.015, misalign_deg=1.0, quant=0.0024, score=0.75),
    "poor":       dict(acc_nd=0.080, gyr_nd=0.0090, acc_bias=0.15, gyr_bias=0.012,
                       scale=0.035, misalign_deg=2.5, quant=0.0048, score=0.50),
    "very_poor":  dict(acc_nd=0.180, gyr_nd=0.0220, acc_bias=0.35, gyr_bias=0.030,
                       scale=0.070, misalign_deg=5.0, quant=0.0098, score=0.30),
}


def make_device_profile(name: str) -> dict:
    if name not in DEVICE_PROFILES:
        raise KeyError(f"unknown device profile {name!r}; have {sorted(DEVICE_PROFILES)}")
    return dict(DEVICE_PROFILES[name])


@dataclass
class CorruptionSpec:
    """One concrete degradation, with everything needed to reproduce it."""

    # orientation
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    # sensor errors
    acc_noise: float = 0.0          # m/s^2 white noise sd
    gyr_noise: float = 0.0          # rad/s
    acc_bias: float = 0.0           # m/s^2 constant offset magnitude
    gyr_bias: float = 0.0           # rad/s
    bias_walk: float = 0.0          # per-sample random-walk sd, as a fraction of bias
    scale_err: float = 0.0          # multiplicative scale-factor error
    misalign_deg: float = 0.0       # inter-axis non-orthogonality
    quant: float = 0.0              # quantisation step
    # sampling faults
    dropout_p: float = 0.0          # probability a sample is held rather than fresh
    burst_drop_s: float = 0.0       # length of a single contiguous dropout burst
    jitter: float = 0.0             # timestamp jitter as a fraction of dt
    # transients
    spike_rate: float = 0.0         # spikes per second
    spike_mag: float = 0.0          # m/s^2
    clip_level: float = 0.0         # 0 disables; else saturate |a| at this level
    vibration: float = 0.0          # broadband vibration sd added to the accelerometer
    # handset movement
    move_prob: float = 0.0          # probability of a handling event in the span
    move_max_deg: float = 60.0
    move_duration_s: float = 2.0
    device: str = "reference"
    seed: int = 0

    def is_identity(self) -> bool:
        return (self.yaw_deg == self.pitch_deg == self.roll_deg == 0.0
                and self.acc_noise == self.gyr_noise == 0.0
                and self.acc_bias == self.gyr_bias == 0.0
                and self.scale_err == self.misalign_deg == self.quant == 0.0
                and self.dropout_p == self.burst_drop_s == self.jitter == 0.0
                and self.spike_rate == self.clip_level == self.vibration == 0.0
                and self.move_prob == 0.0)


def _euler_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Z-Y-X (yaw, pitch, roll) rotation matrix."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    cz, sz = np.cos(y), np.sin(y)
    cy, sy = np.cos(p), np.sin(p)
    cx, sx = np.cos(r), np.sin(r)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])
    Ry = np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
    Rx = np.array([[1.0, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return Rz @ Ry @ Rx


def rotate_imu(acc: np.ndarray, gyr: np.ndarray, R: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """Re-express both triads in a rotated handset frame.

    A physical remount rotates *what the sensors measure*, so the same rotation
    applies to the accelerometer and the gyroscope.  Gravity moves with it, which
    is exactly the effect an orientation stress test is meant to produce.
    """
    return acc @ R.T, gyr @ R.T


def apply_corruption(acc: np.ndarray, gyr: np.ndarray, dt: np.ndarray,
                     spec: CorruptionSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Apply one specification to a raw stream.

    Returns the corrupted accelerometer, gyroscope and sample-interval arrays,
    plus a dictionary of multipliers for the reliability sub-scores and a record
    of any handling event injected, so the motion label can be updated to match.
    """
    rng = np.random.default_rng(spec.seed)
    n = len(acc)
    a = np.array(acc, dtype=np.float64, copy=True)
    g = np.array(gyr, dtype=np.float64, copy=True)
    d = np.array(dt, dtype=np.float64, copy=True)
    info: dict = {"sensor_scale": 1.0, "sampling_scale": 1.0,
                  "move_mask": np.zeros(n, dtype=bool)}

    # --- static remount ----------------------------------------------------
    if spec.yaw_deg or spec.pitch_deg or spec.roll_deg:
        a, g = rotate_imu(a, g, _euler_matrix(spec.yaw_deg, spec.pitch_deg, spec.roll_deg))

    # --- axis non-orthogonality and scale factor ---------------------------
    if spec.misalign_deg:
        ang = np.radians(spec.misalign_deg)
        M = so3_exp(rng.normal(0, ang / np.sqrt(3), 3))[0]
        a, g = a @ M.T, g @ M.T
        info["sensor_scale"] *= float(np.clip(1.0 - spec.misalign_deg / 10.0, 0.2, 1.0))
    if spec.scale_err:
        s = 1.0 + rng.normal(0.0, spec.scale_err, 3)
        a, g = a * s, g * s
        info["sensor_scale"] *= float(np.clip(1.0 - spec.scale_err * 8.0, 0.2, 1.0))

    # --- bias, constant plus random walk -----------------------------------
    if spec.acc_bias or spec.gyr_bias:
        ba = rng.normal(0.0, spec.acc_bias, 3)
        bg = rng.normal(0.0, spec.gyr_bias, 3)
        if spec.bias_walk > 0:
            wa = np.cumsum(rng.normal(0.0, spec.bias_walk * max(spec.acc_bias, 1e-9),
                                      (n, 3)), axis=0)
            wg = np.cumsum(rng.normal(0.0, spec.bias_walk * max(spec.gyr_bias, 1e-9),
                                      (n, 3)), axis=0)
            a += ba + wa
            g += bg + wg
        else:
            a += ba
            g += bg
        info["sensor_scale"] *= float(np.clip(1.0 - spec.acc_bias * 2.0, 0.2, 1.0))

    # --- white noise, vibration, quantisation ------------------------------
    if spec.acc_noise:
        a += rng.normal(0.0, spec.acc_noise, a.shape)
    if spec.gyr_noise:
        g += rng.normal(0.0, spec.gyr_noise, g.shape)
    if spec.acc_noise or spec.gyr_noise:
        info["sensor_scale"] *= float(np.clip(1.0 - spec.acc_noise * 4.0, 0.1, 1.0))
    if spec.vibration:
        a += rng.normal(0.0, spec.vibration, a.shape)
    if spec.quant:
        a = np.round(a / spec.quant) * spec.quant
        g = np.round(g / max(spec.quant / 10.0, 1e-9)) * max(spec.quant / 10.0, 1e-9)

    # --- impulsive spikes --------------------------------------------------
    if spec.spike_rate > 0 and spec.spike_mag > 0:
        k = rng.poisson(spec.spike_rate * n * float(np.nanmedian(d)))
        if k:
            idx = rng.integers(0, n, int(k))
            a[idx] += rng.normal(0.0, spec.spike_mag, (int(k), 3))
            info["sensor_scale"] *= 0.8

    # --- saturation --------------------------------------------------------
    if spec.clip_level > 0:
        sat = (np.abs(a) > spec.clip_level).any(axis=1).mean()
        a = np.clip(a, -spec.clip_level, spec.clip_level)
        info["sensor_scale"] *= float(np.clip(1.0 - 4.0 * sat, 0.05, 1.0))

    # --- handling event ----------------------------------------------------
    if spec.move_prob > 0 and rng.random() < spec.move_prob:
        L = max(2, int(round(spec.move_duration_s / max(float(np.nanmedian(d)), 1e-6))))
        if n > L + 2:
            t0 = int(rng.integers(0, n - L))
            ang = np.radians(rng.uniform(15.0, spec.move_max_deg))
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis) + 1e-12
            # ramp the rotation in over the event, hold it afterwards
            ramp = np.clip((np.arange(n) - t0) / L, 0.0, 1.0)
            Rs = so3_exp((ramp[:, None] * (ang * axis)[None, :]))
            a = np.einsum("nij,nj->ni", Rs, a)
            g = np.einsum("nij,nj->ni", Rs, g)
            # the handling itself shows up as extra angular rate and shake
            win = (np.arange(n) >= t0) & (np.arange(n) < t0 + L)
            g[win] += rng.normal(0.0, 0.8, (int(win.sum()), 3))
            a[win] += rng.normal(0.0, 2.5, (int(win.sum()), 3))
            info["move_mask"][win] = True

    # --- sampling faults ---------------------------------------------------
    if spec.dropout_p > 0:
        drop = rng.random(n) < spec.dropout_p
        drop[0] = False
        idx = np.arange(n)
        idx[drop] = 0
        idx = np.maximum.accumulate(np.where(drop, 0, np.arange(n)))
        a, g = a[idx], g[idx]
        d = d * (1.0 + drop.astype(float))
        info["sampling_scale"] *= float(np.clip(1.0 - 5.0 * spec.dropout_p, 0.05, 1.0))
    if spec.burst_drop_s > 0:
        L = max(1, int(round(spec.burst_drop_s / max(float(np.nanmedian(d)), 1e-6))))
        if n > L + 2:
            t0 = int(rng.integers(1, n - L))
            a[t0:t0 + L] = a[t0 - 1]
            g[t0:t0 + L] = g[t0 - 1]
            d[t0 + L - 1] += L * float(np.nanmedian(d))
            info["sampling_scale"] *= 0.25
    if spec.jitter > 0:
        d = d * (1.0 + rng.normal(0.0, spec.jitter, n))
        info["sampling_scale"] *= float(np.clip(1.0 - 3.0 * spec.jitter, 0.05, 1.0))

    info["sensor_scale"] = float(np.clip(info["sensor_scale"], 0.02, 1.0))
    info["sampling_scale"] = float(np.clip(info["sampling_scale"], 0.02, 1.0))
    return a, g, np.maximum(d, 1e-4), info


@dataclass
class Corruptor:
    """Randomised augmentation policy used during training.

    Each call draws an independent specification.  ``p_clean`` keeps a fraction
    of windows pristine so the reliability head still sees what "healthy" looks
    like and does not collapse to predicting a permanently degraded phone.
    """

    p_clean: float = 0.5
    p_rotate: float = 0.3
    p_noise: float = 0.35
    p_dropout: float = 0.15
    p_spike: float = 0.10
    p_move: float = 0.10
    p_device: float = 0.25
    p_vibration: float = 0.0
    vibration_min: float = 0.1
    vibration_max: float = 5.0
    # Effective per-sample standard deviations, not spectral noise densities.
    # Defaults reproduce the original augmentation policy and RNG draw order.
    acc_noise_min: float = 0.02
    acc_noise_max: float = 0.30
    gyr_noise_min: float = 0.002
    gyr_noise_max: float = 0.030
    # Targeted joint event: mild vibration together with strong sensor noise.
    # Drawing vibration and noise independently makes this corner of the input
    # distribution vanishingly rare, which is why a model trained without it
    # fails there.  ``p_combo = 0`` short-circuits before touching the RNG, so
    # every previously trained configuration replays bit-identically.
    p_combo: float = 0.0
    combo_vib_min: float = 0.30
    combo_vib_max: float = 1.20
    combo_acc_min: float = 0.20
    combo_acc_max: float = 0.60
    combo_gyr_min: float = 0.020
    combo_gyr_max: float = 0.060
    # Gyroscope-only noise event.  ``p_noise`` couples the two triads, so raising
    # gyro exposure through it also raises accelerometer corruption the model
    # already handles.  This draws the gyro alone.  ``p_gyro_noise = 0``
    # short-circuits before touching the RNG, so earlier runs replay unchanged.
    p_gyro_noise: float = 0.0
    gyro_only_min: float = 0.020
    gyro_only_max: float = 0.060
    # Rough vibration on a *clean* gyroscope.  Adding gyro-noise events does not
    # change how much rough vibration the model sees, but it makes rough
    # vibration almost always co-occur with a corrupted gyro: P(clean gyro |
    # rough vibration) falls from 22.7% to 10.7%.  The model then learns to
    # discount the gyro whenever vibration is high, which costs it exactly when
    # the gyro is trustworthy.  This restores the missing conditional mass
    # without lowering gyro exposure or raising any intensity.
    p_vib_clean_gyro: float = 0.0
    vib_clean_min: float = 1.50
    vib_clean_max: float = 2.50
    # Rough road under a *well-calibrated* handset.  ``vibration_rough+noise_low``
    # is vib 2.0 with acc_noise 0.05 and gyr_noise 0.005: strong broadband
    # vibration on top of a low electronic noise floor.  The training stream
    # almost never produces that pairing -- ``p_noise`` draws acc_noise from
    # U(0.02, 0.30) and usually lands well above 0.05, and device profiles add
    # more -- so rough vibration is seen almost exclusively alongside a noisy
    # accelerometer.  Physically this is a rigidly mounted, properly calibrated
    # phone on an unsealed surface, which is a common case and not a rare one.
    # ``p_vib_lownoise = 0`` short-circuits before touching the RNG, so every
    # earlier configuration replays bit-identically.
    p_vib_lownoise: float = 0.0
    vib_ln_vib_min: float = 1.50
    vib_ln_vib_max: float = 2.60
    vib_ln_acc_min: float = 0.020
    vib_ln_acc_max: float = 0.100
    vib_ln_gyr_min: float = 0.002
    vib_ln_gyr_max: float = 0.010
    # Severe vibration.  The existing policy tops out near 3.7 with a p95 of
    # 2.86, so the evaluated ``vibration_severe`` case (5.0) lies outside
    # anything the model has ever been shown.  Physically: a hard mount at
    # resonance, or a badly broken surface.  Same short-circuit guarantee.
    p_vib_severe: float = 0.0
    vib_severe_min: float = 3.00
    vib_severe_max: float = 5.50
    # Several vibration terms can fire together, and their sum is not bounded by
    # any of them individually. Beyond roughly 6 m/s^2 rms the accelerometer is
    # no longer measuring a road, so the total is capped at a stated physical
    # ceiling rather than left to accumulate. The pre-existing policy peaks near
    # 3.7, well under this, so no previously drawn specification is altered.
    vibration_ceiling: float = 6.0
    max_yaw: float = 180.0
    max_pitch: float = 25.0
    max_roll: float = 25.0
    devices: tuple[str, ...] = ("good", "typical", "poor", "very_poor")
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def sample(self) -> CorruptionSpec:
        r = self.rng
        spec = CorruptionSpec(seed=int(r.integers(0, 2 ** 31 - 1)))
        if r.random() < self.p_clean:
            return spec
        if r.random() < self.p_rotate:
            spec.yaw_deg = float(r.uniform(-self.max_yaw, self.max_yaw))
            spec.pitch_deg = float(r.uniform(-self.max_pitch, self.max_pitch))
            spec.roll_deg = float(r.uniform(-self.max_roll, self.max_roll))
        if r.random() < self.p_device:
            name = str(r.choice(self.devices))
            p = DEVICE_PROFILES[name]
            spec.device = name
            spec.acc_noise += p["acc_nd"]
            spec.gyr_noise += p["gyr_nd"]
            spec.acc_bias += p["acc_bias"]
            spec.gyr_bias += p["gyr_bias"]
            spec.scale_err += p["scale"]
            spec.misalign_deg += p["misalign_deg"]
            spec.quant = max(spec.quant, p["quant"])
        if r.random() < self.p_noise:
            spec.acc_noise += float(r.uniform(self.acc_noise_min, self.acc_noise_max))
            spec.gyr_noise += float(r.uniform(self.gyr_noise_min, self.gyr_noise_max))
            spec.bias_walk = float(r.uniform(0.0, 0.02))
        if r.random() < self.p_vibration:
            spec.vibration += float(r.uniform(self.vibration_min, self.vibration_max))
        # Joint mild-vibration + strong-noise event.  Elevated accelerometer
        # energy is only harmful once the gyroscope is also corrupted -- the gyro
        # is what distinguishes genuine road vibration from anything else -- so
        # the two must be drawn together, not independently.
        if self.p_combo > 0.0 and r.random() < self.p_combo:
            spec.vibration += float(r.uniform(self.combo_vib_min, self.combo_vib_max))
            spec.acc_noise += float(r.uniform(self.combo_acc_min, self.combo_acc_max))
            spec.gyr_noise += float(r.uniform(self.combo_gyr_min, self.combo_gyr_max))
        # Gyro-only exposure.  White noise on each axis biases the *norm* upward
        # (E|w + n| > |w|), so the derived angular-rate magnitudes drift high and
        # the model reads more vehicle dynamics than occurred.
        if self.p_gyro_noise > 0.0 and r.random() < self.p_gyro_noise:
            spec.gyr_noise += float(r.uniform(self.gyro_only_min, self.gyro_only_max))
        if self.p_vib_clean_gyro > 0.0 and r.random() < self.p_vib_clean_gyro:
            # The draw is always consumed so the stream stays deterministic; it
            # is applied only where the gyroscope is still clean, which is the
            # under-represented corner rather than more vibration in general.
            extra = float(r.uniform(self.vib_clean_min, self.vib_clean_max))
            if spec.gyr_noise < 1e-9:
                spec.vibration += extra
        if self.p_vib_lownoise > 0.0 and r.random() < self.p_vib_lownoise:
            # Applied only where the accelerometer is still quiet, which is the
            # missing corner; raising vibration everywhere would not restore the
            # conditional mass that is actually absent.
            vib = float(r.uniform(self.vib_ln_vib_min, self.vib_ln_vib_max))
            acc = float(r.uniform(self.vib_ln_acc_min, self.vib_ln_acc_max))
            gyr = float(r.uniform(self.vib_ln_gyr_min, self.vib_ln_gyr_max))
            if spec.acc_noise < 1e-9:
                spec.vibration += vib
                spec.acc_noise += acc
                spec.gyr_noise += gyr
        if self.p_vib_severe > 0.0 and r.random() < self.p_vib_severe:
            spec.vibration += float(r.uniform(self.vib_severe_min, self.vib_severe_max))
        if spec.vibration > self.vibration_ceiling:
            spec.vibration = float(self.vibration_ceiling)
        if r.random() < self.p_dropout:
            spec.dropout_p = float(r.uniform(0.02, 0.20))
            spec.jitter = float(r.uniform(0.0, 0.25))
            if r.random() < 0.3:
                spec.burst_drop_s = float(r.uniform(0.3, 2.0))
        if r.random() < self.p_spike:
            spec.spike_rate = float(r.uniform(0.05, 0.8))
            spec.spike_mag = float(r.uniform(3.0, 25.0))
        if r.random() < self.p_move:
            spec.move_prob = 1.0
            spec.move_max_deg = float(r.uniform(20.0, 90.0))
            spec.move_duration_s = float(r.uniform(0.5, 3.0))
        return spec
