"""Stage 12 — deterministic replay harness.

One generator drives every scenario in the Stage-12 matrix. It produces a
ground-truth trajectory analytically, derives the IMU a device would have
measured on that trajectory, and synthesises GNSS with whatever pathology the
scenario calls for. Because truth is generated rather than estimated, position
error is a measurement and not a self-assessment.

Coordinates here are simulated test truth. They are not survey data and are
never presented as such.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from deploy.gate import GateState
from deploy.pipeline import PipelineOutput
from fusion import IMUSample, PositionFusion
from fusion.contracts import Position, PositionQuality, PositionSource, to_position
from maps.location import EARTH_R, FixSource, LocationFix

T0 = 1_700_000_000.0
LAT0, LON0 = 52.6300, -1.1300          # inside the Stage-11 region
G = 9.80665


def _quality(t, state=GateState.RELIABLE, flags=0):
    return PipelineOutput(t, 0, 5.0, 1.0, state, state, state, flags=flags)


def _fix(t, e, n, accuracy, speed, heading):
    return LocationFix(LAT0 + math.degrees(n / EARTH_R),
                       LON0 + math.degrees(e / (EARTH_R * math.cos(math.radians(LAT0)))),
                       t, speed_mps=speed, heading_deg=heading,
                       accuracy_m=accuracy, source=FixSource.GNSS)


@dataclass
class Profile:
    """One scenario. Every field is an explicit, deterministic perturbation."""

    name: str
    motion: str = "driving"              # stationary|walking|driving|accel|decel|turns
    duration_s: float = 100.0
    hz: float = 10.0
    gnss_hz: float = 1.0
    gnss_sigma_m: float = 3.0
    outages: list = field(default_factory=list)    # [(t0, t1), ...]
    noisy: list = field(default_factory=list)      # windows of inflated sigma
    noisy_sigma_m: float = 15.0
    jump_at: float | None = None                   # gross error, honest accuracy
    jump_m: float = 300.0
    stale_at: float | None = None                  # fix delivered with a stale stamp
    stale_age_s: float = 8.0
    gyro_bad: list = field(default_factory=list)
    acc_bad: list = field(default_factory=list)
    mag_bad: list = field(default_factory=list)
    imu_gaps: list = field(default_factory=list)   # no IMU delivered at all
    drop_imu_frac: float = 0.0                     # randomly missing samples
    vibration: float = 0.0                         # extra accelerometer noise
    g2_state: GateState = GateState.RELIABLE
    g2_bad: list = field(default_factory=list)     # windows where G2 is UNRELIABLE
    #: When False, a corrupted sensor does NOT drive the quality state. That is
    #: the dangerous case worth testing on its own: degradation Module 3 misses.
    gate_sees_degradation: bool = True
    seed: int = 2026


def _kinematics(kind: str, t: float):
    """Analytic speed, along-track acceleration, heading and heading rate."""
    if kind == "stationary":
        return 0.0, 0.0, 0.0, 0.0
    if kind == "walking":
        return 1.4, 0.0, 0.2 * math.sin(t / 15), 0.2 / 15 * math.cos(t / 15)
    if kind == "accel":
        s = min(30.0, 1.5 * t)
        return s, (1.5 if s < 30.0 else 0.0), 0.0, 0.0
    if kind == "decel":
        s = max(0.0, 28.0 - 1.4 * t)
        return s, (-1.4 if s > 0.0 else 0.0), 0.0, 0.0
    if kind == "turns":
        h = 0.9 * math.sin(t / 8)
        return 11.0, 0.0, h, 0.9 / 8 * math.cos(t / 8)
    # driving
    return (12 + 3 * math.sin(t / 12), 0.25 * math.cos(t / 12),
            0.2 * math.sin(t / 15), 0.2 / 15 * math.cos(t / 15))


def _in(windows, t) -> bool:
    return any(a <= t < b for a, b in windows)


@dataclass
class Replay:
    positions: list                       # Position contract, one per step
    truth_en: np.ndarray                  # (N, 2) east/north metres
    truth_speed: np.ndarray
    truth_heading_deg: np.ndarray
    times: np.ndarray
    gnss_sent: int
    gnss_in_outage: int
    engine: PositionFusion


def replay(p: Profile) -> Replay:
    rng = np.random.default_rng(p.seed)
    eng = PositionFusion()
    dt = 1.0 / p.hz
    n = int(p.duration_s * p.hz) + 1
    gnss_every = max(1, int(round(p.hz / p.gnss_hz)))

    truth = np.zeros(2)
    T, S, H, TS, POS = [], [], [], [], []
    sent = 0

    for i in range(n):
        t = i * dt
        speed, dv, h, dh = _kinematics(p.motion, t)
        v = speed * np.array([math.sin(h), math.cos(h)])
        a = (dv * np.array([math.sin(h), math.cos(h)])
             + speed * dh * np.array([math.cos(h), -math.sin(h)]))
        if i:
            truth = truth + v * dt

        # body-frame IMU on that trajectory, with a small fixed bias
        R = np.array([[math.sin(h), -math.cos(h), 0.0],
                      [math.cos(h), math.sin(h), 0.0], [0.0, 0.0, 1.0]])
        acc_sigma = 0.03 + p.vibration
        acc = R.T @ np.r_[a, G] + rng.normal(0, acc_sigma, 3) + np.array([.015, -.01, .005])
        gyr = np.array([0.0, 0.0, -dh + .001]) + rng.normal(0, .0005, 3)
        mag = R.T @ np.array([0.0, 22.0, -40.0]) + rng.normal(0, .15, 3)

        if _in(p.acc_bad, t):
            acc = acc + rng.normal(0, 4.0, 3)
        if _in(p.gyro_bad, t):
            gyr = gyr + rng.normal(0, 0.5, 3)
        mag_trusted = not _in(p.mag_bad, t)
        if not mag_trusted:
            mag = mag + np.array([60.0, -40.0, 25.0])

        g2 = p.g2_state
        if _in(p.g2_bad, t):
            g2 = GateState.UNRELIABLE
        if p.gate_sees_degradation and (_in(p.gyro_bad, t) or _in(p.acc_bad, t)):
            g2 = GateState.INVALID

        if _in(p.imu_gaps, t):
            eng.tick(T0 + t)                      # clock advances; no measurement
        elif p.drop_imu_frac and rng.random() < p.drop_imu_frac:
            eng.tick(T0 + t)
        else:
            eng.push_imu(IMUSample(T0 + t, acc, gyr, _quality(T0 + t, g2), True,
                                   mag, mag_trusted, 0.0, True))

        # GNSS
        if i % gnss_every == 0 and not _in(p.outages, t):
            sigma = p.noisy_sigma_m if _in(p.noisy, t) else p.gnss_sigma_m
            z = truth + rng.normal(0, sigma, 2)
            adv = sigma * math.sqrt(2.0)
            stamp = T0 + t
            if p.jump_at is not None and abs(t - p.jump_at) < dt / 2:
                z = z + p.jump_m          # gross error, honestly-advertised accuracy
                adv = p.gnss_sigma_m * math.sqrt(2.0)
            if p.stale_at is not None and abs(t - p.stale_at) < dt / 2:
                stamp = T0 + t - p.stale_age_s
            eng.push_gnss(_fix(stamp, z[0], z[1], adv,
                               max(0.0, speed + rng.normal(0, .15)),
                               math.degrees(h) % 360), now=T0 + t)
            sent += 1

        POS.append(to_position(eng.output()))
        T.append(t)
        S.append(speed)
        H.append(math.degrees(h) % 360)
        TS.append(truth.copy())

    return Replay(POS, np.array(TS), np.array(S), np.array(H), np.array(T),
                  sent, 0, eng)


def errors(r: Replay, mask=None):
    """Horizontal error in metres against truth, for steps that have a position."""
    est, tru, idx = [], [], []
    for k, pos in enumerate(r.positions):
        if mask is not None and not mask[k]:
            continue
        if not pos.has_position:
            continue
        e = (math.radians(pos.longitude - LON0) * EARTH_R
             * math.cos(math.radians(LAT0)))
        nn = math.radians(pos.latitude - LAT0) * EARTH_R
        est.append((e, nn))
        tru.append(r.truth_en[k])
        idx.append(k)
    if not est:
        return np.zeros(0), np.zeros(0, dtype=int)
    d = np.linalg.norm(np.array(est) - np.array(tru), axis=1)
    return d, np.array(idx)
