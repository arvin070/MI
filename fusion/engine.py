"""Causal local ENU inertial / GNSS fusion. No network or map feedback.

All events share UTC seconds and arrive in nondecreasing order. IMU units:
body-frame specific force m/s² (gravity included), rad/s, calibrated µT.
R maps a right-handed body frame into ENU. Magnetometer needs supplied true
north declination; it is never assumed to be calibrated or magnetically clean.
"""
from dataclasses import dataclass
from enum import Enum
import math
import numpy as np

from deploy.gate import GateState
from deploy.pipeline import PipelineOutput, SampleFlag
from maps.location import EARTH_R, FixSource, LocationFix

G = 9.80665


class FusionState(str, Enum):
    GNSS = 'GNSS'
    FUSED = 'FUSED'
    DEAD_RECKONING = 'DEAD_RECKONING'
    DEGRADED = 'DEGRADED'
    UNAVAILABLE = 'UNAVAILABLE'


@dataclass(frozen=True)
class IMUSample:
    t: float
    acc: np.ndarray
    gyro: np.ndarray
    quality: PipelineOutput
    calibration_valid: bool
    mag: np.ndarray | None = None
    mag_trusted: bool = False
    declination_deg: float | None = None
    common_frame_verified: bool = False


@dataclass(frozen=True)
class FusionOutput:
    timestamp: float
    state: FusionState
    fix: LocationFix | None
    covariance_en: np.ndarray | None
    radius95_m: float | None
    heading_deg: float | None
    heading_sigma_deg: float | None
    gnss_age_s: float | None
    reasons: tuple[str, ...]
    correction_m: float = 0.0


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation(v):
    a = float(np.linalg.norm(v))
    k = skew(v)
    return np.eye(3) + (math.sin(a)/a if a > 1e-9 else 1.)*k + \
        ((1-math.cos(a))/a**2 if a > 1e-6 else .5)*(k@k)


class PositionFusion:
    """Six-state Kalman filter [east,north,vE,vN,bE,bN].

    GNSS position/velocity updates use Joseph covariance and a 2-D innovation
    gate. Bias states retain uncertainty across recovery; no silent reinitialise.
    Accelerometer/gyro complementary attitude supplies horizontal acceleration.
    Missing attitude means constant-velocity coasting with inflated uncertainty.
    A separate outage floor covers correlated heading and unmodelled biases.
    Limits are engineering assumptions, not a navigation accuracy guarantee.
    """
    def __init__(self):
        self.t = None
        self.origin = None
        self.x = np.zeros(6)
        self.P = np.diag([100., 100., 100., 100., .25, .25])
        self.R = None
        self.heading_var = math.radians(30)**2
        self.last_imu = None
        self.last_gnss = None
        self.last_seen_gnss = None
        self.accepted_gnss = None
        self.imu_good = False
        self.used_imu = False
        self.outage_floor = 0.
        self.reasons = []
        self.correction = 0.
        self.events = []

    def _note(self, reason):
        self.reasons.append(reason)
        self.events.append({'timestamp': self.t, 'reason': reason})
        del self.events[:-200]

    def _advance(self, t, acceleration=None, good=False):
        if not np.isfinite(t) or t <= 0:
            raise ValueError('timestamp must be finite positive UTC seconds')
        if self.t is not None and t < self.t:
            raise ValueError('out-of-order event; filter unchanged')
        self.reasons = []
        self.correction = 0.
        dt = 0. if self.t is None else t-self.t
        self.t = float(t)
        if dt == 0 or self.origin is None:
            return
        # Never integrate a current IMU sample across a missing interval.
        if dt > .5:
            good = False
            self.imu_good = False
            self.R = None
            self._note('timestamp_gap: attitude invalidated, velocity coast')
        if dt > 300:
            # No useful local prediction after this gap; retain anchor/covariance
            # and expose unavailable until a measured fix can constrain it.
            self._note('long_gap')
        a = np.asarray(acceleration) if good else np.zeros(2)
        F = np.eye(6)
        F[:2, 2:4] = np.eye(2)*dt
        B = np.zeros((6, 2))
        B[:2] = np.eye(2)*(.5*dt*dt)
        B[2:4] = np.eye(2)*dt
        if good:
            F[:4, 4:6] = -B[:4]
        self.x = F@self.x + B@a
        noise = .8 if good else 4.
        # White acceleration spectral density plus persistent bias random walk.
        Q = np.zeros((6, 6))
        Q[:2, :2] = np.eye(2)*noise**2*dt**3/3
        Q[:2, 2:4] = Q[2:4, :2] = np.eye(2)*noise**2*dt**2/2
        Q[2:4, 2:4] = np.eye(2)*noise**2*dt
        Q[4:6, 4:6] = np.eye(2)*.0025*dt
        self.P = F@self.P@F.T + Q
        self.heading_var += math.radians(1 if good else 5)**2*dt
        age = t-self.last_gnss if self.last_gnss is not None else 0
        speed = np.linalg.norm(self.x[2:4])
        self.outage_floor = max(self.outage_floor,
            (.03*age**2)**2 + (speed*age*min(1., math.sqrt(self.heading_var)))**2)

    def _update(self, z, H, V, gate=True):
        innovation = z-H@self.x
        S = H@self.P@H.T+V
        nis = float(innovation@np.linalg.solve(S, innovation))
        if gate and nis > 13.82:  # 99.9% chi-square, two dimensions
            self._note(f'innovation_rejected: NIS={nis:.3f}')
            return False
        K = np.linalg.solve(S, H@self.P).T
        self.x += K@innovation
        A = np.eye(6)-K@H
        self.P = A@self.P@A.T+K@V@K.T
        self.P = (self.P+self.P.T)/2
        return True

    def _attitude(self, s, dt):
        a = np.asarray(s.acc, float)
        g = np.asarray(s.gyro, float)
        an = np.linalg.norm(a)
        gravity_ok = abs(an-G) < .6
        mag_ok = (s.mag_trusted and s.mag is not None and
                  s.declination_deg is not None and np.isfinite(s.declination_deg))
        m = np.asarray(s.mag, float) if s.mag is not None else np.zeros(3)
        mag_ok = mag_ok and m.shape == (3,) and np.isfinite(m).all() and 10 < np.linalg.norm(m) < 100
        measured = None
        if gravity_ok and mag_ok:
            up = a/an
            north = m-up*np.dot(m, up)
            if np.linalg.norm(north) > 5:
                north /= np.linalg.norm(north)
                east = np.cross(north, up)
                magnetic = np.vstack([east, north, up])
                measured = rotation([0, 0, -math.radians(s.declination_deg)])@magnetic
        if self.R is None:
            if measured is None:
                self._note('absolute_attitude_unavailable')
                return None
            self.R = measured
            self.heading_var = math.radians(15)**2
        else:
            self.R = self.R@rotation(g*dt)
            stationary = (self.accepted_gnss is not None and
                          self.accepted_gnss.speed_mps is not None and
                          self.accepted_gnss.speed_mps < .3 and
                          0 <= s.t-self.accepted_gnss.timestamp <= 2.)
            # Specific force is not gravity during translation. Use the existing
            # receiver's standstill evidence; do not create a duplicate detector.
            if gravity_ok and stationary:
                predicted_up = self.R.T@np.array([0., 0., 1.])
                error = np.cross(a/an, predicted_up)
                self.R = self.R@rotation(error*min(.1, dt*.5))
            if mag_ok:
                # Tilt compensation from gyro-propagated attitude, not current
                # acceleration (which may contain sustained vehicle motion).
                mw = self.R@m
                if np.linalg.norm(mw[:2]) > 5:
                    yaw_error = math.atan2(mw[0], mw[1])-math.radians(s.declination_deg)
                    yaw_error = (yaw_error+math.pi)%(2*math.pi)-math.pi
                    self.R = rotation([0, 0, yaw_error*min(.1, dt*.3)])@self.R
                    self.heading_var = max(math.radians(10)**2, self.heading_var*(1-min(.1, dt*.3)))
            # Keep orthonormal after long runs.
            u, _, v = np.linalg.svd(self.R)
            self.R = u@v
        return (self.R@a)[:2]

    def push_imu(self, s: IMUSample):
        if self.last_imu is not None and s.t <= self.last_imu:
            raise ValueError('duplicate/out-of-order IMU; filter unchanged')
        if not np.isfinite(s.t) or s.t <= 0 or (self.t is not None and s.t < self.t):
            raise ValueError('invalid/out-of-order IMU; filter unchanged')
        dt = 0 if self.last_imu is None else s.t-self.last_imu
        q = s.quality
        a, g = np.asarray(s.acc), np.asarray(s.gyro)
        valid = (a.shape == (3,) and g.shape == (3,) and
                 np.isfinite(a).all() and np.isfinite(g).all() and
                 np.max(np.abs(a)) <= 160 and np.max(np.abs(g)) <= 35)
        quality_ok = (q.state == GateState.RELIABLE and
                      not q.flags & (SampleFlag.DROPPED | SampleFlag.GAP | SampleFlag.RESET) and
                      np.isfinite(q.t) and 0 <= s.t-q.t <= .3)
        event_dt = 0 if self.t is None else s.t-self.t
        good = (valid and quality_ok and s.calibration_valid and
                s.common_frame_verified and dt <= .5 and event_dt <= .5)
        if dt > .5:
            self.R = None
        # Propagate using the attitude at the new sample, then update event clock.
        acceleration = self._attitude(s, dt) if good else None
        good = good and acceleration is not None
        self._advance(s.t, acceleration, good)
        self.last_imu = s.t
        self.imu_good = good
        if not good:
            self._note('imu_rejected_or_attitude_unavailable')
        elif self.origin is not None:
            self.used_imu = True
        return self.output()

    def push_gnss(self, fix: LocationFix, now=None):
        now = fix.timestamp if now is None else now
        self._advance(now)
        if (fix.source != FixSource.GNSS or not fix.is_valid or
                fix.accuracy_m is None or fix.accuracy_m <= 0 or
                not 0 <= now-fix.timestamp <= 1. or
                (self.last_seen_gnss is not None and fix.timestamp <= self.last_seen_gnss)):
            self._note('gnss_invalid_stale_duplicate_or_future')
            return self.output()
        self.last_seen_gnss = fix.timestamp
        if fix.accuracy_m > 50:
            self._note('gnss_accuracy_rejected')
            return self.output()
        if abs(fix.latitude) > 85:
            self._note('outside_local_projection_domain')
            return self.output()
        initializing = self.origin is None
        if initializing:
            if fix.accuracy_m > 15:
                self._note('gnss_not_trustworthy_for_initial_anchor')
                return self.output()
            self.origin = (fix.latitude, fix.longitude)
            self.x[:] = 0
            self.P[:2, :2] = np.eye(2)*max(1., fix.accuracy_m)**2
        z = self.project(fix.latitude, fix.longitude)
        if np.linalg.norm(z) > 100000:
            self._note('outside_100km_local_frame')
            return self.output()
        H = np.zeros((2, 6)); H[:, :2] = np.eye(2)
        # Account for delayed fix transport without inventing an exact velocity.
        age = now-fix.timestamp
        z += self.x[2:4]*age
        V = np.eye(2)*(max(1., fix.accuracy_m)**2 + (5*age)**2)
        before = self.x[:2].copy()
        if not initializing and not self._update(z, H, V):
            return self.output()
        self.accepted_gnss = fix
        self.correction = float(np.linalg.norm(self.x[:2]-before))
        self._note(f'gnss_correction_m={self.correction:.3f}')
        # Receipt of noisy GNSS can aid fusion but does not restart outage clock.
        if fix.accuracy_m <= 15:
            self.last_gnss = fix.timestamp
            self.outage_floor = 0.
        if fix.speed_mps is not None and fix.heading_deg is not None:
            h = math.radians(fix.heading_deg)
            v = fix.speed_mps*np.array([math.sin(h), math.cos(h)])
            H = np.zeros((2, 6)); H[:, 2:4] = np.eye(2)
            # Receiver lacks speed/bearing accuracies: conservative explicit floors.
            vs = max(1., fix.accuracy_m*.2, fix.speed_mps*math.sin(math.radians(10)))
            self._update(v, H, np.eye(2)*vs**2, gate=not initializing)
        elif fix.speed_mps is not None:
            speed = float(np.linalg.norm(self.x[2:4]))
            if fix.speed_mps < .1:
                H = np.zeros((2, 6)); H[:, 2:4] = np.eye(2)
                self._update(np.zeros(2), H, np.eye(2), gate=not initializing)
            elif speed > .5:
                # Linearised scalar speed observation without inventing a course.
                H = np.zeros((1, 6)); H[0, 2:4] = self.x[2:4]/speed
                self._update(np.array([fix.speed_mps]), H,
                             np.array([[max(1., fix.accuracy_m*.2)**2]]))
        return self.output()

    def project(self, lat, lon):
        lat0, lon0 = self.origin
        dlon = (lon-lon0+180)%360-180
        return EARTH_R*np.radians([dlon*math.cos(math.radians(lat0)), lat-lat0])

    def tick(self, now):
        self._advance(now)
        return self.output()

    def output(self):
        age = None if self.last_gnss is None else self.t-self.last_gnss
        if self.origin is None:
            return FusionOutput(self.t, FusionState.UNAVAILABLE, None, None, None,
                                None, None, age, tuple(self.reasons))
        C = self.P[:2, :2]+np.eye(2)*self.outage_floor
        radius = math.sqrt(5.991*float(np.linalg.eigvalsh(C)[-1]))
        fresh_imu = self.imu_good and self.last_imu is not None and self.t-self.last_imu <= .5
        speed = float(np.linalg.norm(self.x[2:4]))
        if age is None or age > 120 or radius > 2000 or np.linalg.norm(self.x[:2]) > 100000 or speed > 150:
            state = FusionState.UNAVAILABLE
        elif age <= 2:
            state = FusionState.FUSED if fresh_imu and self.used_imu else FusionState.GNSS
        elif fresh_imu and age <= 30 and radius <= 200:
            state = FusionState.DEAD_RECKONING
        else:
            state = FusionState.DEGRADED
        heading = None if self.R is None else math.degrees(math.atan2(self.R[0, 0], self.R[1, 0]))%360
        hs = None if heading is None else math.degrees(math.sqrt(self.heading_var))
        lat0, lon0 = self.origin
        lat = lat0+math.degrees(self.x[1]/EARTH_R)
        lon = (lon0+math.degrees(self.x[0]/(EARTH_R*math.cos(math.radians(lat0))))+180)%360-180
        # Filter estimates are never labelled as raw receiver measurements.
        source = FixSource.FUSED if age <= 2 else FixSource.DEAD_RECKONING
        velocity_sigma = math.sqrt(float(np.linalg.eigvalsh(self.P[2:4, 2:4])[-1]))
        course = (math.degrees(math.atan2(self.x[2], self.x[3]))%360
                  if speed > max(.5, 2*velocity_sigma) else None)
        fix = None if state == FusionState.UNAVAILABLE else LocationFix(
            lat, lon, self.t, speed_mps=speed, heading_deg=course,
            accuracy_m=math.sqrt(float(np.trace(C))), source=source,
            extra={'fusion_state': state.value, 'radius95_m': radius,
                   'gnss_age_s': age, 'heading_deg_body_x': heading,
                   'velocity_sigma_mps': velocity_sigma,
                   'heading_sigma_deg': hs, 'correction_m': self.correction,
                   'covariance_en': C.tolist(), 'reasons': list(self.reasons)})
        return FusionOutput(self.t, state, fix, C.copy(), radius, heading, hs,
                            age, tuple(self.reasons), self.correction)
