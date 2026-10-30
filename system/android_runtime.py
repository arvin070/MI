"""Single-thread Android boundary; all estimation stays in the existing core.

Timestamps are UTC seconds mapped once from Android's monotonic clock. The
original nanoseconds, accuracies and phone-frame measurements remain metadata.
No magnetic measurement is declared calibrated/trusted by this adapter.
"""
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from data.preprocessing import BiasEstimate, estimate_bias
from deploy.gate import GateConfig, ReliabilityGate
from deploy.pipeline import InferencePipeline, StreamConfig
from deploy.preprocess import FeatureSpec
from fusion.contracts import to_position
from maps.location import FixSource, LocationFix
from system.build import build_system
from system.controller import InferenceTap
from trips.records import encode


class AndroidRuntime:
    def __init__(self, assets, files, inference):
        root = Path(str(assets))
        norm = json.loads((root / 'normaliser.json').read_text())
        self.gate = GateConfig.load(root / 'gate.json')

        def infer(window):
            # Java owns the Android ONNX Runtime session and tensor lifetime.
            values = inference.run(np.asarray(window, np.float32).ravel().tolist())
            return float(values[0]), float(values[1])

        tap = InferenceTap(InferencePipeline(infer, np.array(norm['center']),
            np.array(norm['scale']), ReliabilityGate(self.gate, norm['names']),
            FeatureSpec(), StreamConfig()))
        calibration = BiasEstimate(np.zeros(3), 0., 0, False)
        self.system = build_system(Path(str(files)) / 'live-trips.sqlite', calibration,
            store=root / 'mapstore', inference=tap, common_frame_verified=True)
        # Android accelerometer and gyro use the same fixed phone axes. This
        # does not assert phone-to-vehicle alignment or a magnetic calibration.
        self.system.startup()
        self.calibration = calibration
        self.cal_acc, self.cal_gyro = [], []
        self.cal_started = None
        self.cal_last = None
        self.cal_closed = False
        self.last_sensor = None
        self.last_output_t = None
        self.match = None
        self.roads = []
        self.roads_at = None
        self.trip_attempted = False
        self.closed = False

    def imu(self, t, acc, gyro, metadata):
        t = float(t)
        acc, gyro = np.asarray(list(acc), float), np.asarray(list(gyro), float)
        if acc.shape != (3,) or gyro.shape != (3,) or not np.isfinite([*acc, *gyro, t]).all():
            raise ValueError('non-finite or malformed IMU sample')
        self.last_sensor = json.loads(str(metadata))
        if not self.cal_closed:
            if self.cal_started is None:
                self.cal_started = t
            if t - self.cal_started > 120:
                self.cal_closed = True
            else:
                # A dropout is not a stationary interval. Calibration uses only
                # a contiguous measured run; the existing estimator is unchanged.
                if self.cal_last is not None and not .05 <= t-self.cal_last <= .3:
                    self.cal_acc.clear(); self.cal_gyro.clear()
                self.cal_last = t
                self.cal_acc.append(acc.copy()); self.cal_gyro.append(gyro.copy())
                if len(self.cal_acc) >= 30 and len(self.cal_acc) % 10 == 0:
                    candidate = estimate_bias(np.array(self.cal_acc), np.array(self.cal_gyro))
                    if candidate.valid:
                        self.calibration = candidate
                        self.system.position.sensors.calibration = candidate
                        self.cal_closed = True
                if len(self.cal_acc) >= 1200:
                    self.cal_closed = True
            if self.cal_closed:
                self.cal_acc.clear(); self.cal_gyro.clear()
        out = self.system.push_imu(t, acc, gyro)
        self._after(out, t)

    def gnss(self, payload, now):
        d = json.loads(str(payload))
        fix = LocationFix(source=FixSource.GNSS, **d)
        out = self.system.push_gnss(fix, float(now))
        # Controller push_gnss publishes fusion but does not advance navigation.
        if out is not None:
            nav = self.system._navigate(out, float(now))
            self.system._offer(float(now), out, nav)
        self._after(out, float(now))

    def tick(self, now):
        now = float(now)
        out = self.system.position.tick(now)
        self.system._navigate(out, now)
        self._after(out, now)

    def _after(self, out, now):
        if out is None:
            return
        if not self.trip_attempted:
            self.trip_attempted = True
            self.system.start_trip(now)
        nav = self.system.navigator
        self.match = None
        if nav is not None:
            try:
                if nav.route is not None:
                    latest = nav.latest
                    if latest is not None and latest.fused is out:
                        self.match = latest.match
                elif nav._quality(out, now) is None:
                    # Reuse the navigator's matcher, including ambiguity handling,
                    # for display when no destination is selected.
                    self.match = nav.matcher.match(out)
            except Exception as exc:
                self.system.health.fail('navigation', exc)
        self.last_output_t = now
        if out.fix is None:
            self.roads = []
            self.roads_at = None
        elif nav is not None and (self.roads_at is None or now-self.roads_at >= 1.):
            try:
                net = nav.region.net
                ids = net.index.candidates(out.fix.latitude, out.fix.longitude, 500.)[:400]
                a = net.a
                self.roads = [[[float(a['lat1'][i]), float(a['lon1'][i])],
                               [float(a['lat2'][i]), float(a['lon2'][i])]] for i in ids]
                self.roads_at = now
            except Exception as exc:
                self.roads = []
                self.system.health.fail('navigation', exc)

    def destination(self, lat, lon, now):
        lat, lon = float(lat), float(lon)
        if not math.isfinite(lat+lon) or not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError('invalid destination')
        self.system.set_destination((lat, lon), float(now))
        # set_destination already matches; do not feed the same position twice.
        nav = self.system.navigator
        self.match = nav.latest.match if nav is not None and nav.latest else None

    def snapshot(self):
        out = self.system.position.map.current()
        pos = None if out is None else to_position(out).to_dict()
        nav = self.system.navigator
        latest = nav.latest if nav is not None else None
        route = nav.route if nav is not None else None
        match = self.match
        prediction = self.system.tap.last
        # Never present an old inference window as a current speed prediction.
        if prediction is not None and (self.last_output_t is None or
                                       self.last_output_t-prediction.t > .5):
            prediction = None
        matched = None if match is None or match.position is None else asdict(match.position)
        if pos is not None:
            pos['map_match_state'] = ('MATCHED' if matched else
                match.reason if match else 'NO_MAP' if nav is None else 'UNAVAILABLE')
        route_data = None if route is None else dict(polyline=route.geometry,
            distance_m=route.distance_m, duration_s=route.duration_s,
            maneuvers=[asdict(m) for m in route.maneuvers], n_legs=len(route.legs),
            region_id=route.region_id, revision=nav.revision)
        nav_data = None if latest is None else dict(state=latest.state.value,
            remaining_m=latest.remaining_m, travelled_m=latest.travelled_m,
            remaining_time_s=latest.remaining_time_s,
            maneuver_distance_m=latest.maneuver_distance_m,
            next_maneuver=None if latest.next_maneuver is None else asdict(latest.next_maneuver),
            message=latest.message, distance_along_m=latest.distance_along_m)
        return encode(dict(mode='live', runtime='RUNNING', position=pos,
            matched=matched, match_reason=None if match is None else match.reason,
            prediction=None if prediction is None else prediction.to_dict(),
            navigation=nav_data, route=route_data, roads=self.roads,
            status=self.system.status(), calibration=self.calibration.to_dict(),
            sensor=self.last_sensor, gate=self.gate.to_dict()))

    def close(self, now):
        if self.closed:
            return
        self.closed = True
        try:
            if self.system.trip_id is not None:
                self.system.complete(float(now))
        finally:
            self.system.shutdown()
