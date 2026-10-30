"""Local JSON platform boundary. Reuses the existing controller/runtime adapter.

No remote execution or arbitrary Python command interface is exposed. The
native callback executes only the frozen G2 ONNX model, on the engine worker.
"""
import json
import math
from dataclasses import asdict
from pathlib import Path
import _mi_native
from system.android_runtime import AndroidRuntime
from navigation.session import OfflineNavigator
from maps.graph import RouteNotFound
from maps.region import RegionError
from trips.records import encode
from trips.store import TripHistory


class NativeInference:
    def run(self, values):
        return _mi_native.infer(values)


class IOSRuntime(AndroidRuntime):
    def __init__(self, resources, storage):
        super().__init__(str(Path(resources) / 'runtime'), storage, NativeInference())
        self.preview = None
        self.pending_destination = None
        self.background = False
        self.last_emit = -math.inf
        self.last_imu_time = -math.inf
        self.last_fix_time = -math.inf
        self.message = ''
        self.sensor_metadata = None

    def route_preview(self, lat, lon, now):
        nav = self.system.navigator
        if nav is None:
            raise ValueError('No local routable map region is installed')
        fused = self.system.position.map.current()
        quality = nav._quality(fused, now)
        if quality:
            raise ValueError(quality[1])
        if not math.isfinite(lat+lon) or not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError('Invalid destination')
        self.preview = nav.region.route((fused.fix.latitude, fused.fix.longitude), (lat, lon))
        self.pending_destination = (lat, lon)

    def execute(self, raw):
        request = json.loads(raw)
        op, now = request['op'], float(request['now'])
        if not math.isfinite(now):
            raise ValueError('Invalid time')
        self.message = ''
        try:
            if op == 'history':
                limit = max(1, min(50, int(request.get('limit', 20))))
                history = TripHistory(self.system.recorder.path)
                try:
                    page = history.history(limit=limit)
                    page['items'] = [item for item in page['items'] if not item.get('corrupt')]
                    return encode(page)
                finally:
                    history.close()
            elif op == 'trip_samples':
                trip_id = str(request['trip_id'])
                after_us = max(0, int(request.get('after_us', 0)))
                limit = max(1, min(1000, int(request.get('limit', 500))))
                history = TripHistory(self.system.recorder.path)
                try:
                    page = history.samples(trip_id, after_us=after_us, limit=limit)
                    # Keep the UI contract small and omit corrupt records rather
                    # than presenting unverified coordinates as recorded state.
                    samples = []
                    for item in page['items']:
                        payload = item.get('payload')
                        fusion = payload.get('fusion') if isinstance(payload, dict) else None
                        fix = fusion.get('fix') if isinstance(fusion, dict) else None
                        if item.get('corrupt') or not isinstance(fix, dict):
                            continue
                        samples.append(dict(t_us=item['timestamp_us'], lat=fix.get('latitude'),
                            lon=fix.get('longitude'), speed_mps=fix.get('speed_mps'),
                            heading_deg=fix.get('heading_deg'), radius95_m=fusion.get('radius95_m'),
                            fusion_state=fusion.get('state', 'UNAVAILABLE')))
                    return encode(dict(samples=samples, next_cursor=page['next_cursor'],
                                       read_count=len(page['items'])))
                finally:
                    history.close()
            elif op == 'imu':
                sample = request['sample']
                t = float(sample['timestamp'])
                current = self.system.position.fusion.t
                if t <= self.last_imu_time or (current is not None and t < current):
                    return ''
                self.last_imu_time = t
                self.sensor_metadata = sample
                self.imu(t, sample['acceleration'], sample['gyroscope'], encode(sample))
            elif op == 'gnss':
                fix = request['fix']
                self.last_fix_time = float(fix['timestamp'])
                self.gnss(encode(fix), max(now, self.system.position.fusion.t or now))
            elif op in ('tick', 'background', 'foreground'):
                if op != 'tick':
                    self.background = op == 'background'
                self.tick(max(now, self.system.position.fusion.t or now))
            elif op == 'preview':
                self.route_preview(float(request['latitude']), float(request['longitude']), now)
            elif op == 'start_route':
                if self.pending_destination is None:
                    raise ValueError('Preview a route first')
                self.destination(*self.pending_destination, now)
                self.preview = None
            elif op in ('cancel_preview', 'end_route'):
                self.preview = None
                self.pending_destination = None
                if op == 'end_route' and self.system.navigator is not None:
                    # Navigation has no public stop method. Recreate only its
                    # route session over the same graph; fusion stays untouched.
                    self.system.navigator = OfflineNavigator(self.system.navigator.region)
                    self.match = None
            elif op == 'close':
                self.close(now)
                return encode({'runtime': 'STOPPED'})
            else:
                raise ValueError('Unsupported native command')
        except (ValueError, OSError, RouteNotFound, RegionError) as exc:
            if op in ('history', 'trip_samples'):
                raise
            self.message = str(exc)
        if op in ('imu', 'gnss', 'tick') and now-self.last_emit < .2:
            return ''
        self.last_emit = now
        data = json.loads(self.snapshot())
        data['preview'] = None if self.preview is None else dict(
            polyline=self.preview.geometry, distance_m=self.preview.distance_m,
            duration_s=self.preview.duration_s, region_id=self.preview.region_id,
            maneuvers=[asdict(m) for m in self.preview.maneuvers])
        data['message'] = self.message
        data['background'] = self.background
        data['imu_available'] = not self.background and now-self.last_imu_time <= .5
        data['gnss_available'] = now-self.last_fix_time <= 5.
        data['coverage'] = (self.system.navigator is not None and
            data.get('position') is not None and data['position'].get('latitude') is not None and
            self.system.navigator.region.extent.contains(data['position']['latitude'], data['position']['longitude']))
        data['map_region'] = (None if self.system.navigator is None else self.system.navigator.region.region_id)
        return encode(data)
