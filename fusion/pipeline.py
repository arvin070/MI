"""Application entry point: existing inference -> fusion -> Stage-11 location."""
from dataclasses import replace

from fusion.adapter import SensorAdapter, MapPositionAdapter
from fusion.engine import PositionFusion


class OfflinePositionPipeline:
    """Compose the existing InferencePipeline without changing its contract.

    Raw accelerometer and bias-corrected gyro go to frozen G2, exactly as in
    Stage 9. Fusion receives the existing scalar acceleration calibration too.
    ``calibration`` must be estimated upstream before live navigation starts.
    All sensors/GNSS use a common UTC clock; platform timestamp conversion and
    calibrated, trustworthy magnetic readings remain the platform's obligation.
    """
    def __init__(self, inference, calibration, map_adapter=None, *,
                 common_frame_verified=False):
        self.common_frame_verified = common_frame_verified
        self.inference = inference
        self.sensors = SensorAdapter(calibration)
        self.fusion = PositionFusion()
        self.map = map_adapter if map_adapter is not None else MapPositionAdapter()

    def push_raw(self, t, acc, gyro, *, calibrated_mag=None,
                 mag_trusted=False, declination_deg=None):
        # Make calibration application reusable; the quality object is attached
        # after the existing pipeline has made its own verdict.
        s = self.sensors.sample(t, acc, gyro, None, calibrated_mag=calibrated_mag,
                                mag_trusted=mag_trusted, declination_deg=declination_deg,
                                common_frame_verified=self.common_frame_verified)
        q = self.inference.push(t, acc, s.gyro)
        if q is None:
            # The stream rejected it. Never replace its verdict with an invented
            # reliable flag or move the fusion clock backwards.
            self.fusion.imu_good = False
            if self.fusion.t is not None and t >= self.fusion.t:
                o = self.fusion.tick(t)
            else:
                o = self.fusion.output()
        else:
            o = self.fusion.push_imu(replace(s, quality=q))
        self.map.publish(o)
        return o

    def push_gnss(self, fix, now=None):
        o = self.fusion.push_gnss(fix, now)
        self.map.publish(o, self.fusion.accepted_gnss)
        return o

    def tick(self, now):
        o = self.fusion.tick(now)
        self.map.publish(o)
        return o
