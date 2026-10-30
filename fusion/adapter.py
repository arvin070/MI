"""Boundary adapters; calibration and quality estimation stay upstream."""
import numpy as np

from data.preprocessing import BiasEstimate, G0
from deploy.pipeline import PipelineOutput
from fusion.engine import IMUSample, FusionOutput
from maps.location import LocationEngine, LocationFix


class SensorAdapter:
    """Apply an existing BiasEstimate once to raw SI body-frame samples.

    This does not estimate a new calibration. The existing scalar acceleration
    offset cannot correct axis bias or scale/misalignment. Those residuals are
    represented by filter bias covariance. Do not pass already-corrected gyro
    through this method: construct IMUSample directly in that case.
    Magnetometer calibration/quality is supplied by the platform; G2 has none.
    """
    def __init__(self, calibration: BiasEstimate):
        self.calibration = calibration

    def sample(self, t, raw_acc, raw_gyro, quality: PipelineOutput, *,
               calibrated_mag=None, mag_trusted=False, declination_deg=None, common_frame_verified=False):
        c = self.calibration
        a = np.asarray(raw_acc, float)
        g = np.asarray(raw_gyro, float)-np.asarray(c.gyro_bias, float)
        n = np.linalg.norm(a)
        if n > 0:
            a = a*(n-c.accel_mag_offset)/n
        valid = (c.valid and np.isfinite(c.gyro_bias).all() and
                 np.isfinite(c.accel_mag_offset) and abs(c.accel_mag_offset) < G0)
        return IMUSample(t, a, g, quality, bool(valid), calibrated_mag,
                         mag_trusted, declination_deg, common_frame_verified)


class MapPositionAdapter:
    """Publish into Stage-11 LocationEngine; preserve raw GNSS separately.

    Call current() for UI state, including UNAVAILABLE. The underlying map
    engine retains historical fixes by design, so UI must not use that last
    position as a live position after this adapter reports unavailable.
    Map matching/routing receives current().fix, with uncertainty and provenance.
    """
    def __init__(self, location: LocationEngine | None = None):
        self.location = location if location is not None else LocationEngine()
        self.latest = None
        self.raw_gnss: LocationFix | None = None
        self.last_delivery = (False, ['no fusion output'])

    def publish(self, output: FusionOutput, accepted_gnss: LocationFix | None = None):
        self.latest = output
        if accepted_gnss is not None:
            self.raw_gnss = accepted_gnss
        if output.fix is None:
            self.last_delivery = (False, ['fusion unavailable'])
        else:
            self.last_delivery = self.location.push(output.fix)
        return self.last_delivery

    def current(self):
        return self.latest
