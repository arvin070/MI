"""Stage 12 deterministic verification; simulated coordinates are test-only truth."""
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import unittest

import numpy as np

from data.preprocessing import BiasEstimate
from deploy.gate import GateState, GateConfig, ReliabilityGate
from deploy.pipeline import PipelineOutput, SampleFlag, InferencePipeline
from deploy.preprocess import FEATURE_ORDER
from fusion import PositionFusion, FusionState, IMUSample, SensorAdapter, MapPositionAdapter
from maps.location import LocationFix, FixSource, EARTH_R

T = 1700000000.
LAT, LON = 51.5, -.12


def quality(t, state=GateState.RELIABLE, flags=0):
    return PipelineOutput(t, 0, 5., 1., state, state, state, flags=flags)


def fix(t, e=0., n=0., accuracy=3., speed=0., heading=0.):
    return LocationFix(LAT+math.degrees(n/EARTH_R),
                       LON+math.degrees(e/(EARTH_R*math.cos(math.radians(LAT)))),
                       t, speed_mps=speed, heading_deg=heading,
                       accuracy_m=accuracy, source=FixSource.GNSS)


def imu(t, state=GateState.RELIABLE, gyro=(0., 0., 0.), acc=(0., 0., 9.80665),
        mag=(-22., 0., -40.), trusted=True):
    # Default magnetometer gives body x south; individual tests override it.
    return IMUSample(t, np.array(acc), np.array(gyro), quality(t, state), True,
                     np.array(mag), trusted, 0., True)


def simulate(kind, seed=2026):
    rng = np.random.default_rng(seed)
    engine = PositionFusion()
    truth = np.zeros(2)
    rows = []
    dt = .1
    for i in range(1001):
        t = i*dt
        # Analytic speed and heading; independent numerical integration of truth.
        speed = 0. if kind == 'stationary' else (1.4 if kind == 'walking' else 12+3*math.sin(t/12))
        dv = 0. if kind in ('stationary', 'walking') else .25*math.cos(t/12)
        h = .2*math.sin(t/15)
        dh = .2/15*math.cos(t/15)
        v = speed*np.array([math.sin(h), math.cos(h)])
        a = dv*np.array([math.sin(h), math.cos(h)]) + speed*dh*np.array([math.cos(h), -math.sin(h)])
        if i:
            truth += v*dt
        R = np.array([[math.sin(h), -math.cos(h), 0.],
                      [math.cos(h), math.sin(h), 0.], [0., 0., 1.]])
        acc = R.T@np.r_[a, 9.80665]+rng.normal(0, .03, 3)+np.array([.015, -.01, .005])
        gyr = np.array([0., 0., -dh+.001])+rng.normal(0, .0005, 3)
        mag = R.T@np.array([0., 22., -40.])+rng.normal(0, .15, 3)
        bad = kind == 'sensor_degradation' and 30 <= t < 50
        gap = kind == 'timestamp_gap' and 30 <= t < 35
        if not gap:
            engine.push_imu(IMUSample(T+t, acc, gyr, quality(T+t, GateState.INVALID if bad else GateState.RELIABLE),
                                     True, mag, not bad, 0., True))
        else:
            engine.tick(T+t)
        outage = kind in ('dropout', 'walking', 'sensor_degradation', 'timestamp_gap') and 25 <= t < 55
        if i % 10 == 0 and not outage:
            sigma = 15. if kind == 'noisy_gnss' and 25 <= t < 55 else 3.
            z = truth+rng.normal(0, sigma, 2)
            if kind == 'noisy_gnss' and i == 400:
                z += 300. # gross error despite nominal advertised accuracy
                sigma = 3.
            engine.push_gnss(fix(T+t, *z, accuracy=sigma*math.sqrt(2),
                                 speed=max(0., speed+rng.normal(0, .15)),
                                 heading=math.degrees(h)%360))
        o = engine.output()
        if o.fix is not None:
            # Independent conversion relative to fixed truth reference.
            pos = EARTH_R*np.radians([(o.fix.longitude-LON)*math.cos(math.radians(LAT)), o.fix.latitude-LAT])
            err = pos-truth
            he = None if o.heading_deg is None else abs((o.heading_deg-math.degrees(h)+180)%360-180)
            rows.append(dict(t=t, error_m=float(np.linalg.norm(err)),
                             radius95_m=o.radius95_m, heading_error_deg=he,
                             nees=float(err@np.linalg.solve(o.covariance_en, err)),
                             state=o.state.value, correction_m=o.correction_m))
    errors = np.array([r['error_m'] for r in rows])
    outage_rows = [r for r in rows if 25 <= r['t'] < 55]
    recovery = [r for r in rows if 55 <= r['t'] <= 60]
    transitions = []
    for r in rows:
        if not transitions or transitions[-1] != r['state']:
            transitions.append(r['state'])
    metrics = dict(position_rmse_m=float(np.sqrt(np.mean(errors**2))),
                   position_p95_m=float(np.percentile(errors, 95)),
                   max_error_m=float(errors.max()),
                   heading_rmse_deg=float(np.sqrt(np.mean([r['heading_error_deg']**2 for r in rows if r['heading_error_deg'] is not None]))),
                   coverage95=float(np.mean([r['error_m'] <= r['radius95_m'] for r in rows])),
                   mean_position_nees=float(np.mean([r['nees'] for r in rows])),
                   outage_end_error_m=outage_rows[-1]['error_m'],
                   outage_error_growth_mps=(outage_rows[-1]['error_m']-outage_rows[0]['error_m'])/29.9,
                   outage_end_radius95_m=outage_rows[-1]['radius95_m'],
                   recovery_first_error_m=recovery[0]['error_m'],
                   recovery_5s_error_m=recovery[-1]['error_m'], transitions=transitions)
    if kind in ('stationary', 'driving'):
        for key in ('outage_end_error_m', 'outage_error_growth_mps',
                    'outage_end_radius95_m', 'recovery_first_error_m', 'recovery_5s_error_m'):
            metrics[key] = None
    if kind == 'noisy_gnss':
        for key in ('outage_end_error_m', 'outage_error_growth_mps', 'outage_end_radius95_m'):
            metrics[key] = None
    return metrics, rows, engine


class FusionTests(unittest.TestCase):
    def test_no_fabricated_origin(self):
        f = PositionFusion()
        for i in range(5):
            self.assertIsNone(f.push_imu(imu(T+i*.1)).fix)
        self.assertIsNone(f.push_gnss(fix(T+1, accuracy=30)).fix)

    def test_transition_sequence_and_map(self):
        f = PositionFusion(); m = MapPositionAdapter()
        seq = [f.push_gnss(fix(T)).state]
        seq.append(f.push_imu(imu(T+.1)).state)
        for i in range(2, 31):
            f.push_imu(imu(T+i*.1))
        seq.append(f.output().state)
        seq.append(f.push_gnss(fix(T+3)).state)
        seq.append(f.push_gnss(fix(T+4)).state)
        self.assertEqual([s.value for s in seq], ['GNSS', 'FUSED', 'DEAD_RECKONING', 'FUSED', 'GNSS'])
        self.assertTrue(m.publish(f.output())[0])
        self.assertEqual(m.location.last.extra['fusion_state'], 'GNSS')
        self.assertIsNone(m.location.raw_gnss()) # propagated fused fix isn't raw
        out = f.tick(T+200)
        self.assertIsNone(out.fix)
        self.assertFalse(m.publish(out)[0]); self.assertIsNone(m.current().fix)

    def test_covariance_grows(self):
        f = PositionFusion(); f.push_gnss(fix(T))
        radii = []
        for i in range(1, 401):
            o = f.push_imu(imu(T+i*.1))
            radii.append(o.radius95_m)
            self.assertGreaterEqual(np.linalg.eigvalsh(f.P).min(), -1e-8)
        self.assertTrue(np.all(np.diff(radii) >= -1e-7))
        self.assertEqual(o.state, FusionState.DEGRADED)
        self.assertGreater(radii[-1], 50.)

    def test_reject_stale_future_duplicates_and_outlier(self):
        f = PositionFusion(); f.push_gnss(fix(T))
        for bad, now in [(fix(T), T+.1), (fix(T+.2), T+2),
                         (fix(T+4), T+3), (fix(T+3, 10000), T+3),
                         (fix(T+3.1, accuracy=0), T+3.1),
                         (fix(T+3.2, accuracy=100), T+3.2)]:
            o = f.push_gnss(bad, now)
            self.assertEqual(f.last_gnss, T)
            self.assertTrue(o.reasons)
        x = f.x.copy()
        with self.assertRaises(ValueError):
            f.push_gnss(fix(T-1))
        np.testing.assert_array_equal(f.x, x)

    def test_bad_sensor_and_timestamp(self):
        f = PositionFusion(); f.push_gnss(fix(T))
        f.push_imu(imu(T+.1))
        x = f.x.copy()
        with self.assertRaises(ValueError):
            f.push_imu(imu(T+.1))
        np.testing.assert_array_equal(f.x, x)
        for s in [imu(T+.2, acc=(float('nan'), 0, 9.8)),
                  imu(T+.3, GateState.INVALID),
                  dataclasses.replace(imu(T+.4), quality=quality(T-5)),
                  dataclasses.replace(imu(T+.5), calibration_valid=False)]:
            f.push_imu(s); self.assertFalse(f.imu_good)
        self.assertEqual(f.tick(T+5).state, FusionState.DEGRADED)
        self.assertIsNone(f.R)

    def test_no_untrusted_heading(self):
        f = PositionFusion(); f.push_gnss(fix(T))
        o = f.push_imu(imu(T+.1, trusted=False))
        self.assertIsNone(o.heading_deg); self.assertFalse(f.imu_good)

    def test_calibration_adapter_and_real_quality_pipeline(self):
        c = BiasEstimate(np.array([.01, .02, .03]), .2, 30, True)
        a = SensorAdapter(c)
        gate = ReliabilityGate(GateConfig(), FEATURE_ORDER)
        pipe = InferencePipeline(lambda x: (0., 1.), np.zeros(15), np.ones(15), gate)
        q = pipe.push(T, [0, 0, 10.00665], [.01, .02, .03])
        s = a.sample(T, [0, 0, 10.00665], [.01, .02, .03], q)
        np.testing.assert_allclose(s.gyro, 0.)
        np.testing.assert_allclose(s.acc, [0, 0, 9.80665])
        self.assertIs(s.quality, q)
        f = PositionFusion(); f.push_gnss(fix(T))
        f.push_imu(s); self.assertFalse(f.imu_good) # cold window is INVALID
        for i in range(1, 35):
            q = pipe.push(T+i*.1, [0, 0, 9.80665], [0, 0, 0])
        self.assertEqual(q.state, GateState.RELIABLE)

    def test_tilt_and_heading(self):
        f = PositionFusion(); f.push_gnss(fix(T))
        angle = .4
        # Body to ENU rotation about x: independent explicit tilt reference.
        R = np.array([[1., 0, 0], [0, math.cos(angle), -math.sin(angle)],
                      [0, math.sin(angle), math.cos(angle)]])
        for i in range(1, 101):
            s = imu(T+i*.1, acc=R.T@np.array([0, 0, 9.80665]),
                    mag=R.T@np.array([0., 22., -40.]))
            o = f.push_imu(s)
        self.assertAlmostEqual(o.heading_deg, 90., places=6)
        self.assertLess(np.linalg.norm(f.x[:2]), .001)
        np.testing.assert_allclose(f.R, R, atol=1e-6)

    def test_recovery_is_visible_and_no_bias_reset(self):
        f = PositionFusion(); f.push_gnss(fix(T, speed=5.))
        for i in range(1, 301):
            f.push_imu(imu(T+i*.1, mag=(0, 22, -40)))
        p = f.P.copy()
        o = f.push_gnss(fix(T+30, n=140., speed=5.))
        self.assertGreater(o.correction_m, 1.)
        self.assertTrue(any('gnss_correction' in r for r in o.reasons))
        self.assertLess(np.trace(f.P[:2, :2]), np.trace(p[:2, :2]))
        self.assertGreater(np.linalg.norm(f.x[4:]), 0.)

    def test_projection_wrap_and_domain(self):
        f = PositionFusion()
        f.push_gnss(dataclasses.replace(fix(T), longitude=179.9999))
        self.assertLess(abs(f.project(LAT, -179.9999)[0]), 30)
        self.assertIsNone(PositionFusion().push_gnss(dataclasses.replace(fix(T), latitude=89.)).fix)

    def test_composed_pipeline_and_unverified_frame(self):
        from fusion.pipeline import OfflinePositionPipeline
        gate = ReliabilityGate(GateConfig(), FEATURE_ORDER)
        pipe = InferencePipeline(lambda x: (0., 1.), np.zeros(15), np.ones(15), gate)
        c = BiasEstimate(np.zeros(3), 0., 30, True)
        app = OfflinePositionPipeline(pipe, c, common_frame_verified=True)
        raw = fix(T)
        app.push_gnss(raw)
        self.assertIs(app.map.raw_gnss, raw)
        for i in range(35):
            t = T+i*.1
            o = app.push_raw(t, [0, 0, 9.80665], [0, 0, 0],
                             calibrated_mag=[0, 22, -40], mag_trusted=True, declination_deg=0.)
        self.assertEqual(o.state, FusionState.DEAD_RECKONING)
        self.assertTrue(app.map.last_delivery[0])
        self.assertEqual(app.map.location.last.source, FixSource.DEAD_RECKONING)
        app.push_raw(T+3.5, [float('nan'), 0, 0], [0, 0, 0])
        self.assertFalse(app.fusion.imu_good)
        f = PositionFusion(); f.push_gnss(fix(T))
        f.push_imu(dataclasses.replace(imu(T+.1), common_frame_verified=False))
        self.assertFalse(f.imu_good)

    def test_gyro_without_magnetometer_and_declination(self):
        f = PositionFusion(); f.push_gnss(fix(T))
        f.push_imu(imu(T+.1, mag=[0, 22, -40]))
        for i in range(2, 102):
            o = f.push_imu(imu(T+i*.1, gyro=[0, 0, .01], trusted=False))
        self.assertAlmostEqual(o.heading_deg, 90-math.degrees(.1), places=4)
        self.assertGreater(o.heading_sigma_deg, 15.)
        f = PositionFusion(); f.push_gnss(fix(T))
        o = f.push_imu(dataclasses.replace(imu(T+.1, mag=[0, 22, -40]), declination_deg=10.))
        self.assertAlmostEqual(o.heading_deg, 100., places=5)

    def test_missing_gnss_fields_and_long_outage_recovery(self):
        f = PositionFusion()
        o = f.push_gnss(dataclasses.replace(fix(T), speed_mps=None, heading_deg=None))
        self.assertIsNone(o.fix.heading_deg)
        self.assertEqual(o.state, FusionState.GNSS)
        o = f.push_gnss(dataclasses.replace(fix(T+1), heading_deg=None))
        self.assertLess(np.linalg.norm(f.x[2:4]), .001)
        self.assertEqual(f.tick(T+180).state, FusionState.UNAVAILABLE)
        o = f.push_gnss(fix(T+180, n=100., speed=5.))
        self.assertEqual(o.state, FusionState.GNSS)
        self.assertGreater(o.correction_m, 99.)
        self.assertLess(o.radius95_m, 20.)
        f = PositionFusion(); f.push_gnss(fix(T, speed=10.))
        f.push_gnss(dataclasses.replace(fix(T+1, n=10., speed=8.), heading_deg=None))
        self.assertLess(np.linalg.norm(f.x[2:4]), 10.)

    def test_noisy_gnss_downweighted_without_trust_reset(self):
        good, noisy = PositionFusion(), PositionFusion()
        for f in (good, noisy):
            f.push_gnss(fix(T))
        good.push_gnss(fix(T+1, e=10., accuracy=3.))
        noisy.push_gnss(fix(T+1, e=10., accuracy=30.))
        self.assertLess(noisy.x[0], good.x[0])
        self.assertEqual(noisy.last_gnss, T)
        self.assertEqual(good.last_gnss, T+1)

    def test_scenarios(self):
        for name in SCENARIOS:
            with self.subTest(name=name):
                metrics, rows, f = simulate(name)
                self.assertGreaterEqual(metrics['coverage95'], .90)
                self.assertLess(metrics['heading_rmse_deg'], 10.)
                if metrics['recovery_5s_error_m'] is not None:
                    self.assertLess(metrics['recovery_5s_error_m'], 15.)
                self.assertTrue(np.isfinite(f.P).all())
                if name in ('walking', 'dropout'):
                    self.assertIn('DEAD_RECKONING', metrics['transitions'])
                    self.assertGreater(metrics['outage_end_radius95_m'], 10.)
                if name == 'noisy_gnss':
                    self.assertTrue(any('innovation_rejected' in e['reason'] for e in f.events))

    def test_frozen_release_and_map_hashes(self):
        for name, expected in json.loads(Path('results/stage12/baseline_hashes.json').read_text()).items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(), expected, name)
        manifest = next(Path('results').glob('stage10*/G2_OFFLINE_V1.sha256'))
        for line in manifest.read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            p = Path(name)
            if not p.exists():
                p = manifest.parent/name
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), sha, name)


SCENARIOS = ['stationary', 'walking', 'driving', 'dropout', 'noisy_gnss',
             'sensor_degradation', 'timestamp_gap']

if __name__ == '__main__':
    unittest.main(verbosity=2)
