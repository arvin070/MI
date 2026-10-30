#!/usr/bin/env python3
"""Stage 15 integration tests: module boundaries, and failure/recovery transitions.

    .venv/bin/python -m scripts.test_offline_system

These exercise the seams between validated modules rather than the modules
themselves -- each of those has its own suite. What is checked here is that a
fault in one subsystem is contained by the controller and that the lifecycle
survives a process that is killed mid-trip.
"""
from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.preprocessing import BiasEstimate  # noqa: E402
from deploy.gate import GateState  # noqa: E402
from fusion.engine import FusionState  # noqa: E402
from maps.location import FixSource, LocationFix  # noqa: E402
from navigation.session import NavigationState  # noqa: E402
from system.build import build_inference, build_system, load_region, verify_frozen  # noqa: E402
from system.controller import MODEL_VERSION, SystemState  # noqa: E402
from trips.records import StorageFailure  # noqa: E402
from trips.store import TripHistory  # noqa: E402

T = 1_700_000_000.0
CAL = BiasEstimate(np.zeros(3), 0.0, 30, True)
#: A UK-like magnetic field (~48 uT, steep inclination) for a flat phone. The
#: fusion filter can only establish absolute attitude from a trusted
#: magnetometer, so tests that need dead reckoning must supply one, exactly as a
#: platform would. See test_dead_reckoning_requires_a_trusted_magnetometer.
MAG = dict(calibrated_mag=[0.0, 20.0, -44.0], mag_trusted=True, declination_deg=0.0)
_REGION = [None]


def region():
    if _REGION[0] is None:
        _REGION[0] = load_region()[0]
    return _REGION[0]


def gnss(t, lat=52.0, lon=-1.0, speed=12.0, acc=5.0, heading=0.0):
    return LocationFix(lat, lon, t, accuracy_m=acc, speed_mps=speed,
                       heading_deg=heading, source=FixSource.GNSS)


class SystemTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="stage15_"))
        self.sys = build_system(self.dir / "trips.sqlite", CAL, region=region())
        self.sys.startup()

    def tearDown(self):
        try:
            self.sys.shutdown()
        except Exception:                            # noqa: BLE001
            pass

    def drive(self, n, start=0, gnss_every=10, lat=52.0, lon=-1.0, step=2e-5,
              accel=(0.0, 0.0, 9.81), gyro=(0.0, 0.0, 0.0), mag=True):
        """Feed n IMU samples at 10 Hz with GNSS every `gnss_every` samples."""
        kw = MAG if mag else {}
        for i in range(start, start + n):
            t = T + i * 0.1
            if gnss_every and i % gnss_every == 0:
                self.sys.push_gnss(gnss(t, lat + i * step, lon), now=t)
            self.sys.push_imu(t, list(accel), list(gyro), **kw)
        return T + (start + n) * 0.1

    # -- 1/3: lifecycle -------------------------------------------------------
    def test_lifecycle_start_pause_resume_complete(self):
        self.assertEqual(self.sys.state, SystemState.READY)
        trip = self.sys.start_trip(T)
        self.assertEqual(self.sys.state, SystemState.RECORDING)
        end = self.drive(40)
        self.sys.pause(end)
        self.assertEqual(self.sys.state, SystemState.PAUSED)
        paused = self.sys.summary(trip)["sample_count"]
        self.drive(10, start=40)                     # ignored while paused
        self.assertEqual(self.sys.summary(trip)["sample_count"], paused)
        self.sys.resume(T + 6.0)
        self.assertEqual(self.sys.state, SystemState.RECORDING)
        self.drive(40, start=60)
        self.sys.complete(T + 12.0)
        s = self.sys.summary(trip)
        self.assertEqual(s["state"], "COMPLETED")
        self.assertEqual(s["sample_count"], 80)
        self.assertEqual(self.sys.state, SystemState.READY)
        self.assertIsNone(self.sys.trip_id)

    # -- 6/7: G2 runs continuously and is recorded ---------------------------
    def test_g2_runs_continuously_and_is_persisted(self):
        trip = self.sys.start_trip(T)
        self.drive(120)
        self.sys.complete(T + 12.0)
        st = self.sys.status()
        self.assertEqual(st["inference"]["calls"], 120)
        self.assertEqual(st["inference"]["emitted"], 120)
        self.assertEqual(st["stats"]["prediction_gaps"], 0)
        s = self.sys.summary(trip)
        self.assertEqual(s["prediction_count"], 120)
        counts = s["prediction_state_counts"]
        self.assertEqual(sum(counts.values()), 120)
        # the first window-length of samples cannot be reliable: G2 is not warm
        self.assertEqual(counts.get("INVALID", 0), 29)
        self.assertGreater(counts.get("RELIABLE", 0), 0)
        rows = self.sys.recorder.samples(trip, limit=200)["items"]
        p = [r for r in rows if r["payload"].get("prediction_id")]
        self.assertEqual(len(p), 120)
        db = sqlite3.connect(self.dir / "trips.sqlite")
        vs = {r[0] for r in db.execute(
            "select distinct json_extract(payload_json,'$.model_version') "
            "from predictions")}
        db.close()
        self.assertEqual(vs, {MODEL_VERSION})

    # -- 4: GNSS -> fused -> dead reckoning -> fused -> GNSS ------------------
    def test_gnss_loss_falls_back_to_dead_reckoning_and_recovers(self):
        self.sys.start_trip(T)
        phases = {"gnss": set(), "outage": set(), "restored": set()}

        def step(i, with_gnss, bucket):
            t = T + i * 0.1
            if with_gnss and i % 10 == 0:
                self.sys.push_gnss(gnss(t, 52.0 + i * 2e-5), now=t)
            self.sys.push_imu(t, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0], **MAG)
            o = self.sys.position.map.current()
            if o is not None:
                phases[bucket].add(str(getattr(o.state, "value", o.state)))

        for i in range(0, 40):
            step(i, True, "gnss")
        for i in range(40, 260):            # 22 s with no fix
            step(i, False, "outage")
        for i in range(260, 320):
            step(i, True, "restored")
        self.sys.complete(T + 32.1)

        self.assertTrue({"GNSS", "FUSED"} & phases["gnss"], phases["gnss"])
        self.assertIn(FusionState.DEAD_RECKONING.value, phases["outage"],
                      f"no dead reckoning during the outage: {phases['outage']}")
        # A long outage must eventually stop claiming dead-reckoning quality.
        self.assertIn(FusionState.DEGRADED.value, phases["outage"],
                      "uncertainty growth never downgraded the state")
        self.assertTrue({"GNSS", "FUSED"} & phases["restored"],
                        f"fusion did not recover when GNSS returned: {phases['restored']}")
        self.assertFalse(self.sys.health.to_dict()["degraded"])

    def test_dead_reckoning_requires_a_trusted_magnetometer(self):
        """A documented system limitation, pinned so it cannot regress silently.

        Absolute attitude is bootstrapped only from a trusted magnetometer plus
        declination. Without one the filter never establishes a rotation, so a
        GNSS outage degrades instead of dead-reckoning. It reports that honestly
        rather than propagating a position it cannot justify.
        """
        self.sys.start_trip(T)
        states = set()
        for i in range(260):
            t = T + i * 0.1
            if i < 40 and i % 10 == 0:
                self.sys.push_gnss(gnss(t, 52.0 + i * 2e-5), now=t)
            self.sys.push_imu(t, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])   # no mag
            o = self.sys.position.map.current()
            if o is not None and i >= 40:
                states.add(str(getattr(o.state, "value", o.state)))
        self.sys.complete(T + 26.1)
        self.assertNotIn(FusionState.DEAD_RECKONING.value, states, states)
        self.assertIn(FusionState.DEGRADED.value, states, states)
        self.assertFalse(self.sys.position.fusion.imu_good)

    def test_missing_gnss_entirely_still_records(self):
        trip = self.sys.start_trip(T)
        for i in range(60):                          # IMU only, never a fix
            self.sys.push_imu(T + i * 0.1, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
        self.sys.complete(T + 6.0)
        s = self.sys.summary(trip)
        self.assertEqual(s["sample_count"], 60)
        self.assertEqual(s["valid_position_count"], 0)   # honest: no position
        self.assertEqual(s["distance_m"], 0.0)
        rows = self.sys.recorder.samples(trip, limit=5)["items"]
        self.assertIn("fused_position_invalid_unavailable_or_unsynchronised",
                      rows[0]["payload"]["issues"])

    # -- 5: maps, matching, routing, progress, rerouting ---------------------
    def test_routing_progress_and_reroute_offline(self):
        g = region().graph
        deg = np.diff(g.indptr)
        big = set(g.largest_component_nodes().tolist())
        cand = np.array([n for n in np.flatnonzero(deg >= 3) if n in big])
        rng = np.random.default_rng(3)
        route = None
        for _ in range(20):
            a = int(rng.choice(cand))
            d = np.hypot((g.node_lat[cand] - g.node_lat[a]) * 111_320.0,
                         (g.node_lon[cand] - g.node_lon[a]) * 111_320.0
                         * np.cos(np.radians(52.0)))
            near = cand[(d > 2_000) & (d < 5_000)]
            if not len(near):
                continue
            b = int(rng.choice(near))
            try:
                route = g.route_nodes(a, b)
                break
            except Exception:                        # noqa: BLE001
                continue
        self.assertIsNotNone(route, "no ground-truth route available")
        lats, lons = route.lats, route.lons
        from maps.location import bearing_deg
        self.sys.start_trip(T)
        n = min(len(lats), 200)

        def drive_point(i, t):
            j = min(i + 1, n - 1)
            hdg = bearing_deg(float(lats[i]), float(lons[i]),
                              float(lats[j]), float(lons[j])) if j != i else 0.0
            self.sys.push_gnss(gnss(t, float(lats[i]), float(lons[i]),
                                    heading=hdg), now=t)
            self.sys.push_imu(t, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0], **MAG)

        # Warm the filter by actually moving along the road. A directed matcher
        # compares travel heading against road bearing, so a stationary warm-up
        # claiming an arbitrary heading is correctly rejected as off-route.
        for i in range(12):
            drive_point(i, T + i * 0.1)
        st = self.sys.set_destination((float(lats[-1]), float(lons[-1])), T + 1.2)
        self.assertEqual(st, NavigationState.ACTIVE.value, st)
        self.assertGreater(self.sys.navigator.route.distance_m, 500)

        for i in range(12, n):
            drive_point(i, T + i * 0.1)
        nav = self.sys.navigator.latest
        self.assertIsNotNone(nav)
        self.assertGreater(nav.distance_along_m, 0.0)
        self.assertLess(nav.remaining_m, self.sys.navigator.route.distance_m)
        self.assertGreater(self.sys.stats["nav_updates"], 100)
        self.sys.complete(T + n * 0.1 + 1)
        # the route snapshot is stored once and referenced, not per sample
        db = sqlite3.connect(self.dir / "trips.sqlite")
        self.assertGreaterEqual(db.execute("select count(*) from routes").fetchone()[0], 1)
        self.assertLessEqual(db.execute("select count(*) from routes").fetchone()[0], 3)
        db.close()

    # -- 8: a missing map region degrades navigation only --------------------
    def test_missing_map_region_degrades_navigation_only(self):
        d = Path(tempfile.mkdtemp(prefix="nomap_"))
        s = build_system(d / "t.sqlite", CAL, region_id="does_not_exist",
                         store=d / "empty_store")
        s.startup()
        self.assertFalse(s.health.navigation)
        self.assertTrue(s.health.positioning and s.health.recording)
        self.assertIn("not installed", s.health.reasons["navigation"])
        trip = s.start_trip(T)
        for i in range(40):
            t = T + i * 0.1
            if i % 10 == 0:
                s.push_gnss(gnss(t, 52.0 + i * 2e-5), now=t)
            s.push_imu(t, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
        self.assertIsNone(s.set_destination((52.1, -1.0), T + 4.0))
        s.complete(T + 4.1)
        self.assertEqual(s.summary(trip)["sample_count"], 40)
        self.assertGreater(s.summary(trip)["valid_position_count"], 0)
        s.shutdown()

    def test_unroutable_destination_is_reported_not_faked(self):
        self.sys.start_trip(T)
        self.sys.push_gnss(gnss(T, 52.0, -1.0), now=T)
        self.sys.push_imu(T, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
        st = self.sys.set_destination((0.0, 0.0), T)   # far outside the region
        self.assertNotEqual(st, NavigationState.ACTIVE.value)
        self.assertIsNone(self.sys.navigator.route)
        self.sys.complete(T + 1.0)

    # -- 8: bad sensors ------------------------------------------------------
    def test_bad_sensor_samples_do_not_crash_or_fabricate(self):
        trip = self.sys.start_trip(T)
        self.sys.push_gnss(gnss(T), now=T)
        for i in range(40):
            t = T + i * 0.1
            acc = [float("nan"), 0.0, 9.81] if i % 7 == 0 else [0.0, 0.0, 9.81]
            gyr = [0.0, 0.0, 1e6] if i % 11 == 0 else [0.0, 0.0, 0.0]
            self.sys.push_imu(t, acc, gyr)
        self.sys.complete(T + 4.1)
        s = self.sys.summary(trip)
        self.assertGreater(s["sample_count"], 0)
        self.assertTrue(self.sys.health.positioning)
        rows = self.sys.recorder.samples(trip, limit=100)["items"]
        self.assertTrue(any(r["payload"]["issues"] for r in rows),
                        "bad sensors produced no recorded issue")
        self.assertTrue(self.sys.recorder.audit(trip)["ok"])

    def test_unreliable_predictions_are_labelled_not_dropped(self):
        trip = self.sys.start_trip(T)
        self.sys.push_gnss(gnss(T), now=T)
        for i in range(80):                      # violent shaking -> gate rejects
            t = T + i * 0.1
            a = [40.0 * (-1) ** i, 30.0 * (-1) ** i, 9.81]
            self.sys.push_imu(t, a, [5.0 * (-1) ** i, 0.0, 0.0])
        self.sys.complete(T + 8.1)
        s = self.sys.summary(trip)
        self.assertEqual(s["prediction_count"], 80)
        states = s["prediction_state_counts"]
        self.assertTrue(set(states) - {"RELIABLE"},
                        f"gate never flagged shaken input: {states}")
        self.assertEqual(sum(states.values()), 80)

    # -- 8: storage errors ---------------------------------------------------
    def test_storage_failure_keeps_buffer_and_recovers(self):
        trip = self.sys.start_trip(T)
        self.drive(20)
        self.sys.flush()                      # make the pre-failure count durable
        before = self.sys.summary(trip)["sample_count"]
        self.assertEqual(before, 20)
        real = self.sys.recorder.record_batch
        self.sys.recorder.record_batch = lambda b: (_ for _ in ()).throw(
            StorageFailure("SQLITE_FULL: disk is full"))
        for i in range(20, 70):
            t = T + i * 0.1
            self.sys.push_imu(t, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
        self.assertFalse(self.sys.health.recording)
        self.assertGreater(self.sys.stats["flush_failures"], 0)
        self.assertGreater(len(self.sys._buffer), 0)          # nothing thrown away
        self.assertEqual(self.sys.summary(trip)["sample_count"], before)
        self.sys.recorder.record_batch = real                 # disk freed
        self.sys.flush()
        self.assertTrue(self.sys.health.recording)
        self.assertEqual(self.sys.summary(trip)["sample_count"], before + 50)
        self.assertEqual(self.sys.stats["dropped_overflow"], 0)
        self.sys.complete(T + 8.0)

    def test_buffer_overflow_is_bounded_and_counted(self):
        self.sys.max_buffer = 25
        trip = self.sys.start_trip(T)
        self.sys.recorder.record_batch = lambda b: (_ for _ in ()).throw(
            StorageFailure("disk full"))
        for i in range(200):
            self.sys.push_imu(T + i * 0.1, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
        self.assertLessEqual(len(self.sys._buffer), 25)
        self.assertGreater(self.sys.stats["dropped_overflow"], 0)
        self.assertEqual(self.sys.stats["dropped_overflow"] + len(self.sys._buffer)
                         + self.sys.stats["written"], 200)

    # -- 3/8: process interruption and restart -------------------------------
    def test_process_kill_recovers_trip_and_continues(self):
        script = ROOT / "scripts" / "_stage15_worker.py"
        db = self.dir / "kill.sqlite"
        p = subprocess.Popen([sys.executable, str(script), str(db)],
                             stdout=subprocess.PIPE, text=True, cwd=str(ROOT))
        trip = json.loads(p.stdout.readline())["trip"]
        acked = 0
        for _ in range(6):
            line = p.stdout.readline()
            if not line:
                break
            acked = json.loads(line)["written"]
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        self.assertGreater(acked, 0)

        h = TripHistory(db)
        n = h.db.execute("select count(*) from samples where trip_id=?",
                         (trip,)).fetchone()[0]
        h.close()
        self.assertGreaterEqual(n, acked, "acknowledged samples were lost")

        s2 = build_system(db, CAL, region=region())
        s2.startup()
        self.assertEqual(s2.recovered, [trip], "interrupted trip not recovered")
        self.assertEqual(s2.summary(trip)["state"], "PAUSED")
        self.assertTrue(s2.attach(trip, T + 9000.0))
        for i in range(30):
            s2.push_imu(T + 9001.0 + i * 0.1, [0.0, 0.0, 9.81], [0.0, 0.0, 0.0])
        s2.complete(T + 9010.0)
        s = s2.summary(trip)
        self.assertEqual(s["state"], "COMPLETED")
        self.assertEqual(s["trip_id"], trip)               # immutable identity
        self.assertGreaterEqual(s["sample_count"], n + 30)
        self.assertGreaterEqual(s["interruptions"], 1)
        self.assertTrue(s2.recorder.audit(trip)["ok"])
        s2.shutdown()

    # -- 12: no network, and the release is untouched ------------------------
    def test_system_modules_hold_no_network_client(self):
        """No module of the running system imports a network client directly.

        `urllib` is present transitively because `data.preprocessing` imports
        pandas for the calibration dataclass; pandas pulls it in. That is an
        import, not a use, and the socket-blocked run below is what actually
        establishes offline operation. The direct check is the one that would
        catch a network client being added to this stack.
        """
        out = subprocess.run(
            [sys.executable, "-c",
             "import sys,json;sys.path.insert(0,'.');"
             "import system.build, system.controller, fusion.pipeline,"
             "navigation.session, trips.store, deploy.pipeline;"
             "NET={'urllib','urllib.request','http.client','requests','aiohttp','httpx','socket','ssl'};"
             "d={n:sorted({v.__name__ for v in vars(m).values() "
             "if getattr(v,'__class__',None).__name__=='module' and v.__name__ in NET}) "
             "for n,m in sys.modules.items() "
             "if n.split('.')[0] in {'system','fusion','navigation','trips','deploy','maps'}};"
             "print(json.dumps({k:v for k,v in d.items() if v}))"],
            capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(out.returncode, 0, out.stderr[-400:])
        direct = json.loads(out.stdout)
        self.assertEqual(direct, {}, f"direct network imports: {direct}")

    def test_full_trip_runs_with_sockets_blocked(self):
        """Item 12: the real offline requirement, enforced at the socket layer."""
        db = self.dir / "offline.sqlite"
        code = (
            "import socket\n"
            "def _deny(*a, **k): raise OSError('network disabled')\n"
            "socket.socket.connect = _deny\n"
            "socket.socket.connect_ex = _deny\n"
            "socket.create_connection = _deny\n"
            "socket.getaddrinfo = _deny\n"
            "socket.gethostbyname = _deny\n"
            "import sys, json; sys.path.insert(0,'.')\n"
            "import numpy as np\n"
            "from data.preprocessing import BiasEstimate\n"
            "from system.build import build_system\n"
            "from maps.location import LocationFix, FixSource\n"
            f"s = build_system({str(db)!r}, BiasEstimate(np.zeros(3),0.,30,True))\n"
            "s.startup(); T=1700000000.0\n"
            "trip = s.start_trip(T)\n"
            "for i in range(200):\n"
            "    t = T + i*0.1\n"
            "    if i%10==0: s.push_gnss(LocationFix(52.0+i*2e-5,-1.0,t,accuracy_m=5,"
            "speed_mps=12,heading_deg=0,source=FixSource.GNSS), now=t)\n"
            "    s.push_imu(t,[0.,0.,9.81],[0.,0.,0.],calibrated_mag=[0.,20.,-44.],"
            "mag_trusted=True,declination_deg=0.)\n"
            "s.complete(T+20.1)\n"
            "d = s.summary(trip); st = s.status()\n"
            "print(json.dumps({'samples': d['sample_count'], 'predictions': d['prediction_count'],"
            "'valid': d['valid_position_count'], 'nav': st['navigation_state'],"
            "'degraded': st['health']['degraded'], 'fusion': st['fusion_state']}))\n"
            "s.shutdown()\n")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, cwd=str(ROOT))
        self.assertEqual(out.returncode, 0, out.stderr[-1200:])
        r = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(r["samples"], 200)
        self.assertEqual(r["predictions"], 200)
        self.assertGreater(r["valid"], 150)
        self.assertEqual(r["degraded"], [])
        self.assertIn(r["fusion"], ("GNSS", "FUSED"))

    def test_frozen_release_is_untouched(self):
        v = verify_frozen()
        self.assertTrue(v["ok"], v["mismatched"])
        self.assertTrue(v["checkpoint_frozen"])
        self.assertGreaterEqual(v["checked"], 17)


if __name__ == "__main__":
    unittest.main(verbosity=2)
