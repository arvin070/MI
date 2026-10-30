"""Stage 15 -- the single offline-system controller.

Coordinates the modules validated in Stages 9-14 and implements none of their
behaviour again:

    sensors + calibration + quality  ->  fusion.OfflinePositionPipeline
    frozen G2 + reliability gate     ->  deploy.InferencePipeline (inside the above)
    offline maps + routing           ->  navigation.OfflineNavigator
    durable persistence              ->  trips.TripRecorder

The controller owns exactly three things those modules deliberately do not: the
system lifecycle, the batching policy that turns a 10 Hz sample stream into
occasional transactions, and failure isolation between subsystems.

Failure isolation is the reason this class exists rather than a script. A map
region that will not load must not stop position recording; a full disk must not
stop navigation; neither may discard data that is already durable. Each
subsystem therefore runs behind a guard that records the fault and degrades that
subsystem alone.

Nothing here fabricates a sample. If GNSS is absent, fusion says so and the
recorder stores the gap; if G2 has no window yet, the sample is recorded with a
`prediction_unavailable` issue rather than an invented speed.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from fusion.pipeline import OfflinePositionPipeline
from navigation.session import NavigationState, OfflineNavigator
from trips.records import StorageFailure, TripError, TripInput
from trips.store import TripRecorder

MODEL_VERSION = "G2_OFFLINE_V1"


class SystemState(str, Enum):
    IDLE = "IDLE"
    STARTING = "STARTING"
    READY = "READY"
    RECORDING = "RECORDING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"


@dataclass
class Health:
    """Per-subsystem condition. A degraded subsystem is named, never hidden."""

    positioning: bool = True
    navigation: bool = True
    recording: bool = True
    reasons: dict = field(default_factory=dict)
    faults: int = 0

    def fail(self, name, reason):
        setattr(self, name, False)
        self.reasons[name] = str(reason)[:200]
        self.faults += 1

    def clear(self, name):
        if not getattr(self, name):
            setattr(self, name, True)
            self.reasons.pop(name, None)

    def to_dict(self):
        return dict(positioning=self.positioning, navigation=self.navigation,
                    recording=self.recording, reasons=dict(self.reasons),
                    faults=self.faults,
                    degraded=[k for k in ("positioning", "navigation", "recording")
                              if not getattr(self, k)])


class InferenceTap:
    """Delegates to the frozen inference pipeline and keeps its last output.

    ``OfflinePositionPipeline`` consumes the pipeline's verdict internally and
    returns only the fused position, but the recorder needs the prediction as
    well. Wrapping is how that is obtained without editing a validated module:
    ``fusion/pipeline.py`` is hash-pinned by the Stage-14 baseline, so changing
    it to expose one attribute would break a check that exists for good reason.
    """

    def __init__(self, inner):
        self.inner = inner
        self.last = None
        self.calls = 0
        self.emitted = 0

    def push(self, t, acc, gyro, **kw):
        out = self.inner.push(t, acc, gyro, **kw)
        self.calls += 1
        if out is not None:
            self.last = out
            self.emitted += 1
        return out

    def __getattr__(self, name):
        return getattr(self.inner, name)


class OfflineSystem:
    """One controller over the validated offline stack."""

    def __init__(self, position: OfflinePositionPipeline,
                 navigator: OfflineNavigator | None,
                 recorder: TripRecorder, *,
                 tap: InferenceTap | None = None,
                 batch_size: int = 50, flush_interval_s: float = 2.0,
                 max_buffer: int = 5000, map_error: str = ""):
        self.position = position
        self.navigator = navigator
        self.recorder = recorder
        self.tap = tap
        self.batch_size = int(batch_size)
        self.flush_interval_s = float(flush_interval_s)
        self.max_buffer = int(max_buffer)
        self.state = SystemState.IDLE
        self.health = Health()
        if navigator is None:
            self.health.fail("navigation", map_error or "no routing region loaded")
        self.trip_id = None
        self._rev = 0
        self.recovered = list(getattr(recorder, "recovered_ids", []) or [])
        self._buffer: list[TripInput] = []
        self._last_flush_t = None
        self.stats = dict(imu=0, gnss=0, buffered=0, written=0, duplicates=0,
                          dropped_overflow=0, flushes=0, flush_failures=0,
                          nav_updates=0, nav_errors=0, reroutes=0,
                          predictions=0, prediction_gaps=0)

    # -- guards ---------------------------------------------------------------
    @contextmanager
    def _guard(self, subsystem, exceptions):
        """Contain a subsystem fault. Never let it reach the caller as a crash."""
        try:
            yield
            self.health.clear(subsystem)
        except exceptions as e:
            self.health.fail(subsystem, e)

    # -- lifecycle -------------------------------------------------------------
    def startup(self) -> dict:
        self.state = SystemState.STARTING
        self.state = SystemState.READY
        return self.status()

    def start_trip(self, timestamp: float) -> str | None:
        with self._guard("recording", (TripError, OSError)):
            self.trip_id = self.recorder.start(timestamp)
            self.state = SystemState.RECORDING
            self._last_flush_t = timestamp
        return self.trip_id

    def attach(self, trip_id: str, timestamp: float) -> bool:
        """Re-attach to a trip recovered from an interrupted process."""
        ok = False
        with self._guard("recording", (TripError, OSError)):
            self.recorder.attach(trip_id)
            self.recorder.resume(timestamp)
            self.trip_id = trip_id
            self.state = SystemState.RECORDING
            self._last_flush_t = timestamp
            ok = True
        return ok

    def pause(self, timestamp):
        self.flush()
        with self._guard("recording", (TripError, OSError)):
            self.recorder.pause(timestamp)
            self.state = SystemState.PAUSED

    def resume(self, timestamp):
        with self._guard("recording", (TripError, OSError)):
            self.recorder.resume(timestamp)
            self.state = SystemState.RECORDING
            self._last_flush_t = timestamp

    def complete(self, timestamp):
        self.flush()
        with self._guard("recording", (TripError, OSError)):
            self.recorder.complete(timestamp)
            self.state = SystemState.READY
            self.trip_id = None

    def fail_trip(self, timestamp, reason):
        self.flush()
        with self._guard("recording", (TripError, OSError)):
            self.recorder.fail(timestamp, reason)
            self.state = SystemState.READY
            self.trip_id = None

    def shutdown(self):
        self.flush()
        with self._guard("recording", (TripError, OSError)):
            self.recorder.close()
        self.state = SystemState.STOPPED

    # -- navigation --------------------------------------------------------------
    def set_destination(self, destination, timestamp=None) -> str | None:
        """Plan a route to a destination. Returns the navigation state reached."""
        if self.navigator is None:
            return None
        out = None
        with self._guard("navigation", (Exception,)):
            fused = self.position.map.current()
            out = self.navigator.start(destination, fused, now=timestamp)
        return None if out is None else str(getattr(out.state, "value", out.state))

    # -- data in ------------------------------------------------------------------
    def push_imu(self, t, acc, gyro, **kw):
        """One raw IMU sample: calibration, quality, G2, fusion, nav, record."""
        self.stats["imu"] += 1
        fused = None
        with self._guard("positioning", (Exception,)):
            fused = self.position.push_raw(t, acc, gyro, **kw)
        if fused is None:
            return None
        nav = self._navigate(fused, t)
        self._offer(t, fused, nav)
        return fused

    def push_gnss(self, fix, now=None):
        self.stats["gnss"] += 1
        fused = None
        with self._guard("positioning", (Exception,)):
            fused = self.position.push_gnss(fix, now)
        return fused

    def _navigate(self, fused, t):
        # No destination means nothing to navigate against. The navigator would
        # return an IDLE output on every sample; recording that adds bytes and
        # says nothing, so the sample is stored with navigation absent instead.
        if self.navigator is None or self.navigator.route is None:
            return None
        nav = None
        try:
            nav = self.navigator.update(
                fused, now=t, raw_gnss=self.position.map.raw_gnss,
                prediction=self.tap.last if self.tap else None)
            self.stats["nav_updates"] += 1
            self.health.clear("navigation")
            if nav is not None and getattr(nav, "route_revision", 0) > self._rev:
                self.stats["reroutes"] += 1
                self._rev = nav.route_revision
        except Exception as e:                       # noqa: BLE001 - isolate nav
            self.stats["nav_errors"] += 1
            self.health.fail("navigation", e)
        return nav

    # -- buffering and durability ---------------------------------------------------
    def _offer(self, t, fused, nav):
        if self.state is not SystemState.RECORDING or self.trip_id is None:
            return
        pred = self.tap.last if self.tap else None
        if pred is not None and abs(t - getattr(pred, "t", t)) > 1e-9:
            pred = None                    # a stale window is not this sample's
        if pred is None:
            self.stats["prediction_gaps"] += 1
        else:
            self.stats["predictions"] += 1
        if len(self._buffer) >= self.max_buffer:
            # Storage has been failing long enough to threaten memory. Drop the
            # oldest *unwritten* sample and count it. Nothing durable is touched.
            self._buffer.pop(0)
            self.stats["dropped_overflow"] += 1
        self._buffer.append(TripInput(t, fused, nav, self.position.map.raw_gnss,
                                      pred, MODEL_VERSION if pred else None))
        self.stats["buffered"] += 1
        due = (len(self._buffer) >= self.batch_size
               or (self._last_flush_t is not None
                   and t - self._last_flush_t >= self.flush_interval_s))
        if due:
            self.flush(t)

    def flush(self, t=None) -> int:
        """Commit the buffer. A storage fault keeps the buffer for the next try."""
        if not self._buffer or self.trip_id is None:
            return 0
        batch = list(self._buffer)
        written = 0
        try:
            receipt = self.recorder.record_batch(batch)
            written = receipt.inserted
            self.stats["written"] += receipt.inserted
            self.stats["duplicates"] += receipt.duplicates
            self.stats["flushes"] += 1
            self._buffer.clear()
            self.health.clear("recording")
        except StorageFailure as e:
            # Transient: the transaction rolled back, so the buffer is still the
            # only copy. Keep it and retry rather than losing samples.
            self.stats["flush_failures"] += 1
            self.health.fail("recording", e)
        except (TripError, ValueError) as e:
            # Structural: this batch will never be accepted. Dropping it would
            # be silent data loss, so it is surfaced and the buffer cleared to
            # keep the system live.
            self.stats["flush_failures"] += 1
            self.health.fail("recording", e)
            self._buffer.clear()
        if t is not None:
            self._last_flush_t = t
        return written

    # -- reporting -------------------------------------------------------------------
    def status(self) -> dict:
        nav_state = None
        if self.navigator is not None:
            latest = self.navigator.latest
            nav_state = (NavigationState.IDLE.value if latest is None
                         else str(getattr(latest.state, "value", latest.state)))
        fused = self.position.map.current()
        return dict(
            state=self.state.value, trip_id=self.trip_id,
            recovered_trips=list(self.recovered),
            health=self.health.to_dict(),
            fusion_state=(None if fused is None
                          else str(getattr(fused.state, "value", fused.state))),
            navigation_state=nav_state,
            buffered=len(self._buffer),
            model_version=MODEL_VERSION,
            # The core holds no network client at all (verified by the Stage-15
            # import audit), so this is a constant, not a counter.
            network_used=False,
            inference=dict(calls=self.tap.calls, emitted=self.tap.emitted)
            if self.tap else None,
            stats=dict(self.stats))

    def summary(self, trip_id=None):
        tid = trip_id or self.trip_id
        if tid is None:
            return None
        try:
            return self.recorder.detail(tid)
        except (TripError, OSError) as e:
            self.health.fail("recording", e)
            return None
