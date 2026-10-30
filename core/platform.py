"""The platform boundary.

Everything above this line is shared; everything below it is written once per
platform. The audit that produced this file found the boundary to be far smaller
than expected -- of 4,465 lines on the deployment path, only six capabilities are
platform-dependent, and four of those are already injectable.

A platform supplies these six. It supplies nothing else, and the core asks for
nothing else: no filesystem paths, no wall clock, no ``os`` module, no threads.

Units are SI and stated. A platform that converts incorrectly will pass its own
tests and fail the conformance suite, which is the point of having one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, Protocol, runtime_checkable


# --------------------------------------------------------------------------- 1
@runtime_checkable
class Clock(Protocol):
    """Time, separated so replay and recorded tests are deterministic.

    ``now()`` is UTC seconds and may jump (the user changes the clock, the
    network sets it). ``monotonic()`` never goes backwards and is the only one
    safe for measuring durations. The trip recorder already takes a clock; the
    map store and region manifests still call ``datetime.now`` directly and must
    be moved onto this before the port.
    """

    def now(self) -> float: ...
    def monotonic(self) -> float: ...


# --------------------------------------------------------------------------- 2
@runtime_checkable
class AssetReader(Protocol):
    """Read-only access to artifacts shipped inside the app bundle.

    Android: ``AssetManager.open``. iOS: ``Bundle.main.url(forResource:)``.
    Both already expose exactly this in the WebView hosts, which is why the
    existing scheme handler and the core can share one abstraction.

    The artifacts are the frozen release: the ONNX graph, the normaliser, the
    gate configuration. They are never written.
    """

    def exists(self, name: str) -> bool: ...
    def read_bytes(self, name: str) -> bytes: ...
    def read_text(self, name: str) -> str: ...


# --------------------------------------------------------------------------- 3
@runtime_checkable
class FileStore(Protocol):
    """A writable directory the app owns.

    Android: ``Context.getFilesDir()``. iOS: Application Support, with
    ``isExcludedFromBackup`` set -- a 580 MB trip database must not go to iCloud.

    ``free_bytes`` matters: the map store refuses an install that will not fit,
    and the recorder reserves headroom before a transaction.
    """

    def path_for(self, name: str) -> str: ...
    def exists(self, name: str) -> bool: ...
    def free_bytes(self) -> int: ...
    def atomic_replace(self, src: str, dst: str) -> None: ...
    def remove_tree(self, name: str) -> None: ...


# --------------------------------------------------------------------------- 4
@dataclass(frozen=True)
class RawSample:
    """One IMU sample, in the body frame, SI units, single UTC timebase.

    This is the normalising contract between Core Motion and the Android sensor
    stack -- the two deliver different frames, rates and clocks, and converting
    is the platform's job, not the core's.

    Android: ``TYPE_ACCELEROMETER`` is m/s^2 and ``TYPE_GYROSCOPE`` is rad/s
    already, but ``SensorEvent.timestamp`` is ``SystemClock.elapsedRealtimeNanos``
    and must be offset onto UTC once per session, not per sample.

    iOS: ``CMDeviceMotion.userAcceleration`` is in **g and excludes gravity** --
    it must be multiplied by 9.80665 and have gravity added back to match what
    G2 was trained on. ``rotationRate`` is already rad/s.
    ``CMDeviceMotion.timestamp`` is seconds since boot and needs the same offset.

    Getting either of these wrong produces a stream that looks plausible and
    fails conformance; that is the single highest-risk item in the port.
    """

    t_utc_s: float
    acc_mps2: tuple[float, float, float]
    gyro_rads: tuple[float, float, float]
    mag_ut: tuple[float, float, float] | None = None
    mag_trusted: bool = False
    declination_deg: float | None = None


@runtime_checkable
class SensorSource(Protocol):
    """A 10 Hz stream of :class:`RawSample`.

    Both platforms can deliver far faster; the core wants 10 Hz because that is
    what G2 was trained on. Decimation belongs here, not in the core.

    Android: ``SensorManager.registerListener`` with ``SENSOR_DELAY_GAME``.
    iOS: ``CMMotionManager.deviceMotionUpdateInterval = 0.1``.

    Background behaviour differs and the core cannot paper over it: Android
    needs a foreground service; iOS keeps the app alive only while a Core
    Location background mode is active. A trip recorder on iOS therefore depends
    on location updates running, even when the speed estimate does not.
    """

    def start(self, on_sample: Callable[[RawSample], None]) -> None: ...
    def stop(self) -> None: ...
    @property
    def is_running(self) -> bool: ...


# --------------------------------------------------------------------------- 5
@runtime_checkable
class LocationSource(Protocol):
    """GNSS fixes, already shaped like :class:`maps.location.LocationFix`.

    Android: ``FusedLocationProviderClient`` or raw ``LocationManager`` GPS.
    iOS: ``CLLocationManager`` with ``desiredAccuracy = kCLLocationAccuracyBest``.

    Both must map "the receiver did not report this" to ``None``, never to zero.
    iOS signals it with a **negative** ``horizontalAccuracy``, ``speed`` or
    ``course``; Android uses ``hasSpeed()`` / ``hasBearing()``. A platform that
    passes -1 through as a value will be rejected by the core's validator, which
    is the designed behaviour.

    iOS ``CLLocation.timestamp`` is already UTC. Android ``Location.getTime()``
    is UTC but ``getElapsedRealtimeNanos()`` is the one to align with the IMU.
    """

    def start(self, on_fix: Callable[[object], None]) -> None: ...
    def stop(self) -> None: ...
    @property
    def is_running(self) -> bool: ...


# --------------------------------------------------------------------------- 6
@runtime_checkable
class InferenceSession(Protocol):
    """The frozen G2 graph, loaded by the platform's ONNX Runtime build.

    Android: ``onnxruntime-android`` AAR. iOS: ``onnxruntime-objc`` pod. Both
    wrap the same C++ kernels, which is why the model boundary is the safest
    part of this port -- the Stage-4 golden vectors already pin it.

    Takes float32 (1, 15, 30) channel-first and returns ``(speed_mps, sigma)``.
    Must be single-threaded for reproducibility.
    """

    def run(self, window_chw: object) -> tuple[float, float]: ...


# ---------------------------------------------------------------------------
@dataclass
class Platform:
    """Everything the core needs from the device, in one object."""

    clock: Clock
    assets: AssetReader
    store: FileStore
    sensors: SensorSource
    location: LocationSource
    inference: InferenceSession

    def describe(self) -> dict:
        return {"clock": type(self.clock).__name__,
                "assets": type(self.assets).__name__,
                "store": type(self.store).__name__,
                "sensors": type(self.sensors).__name__,
                "location": type(self.location).__name__,
                "inference": type(self.inference).__name__}


#: What a platform must NOT do, collected where it will be read.
PLATFORM_CONTRACT = """
1. Deliver IMU at 10 Hz on a single UTC timebase shared with GNSS. Decimate on
   the platform side; never resample inside the core.
2. Convert to SI in the body frame. iOS Core Motion reports acceleration in g
   and without gravity; both must be corrected before the sample is handed over.
3. Report absent optional fields as null, never as zero or -1.
4. Never interpolate, smooth, or fill a gap. The core detects gaps and says so;
   a platform that hides one defeats the reliability gate.
5. Never open a socket. The core holds no network client and the apps declare no
   network permission; a platform layer must not reintroduce one.
6. Keep the trip database off cloud backup.
"""
