# Live runtime integration

The live build uses the same `com.offlinedrive.console` application, Java
Activity and WebView as the lightweight replay build. The raw SDK build cannot
package CPython or Python native wheels. `build-live.sh` adds a Gradle/Chaquopy
packaging path; `build.sh` remains the replay-only build and reports a missing
runtime if live navigation is requested.

## Build

The project wrapper pins Gradle 8.9 with its distribution SHA-256. The local
build environment uses isolated Temurin JDK 17.0.21, host CPython 3.11.18 and
Android SDK platform 35 under `android/.tools/`. Existing SDK build tools are
reused. No system Python is changed.

`build-live.sh` automatically selects these local tools when explicit environment
overrides are absent. Other machines can set `JAVA_HOME`, `ANDROID_HOME` and
`CHAQUOPY_BUILD_PYTHON` to compatible installations. `GRADLE_USER_HOME` defaults
to `android/.gradle-user-home`. The staging interpreter defaults to the existing
workspace `.venv/bin/python` and needs the existing Python dependencies used by
`system.build`.

From `android/`, run `./build-live.sh`. The installable output is
`offline-drive-live.apk` with `offline-drive-live.apk.sha256`; Gradle also keeps
`app/build/outputs/apk/debug/app-debug.apk`. It is version 1.1.0 (code 2), signed
with the existing project debug key, and includes arm64-v8a and x86_64 for Android
API 24+. It has the same package ID as the earlier replay build. For a previously populated dependency
cache, use `./build-live.sh --offline`. The initial build resolves Gradle plugins,
CPython, NumPy, pandas and the Android ONNX Runtime AAR. These are build-time
requirements; the installed application uses bundled code/assets and declares
no internet permission. No Python ONNX Runtime wheel or PyTorch is packaged.

The runtime uses Chaquopy 17.0.0, Python 3.11, AGP 8.7.3 and Android ONNX Runtime
1.20.0. NumPy 1.26.2 and pandas 2.1.3 use Chaquopy's Android native wheels. The complete
resolved Python package set is pinned in `requirements-android.txt`; its roles
are described in [PYTHON_DEPENDENCIES.md](PYTHON_DEPENDENCIES.md). The project
wrapper is included; isolated tool installations and caches are ignored build
artifacts. Dependency caching must be populated before an offline build.

`stage_runtime.py` copies runtime Python packages, the exact model/normaliser/gate
selected by `system.build.frozen_paths()`, and the local
`uk_iovnbd_corridor` map region. It does not bundle training data, checkpoints,
benchmark artifacts or the unroutable `.mwm` collection. Missing model files fail
staging; missing map coverage degrades navigation without replacing the position.
Assets are copied to app-private storage and SHA-256 checked before loading.
Content-versioned directories avoid reusing removed maps from an older APK.
Older content-version directories may be removed when the app is stopped to
reclaim storage. The recorder uses app-private `live-trips.sqlite`; backup remains
disabled.

## Operation and boundaries

- Start from the visible Activity and grant precise location. The location
  foreground service owns navigation across Activity/background transitions.
  Stop explicitly in the app. Process termination does not silently resume a
  drive; the existing trip recorder handles interrupted-record recovery.
- Native accelerometer and gyro are requested at 50 Hz and paired/decimated to
  nominal 10 Hz. Pair skew is limited to 25 ms. No gyro sample is reused, and
  missing samples remain gaps. Original timestamps and accuracy codes travel
  with unchanged phone-frame SI values. Optional magnetic readings stay raw and
  untrusted; they are not passed as a calibrated compass.
- One session clock offset converts monotonic IMU/GPS timestamps to UTC; wall
  clock adjustments during navigation do not reorder the engine stream. Receiver
  UTC is retained as GNSS metadata. Missing receiver fields remain null.
- The existing stationary bias estimator calibrates a contiguous opening sample
  run within 120 seconds. Before valid calibration, existing fusion checks
  determine whether IMU may be used. Stop/restart to retry a missed calibration.
  There is no new alignment or navigation algorithm.
- A 128-packet queue bounds input memory; overflow and obsolete samples are
  counted. One worker owns Python, inference, fusion, matching, routing and
  recording. Destination requests replace pending requests. Stopping discards
  pending inputs and flushes/closes the controller. In-flight Python/map calls
  finish before resources close; routing is not preemptible mid-call.
- The UI polls one latest snapshot at 5 Hz while visible. Backgrounding stops UI
  polling/animation, not the foreground navigation service. Map rendering uses
  bounded track history (600 positions) and nearby road segments (up to 400).
- Fusion's Position contract supplies raw position, velocity magnitude, course
  and uncertainty. A second display field contains the existing DirectedMatcher
  result. Missing/ambiguous/uncertain matches fall back to the raw estimate.
  Matching never writes into fusion. With no reliable course, the marker becomes
  a circle; phone body-x orientation is not substituted for vehicle heading.
- The live map interpolates only between delivered display positions over 200 ms,
  follows the marker, and supports north-up/heading-up. It never extrapolates or
  advances by route geometry. Guidance comes directly from OfflineNavigator.
- Replay is an explicit separate mode. Switching to replay stops live navigation;
  live mode never loads fixtures. The native bridge serves only the packaged
  origin, with frames/external navigation blocked.

## Build status and runtime limits

The embedded-runtime APK was built successfully with the pinned dependencies.
APK signing and ZIP alignment checks passed, and the bundled offline asset
hashes match the staged manifest. The merged manifest has no INTERNET permission.
No unsupported native dependency or packaging blocker remains for the declared
ABIs. This is a debug-signed installable APK, not a store release.

No device installation, navigation execution, tests or benchmarks were performed.
The only supplied road coverage is the UK IoVnBD corridor. There is no calibrated
magnetic-heading source, and the existing fusion engine retains its restrictions
when attitude or sensor calibration is unavailable.
