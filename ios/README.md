# MI native iOS

`MI.xcodeproj` is the SwiftUI application (`com.offlinedrive.console`, iOS 17+,
iPhone). Android is unchanged. `OfflineDrive/` and `project.yml` retain the
previous WebView replay host; the native target does not compile that host.

## Build on a Mac

1. Install full Xcode with an iOS SDK, then run `cd ios` from the repository.
2. Run `python3 scripts/prepare_runtime.py` if `Vendor/` is absent. It fetches
   CPython 3.13 iOS support b18 and NumPy 1.26.2 wheels for device and simulator,
   verifies pinned SHA-256 digests, and records those digests in `Vendor/downloads.json`.
   Desktop and Android wheels are never used. Downloads are build-time only.
3. Run `STAGING_PYTHON=/path/to/desktop/python ./build.sh`. This stages resources
   and regenerates `MI.xcodeproj` before invoking Xcode. The staging interpreter
   needs the repository's existing desktop NumPy/pandas dependencies. Staging
   copies the local model, normaliser, gate, original graph and road geometry,
   creates display-only binary road chunks and a local road-name search index.
4. Open `MI.xcodeproj` to run on a simulator. For a device/archive, select your
   own authorized development team and signing configuration in Xcode. None is
   supplied or invented. ONNX Runtime 1.20.0 resolves through Swift Package Manager.

`build.sh` stages resources and generates the project on Linux, then stops
without claiming an iOS build. Python support and device/simulator NumPy payloads
have been staged in this workspace. `scripts/package_python.py` selects the
correct architecture under Xcode, packages CPython's extension modules as signed
frameworks with `.fwork` markers, and relocates native dependencies. This Apple
link/signing phase has not run here.

`ios/inputs/` is the minimal, checksum-pinned set of model, normaliser, gate and
UK routing-region source assets needed by CI. The two required road graph `.npz`
files use Git LFS; both workflows enable LFS checkout. The staging script checks
`ios/inputs/manifest.json` before generating app resources, so CI does not depend
on ignored research directories such as `datasets/`, `results/` or `checkpoints/`.

## Remote macOS builds

The repository has no existing CI provider configuration. For GitHub, push the
repository and `.github/workflows/ios-build.yml`; pushes to `main`/`master`, pull
requests, and **Actions → MI iOS unsigned simulator build → Run workflow** build
the `MI` scheme on `macos-15` with Xcode 16.4 for the arm64 simulator. Logs,
the `.xcresult`, generated project metadata and unsigned `.app` are uploaded as
`mi-ios-unsigned-simulator-<run number>`. This is a simulator compilation only,
not an iPhone install check.

For a development IPA, protect a GitHub environment named `ios-signing` and add
environment secrets `IOS_CERTIFICATE_P12_BASE64`, `IOS_CERTIFICATE_PASSWORD`,
`IOS_PROVISIONING_PROFILE_BASE64`, `IOS_APPLE_TEAM_ID`, and
`IOS_CODE_SIGN_IDENTITY`. Optionally set repository variable `IOS_BUNDLE_ID`
(defaults to `com.offlinedrive.console`). Then manually run
`.github/workflows/ios-signed-device.yml` from the default branch after any
required environment approval. The workflow imports the certificate into a
temporary keychain, installs the profile, archives and exports with manual
development signing, then removes the signing material. It uploads the archive,
IPA (only when export succeeds), and build logs for seven days. Never put signing
material in the repository.

## Runtime connections

Core Motion/Core Location → bounded 128-message stream → one serial native
worker → embedded CPython → existing controller, preprocessing, calibration,
fusion, matcher, router and recorder → typed Swift snapshots → SwiftUI.

The C bridge accepts a fixed JSON command vocabulary; it does not execute code
strings. `_mi_native.infer` calls the native ONNX Runtime session with float32
`[1,15,30]` input named `imu_window` and outputs `speed_mps`/`speed_sigma`.
Weights, channel order, normalization and reliability gate remain in the existing
pipeline. No Core ML conversion or substitute inference model is introduced.
The shared `AndroidRuntime` Python adapter is reused because it has no Java or
Chaquopy imports; its injected inference object works on either platform.

## Deliberate iOS adaptation

A compatible pandas wheel was not found in the inspected CPython 3.13 iOS wheel
index. The live path uses pandas only for startup calibration's two rolling
statistics. The iOS staging script replaces `detect_stationary` with the small
NumPy implementation in `Python/mi_ios_calibration.py`. Centered window placement,
minimum counts, sample standard deviation (`ddof=1`), thresholds, original bias
estimator and downstream application are retained. NumPy's reduction order may
differ from pandas; equivalence has not been tested. Research-only pandas helpers
remain lazy and are not called by the runtime. Repository/Android preprocessing
and all navigation algorithms remain untouched.

## Native behavior

- Explore, route preview, active guidance, settings and recorded replay screens.
- Local road-name/coordinate search, routes from the existing graph, guidance,
  off-route/reroute/arrival states from the existing navigator.
- Offline Canvas rendering with bounded road-chunk cache, pan/zoom, north/heading
  up, recenter, route/destination overlays and separate raw/matched/display positions.
  Display interpolation never updates fusion or advances along route geometry.
- Accelerometer, gyro, device-motion, magnetometer and supported barometer input.
  Core Motion raw gravity-directed acceleration is converted to Android-compatible
  specific force using `-9.80665`; phone XYZ and gyro right-hand rad/s are retained.
  Raw g values and sensor timestamps stay in metadata. Magnetometer/barometer and
  device attitude are not falsely declared calibrated fusion measurements.
- Original Core Location times and available accuracy fields are retained. Core
  Location does not expose a guaranteed satellite-only provider; its accepted
  measured locations use the core's existing receiver-input contract with provider
  metadata. Negative/missing values remain absent.
- Startup calibration, protected app-private SQLite trip storage, backup exclusion,
  explicit history deletion, local recorded-trip selection and permission/status
  screens. Replay reads the existing checksummed trip history through a read-only
  bounded page API; corrupt entries are skipped and playback is capped at 20,000
  positions in memory. No account or analytics.
- Live acquisition stops before replay. Replay never feeds the navigation engine.

## Background and limits

An explicit setting enables supported background location and requests Always
permission. The location background mode and usage descriptions are configured.
IMU acquisition intentionally stops in the background. Suspension is a gap;
the UI retains the last measured point and marks it stale when updates stop,
without extrapolating it. Foreground resumption or location callbacks advance
the existing uncertainty logic. No unrestricted background IMU execution or
continuous dead reckoning is claimed. Force termination can interrupt flushing;
existing recorder recovery handles persisted interrupted trips on the next start.

Only the bundled UK IoVnBD corridor is supplied. Map settings report availability
and read-only bundled storage; arbitrary region import/download is not implemented.
The map draws bounded nearby road chunks rather than a global basemap. No magnetic
calibration source is available, so the existing fusion restrictions still apply.

The remote build workflows are prepared but have not been executed on macOS.
This Linux host has no Xcode, so Swift/iOS compilation, native framework linking,
signing, simulator/device behavior and IPA export remain unverified. The embedded
NumPy wheel metadata targets CPython 3.13 and arm64 iOS/device plus arm64/x86_64
iOS simulator; successful native loading still requires the macOS build. The
calibration adaptation preserves pandas window placement, `min_periods`, `ddof=1`
and thresholds, but NumPy reduction-order equivalence has not been measured.

Runtime references: [CPython iOS embedding](https://docs.python.org/3.13/using/ios.html),
[Python Apple support](https://github.com/beeware/Python-Apple-support),
[ONNX Runtime Swift package](https://github.com/microsoft/onnxruntime-swift-package-manager).
