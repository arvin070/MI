# Offline Drive — Android

Live integration is implemented in the same app. See [LIVE_RUNTIME.md](LIVE_RUNTIME.md)
for embedded-Python packaging, prerequisites, sensor timing, lifecycle, and current
deployment limitations. Use `./build-live.sh` for live navigation; `./build.sh`
retains the lightweight replay build described below. The completed live APK is
`offline-drive-live.apk` (version 1.1.0/code 2, project debug key, arm64-v8a and
x86_64). The Gradle wrapper and isolated toolchain are configured; the build no
longer requires a global Gradle or system Python change.

## Original replay build

`offline-drive.apk` wraps the `frontend/` console in a WebView. Built, installed
and verified on an `android-34` emulator, including a cold start in airplane mode.

```
./build.sh                 # -> android/offline-drive.apk
adb install -r offline-drive.apk
```

| | |
|---|---|
| package | `com.offlinedrive.console` |
| min / target SDK | 24 (Android 7.0) / 34 |
| size | 62 KB |
| signing | local debug keystore, generated on first build |

## Why there is no Gradle

For a WebView console Gradle buys nothing and costs an AGP/Gradle/JDK version
matrix plus a dependency download. In a project whose whole point is working
without a network, a build that needs one is the wrong default. `build.sh` drives
`aapt2`, `javac`, `d8`, `zipalign` and `apksigner` directly — all local, about
two seconds.

It needs `d8` from **build-tools 36.0.0**; the 34.0.0 copy (R8 8.2.2) crashes
with a null-pointer on JDK 25. Everything else works on either.

## The offline guarantee, in two places

The app **declares no `INTERNET` permission**. Even if a future change tried to
reach the network, the platform would refuse the socket.

It also cannot accidentally need one. The console fetches its state as JSON, and
browsers block cross-origin `fetch` from `file://` — a naive `file:///android_asset`
build shows an empty screen. Rather than add `androidx.webkit`, `MainActivity`
intercepts requests for a synthetic origin (`https://assets.offlinedrive.local/`)
and answers them from the APK's own assets. Any other host is refused in the
interceptor as well.

Verified on device: installed with airplane mode enabled, cold-started, every
screen renders and the live replay runs.

## Sensors and live navigation

The native bridge, foreground navigation service and bounded sensor acquisition
are shared Java sources. The live build additionally packages CPython, the existing
Python navigation core and frozen artifacts. The lightweight build reports that
the live runtime is absent; it does not substitute fixtures for live output.

The live screen supports actual fused position, uncertainty, speed/course,
separate road matching, local road geometry and destination guidance. Replay
remains a separate mode. These additions have not been validated on-device.

## Layout

```
app/src/main/
  AndroidManifest.xml
  java/com/offlinedrive/console/MainActivity.java   WebView + asset interceptor
  res/                                              theme, strings, adaptive icon
  assets/                                           copied from frontend/ at build time
```

`assets/` is not checked in — `build.sh` copies `frontend/` into it every build, so
the console is the single source of truth. Refresh the data first with
`.venv/bin/python -m scripts.export_frontend_fixtures`.
