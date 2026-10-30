#!/usr/bin/env bash
# Build the same application with embedded Python and live sensors.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -z "${JAVA_HOME:-}" ]]; then
  for candidate in "$PWD"/.tools/jdk-17*; do
    if [[ -x "$candidate/bin/java" ]]; then export JAVA_HOME="$candidate"; break; fi
  done
fi
if [[ -z "${ANDROID_HOME:-}" && -d "$PWD/.tools/android-sdk/platforms/android-35" ]]; then
  export ANDROID_HOME="$PWD/.tools/android-sdk"
fi
if [[ -z "${CHAQUOPY_BUILD_PYTHON:-}" && -x "$PWD/.tools/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11" ]]; then
  export CHAQUOPY_BUILD_PYTHON="$PWD/.tools/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11"
fi
export GRADLE_USER_HOME="${GRADLE_USER_HOME:-$PWD/.gradle-user-home}"
"${STAGING_PYTHON:-$(dirname "$PWD")/.venv/bin/python}" stage_runtime.py
./gradlew --project-cache-dir .gradle --console=plain assembleDebug "$@"
cp app/build/outputs/apk/debug/app-debug.apk offline-drive-live.apk
sha256sum offline-drive-live.apk > offline-drive-live.apk.sha256
printf 'APK: %s/offline-drive-live.apk\n' "$PWD"
