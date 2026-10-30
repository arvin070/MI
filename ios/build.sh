#!/usr/bin/env bash
# Native SwiftUI project. All downloads are explicit build-time operations.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
STAGER="${STAGING_PYTHON:-../.venv/bin/python}"
"$STAGER" scripts/stage_assets.py
python3 scripts/generate_project.py
if [[ "$(uname -s)" != Darwin ]]; then
  echo 'Native sources, resources and MI.xcodeproj are ready. Xcode/macOS is required to compile or sign.'
  exit 0
fi
command -v xcodebuild >/dev/null || { echo 'Install full Xcode with an iOS SDK.' >&2; exit 1; }
[[ -d Vendor/Python.xcframework && -d Vendor/site-packages/arm64_iphoneos ]] || {
  echo 'Run python3 scripts/prepare_runtime.py first (build-time runtime downloads).' >&2; exit 1;
}
exec xcodebuild -project MI.xcodeproj -scheme MI -configuration Debug \
  -destination 'generic/platform=iOS Simulator' -derivedDataPath build \
  ONLY_ACTIVE_ARCH=YES CODE_SIGNING_ALLOWED=NO "$@" build
