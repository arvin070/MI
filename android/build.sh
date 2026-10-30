#!/usr/bin/env bash
# Build the Offline Drive APK straight from the SDK tools.
#
# Gradle is deliberately not used. For a WebView console it buys nothing and
# costs an AGP/Gradle/JDK version matrix plus a dependency download -- in a
# project whose whole point is working without a network, a build that needs
# one is the wrong default. Everything below is local.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
SDK="${ANDROID_HOME:-$HOME/Android/Sdk}"
BT="$SDK/build-tools/${BUILD_TOOLS:-36.0.0}"
PLATFORM="$SDK/platforms/${PLATFORM_VER:-android-34}/android.jar"
JAVA_HOME="${JAVA_HOME:-/opt/android-studio/jbr}"
JAVAC="$JAVA_HOME/bin/javac"
KEYTOOL="$JAVA_HOME/bin/keytool"

SRC="$HERE/app/src/main"
OUT="$HERE/build"
APK_UNSIGNED="$OUT/app-unsigned.apk"
APK_ALIGNED="$OUT/app-aligned.apk"
APK="$HERE/offline-drive.apk"
KS="$HERE/debug.keystore"

for tool in "$BT/aapt2" "$BT/d8" "$BT/zipalign" "$BT/apksigner" "$JAVAC" "$PLATFORM"; do
  [ -e "$tool" ] || { echo "missing: $tool" >&2; exit 1; }
done

echo "[1/7] staging web assets"
rm -rf "$OUT"; mkdir -p "$OUT"/{res,obj,dex,assets}
# The console is the single source of truth; the APK only ever carries a copy.
cp -r "$ROOT/frontend/." "$OUT/assets/"
rm -f "$OUT/assets/README.md"
# The service worker belongs to the Home Screen PWA. Inside the WebView the
# asset interceptor already serves from the APK, so a worker here would only add
# a second cache -- one that could outlive an app update and serve stale assets.
rm -f "$OUT/assets/sw.js" "$OUT/assets/icons/icon-1024.png"
echo "      $(find "$OUT/assets" -type f | wc -l) files, $(du -sh "$OUT/assets" | cut -f1)"

echo "[2/7] compiling resources"
"$BT/aapt2" compile --dir "$SRC/res" -o "$OUT/res/compiled.zip"

echo "[3/7] linking resources and manifest"
"$BT/aapt2" link \
  -I "$PLATFORM" \
  --manifest "$SRC/AndroidManifest.xml" \
  -A "$OUT/assets" \
  --java "$OUT/obj" \
  --min-sdk-version 24 \
  --target-sdk-version 34 \
  --version-code "${VERSION_CODE:-1}" \
  --version-name "${VERSION_NAME:-1.0.0}" \
  -o "$APK_UNSIGNED" \
  "$OUT/res/compiled.zip"

echo "[4/7] compiling java"
find "$SRC/java" "$OUT/obj" -name '*.java' > "$OUT/sources.txt"
"$JAVAC" -source 17 -target 17 -nowarn \
  -classpath "$PLATFORM" \
  -d "$OUT/classes" @"$OUT/sources.txt"

echo "[5/7] dexing"
find "$OUT/classes" -name '*.class' > "$OUT/classes.txt"
"$BT/d8" --min-api 24 --lib "$PLATFORM" --output "$OUT/dex" @"$OUT/classes.txt"
( cd "$OUT/dex" && zip -q "$APK_UNSIGNED" classes.dex )

echo "[6/7] aligning"
"$BT/zipalign" -f -p 4 "$APK_UNSIGNED" "$APK_ALIGNED"

echo "[7/7] signing"
if [ ! -f "$KS" ]; then
  echo "      creating a local debug keystore (not for distribution)"
  "$KEYTOOL" -genkeypair -keystore "$KS" -alias offlinedrive \
    -storepass android -keypass android -keyalg RSA -keysize 2048 \
    -validity 10000 -dname "CN=Offline Drive Debug, OU=Dev, O=Local, C=GB" >/dev/null 2>&1
fi
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android \
  --v1-signing-enabled true --v2-signing-enabled true \
  --out "$APK" "$APK_ALIGNED"
"$BT/apksigner" verify --print-certs "$APK" | head -3

echo
echo "APK: $APK"
ls -la "$APK" | awk '{printf "     %.1f MB\n", $5/1048576}'
