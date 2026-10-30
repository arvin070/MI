#!/usr/bin/env bash
# Build the on-device G2 benchmark APK. Local SDK tools only, no Gradle.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$(dirname "$HERE")")"
SDK="${ANDROID_HOME:-$HOME/Android/Sdk}"
BT="$SDK/build-tools/36.0.0"
PLATFORM="$SDK/platforms/android-34/android.jar"
JAVA_HOME="${JAVA_HOME:-/opt/android-studio/jbr}"
ORT_AAR="${ORT_AAR:?set ORT_AAR to the onnxruntime-android .aar}"

OUT="$HERE/build"; APK="$HERE/g2-bench.apk"; KS="$HERE/../debug.keystore"
rm -rf "$OUT"; mkdir -p "$OUT"/{res,obj,dex,assets,lib,ort}

echo "[1/7] unpacking ONNX Runtime"
( cd "$OUT/ort" && unzip -oq "$ORT_AAR" )
for abi in arm64-v8a armeabi-v7a x86_64 x86; do
  [ -d "$OUT/ort/jni/$abi" ] && mkdir -p "$OUT/lib/$abi" && cp "$OUT/ort/jni/$abi"/*.so "$OUT/lib/$abi/"
done
echo "      ABIs: $(ls "$OUT/lib" | tr '\n' ' ')"

echo "[2/7] staging the frozen model"
MODEL=$(ls -d "$ROOT"/results/stage4_g2_offline_v1_*/G2_OFFLINE_V1_fp32.onnx | tail -1)
cp "$MODEL" "$OUT/assets/G2_OFFLINE_V1_fp32.onnx"
echo "      $(basename "$MODEL") $(stat -c%s "$MODEL") bytes"

echo "[3/7] resources"
"$BT/aapt2" compile --dir "$HERE/res" -o "$OUT/res/compiled.zip"
"$BT/aapt2" link -I "$PLATFORM" --manifest "$HERE/AndroidManifest.xml" \
  -A "$OUT/assets" --java "$OUT/obj" --min-sdk-version 24 --target-sdk-version 34 \
  -o "$OUT/app-unsigned.apk" "$OUT/res/compiled.zip"

echo "[4/7] javac"
find "$HERE/src" "$OUT/obj" -name '*.java' > "$OUT/sources.txt"
"$JAVA_HOME/bin/javac" -source 17 -target 17 -nowarn \
  -classpath "$PLATFORM:$OUT/ort/classes.jar" \
  -d "$OUT/classes" @"$OUT/sources.txt" 2>&1 | grep -v "bootstrap class path" || true

echo "[5/7] d8"
find "$OUT/classes" -name '*.class' > "$OUT/classes.txt"
"$BT/d8" --min-api 24 --lib "$PLATFORM" --output "$OUT/dex" \
  "$OUT/ort/classes.jar" @"$OUT/classes.txt"
( cd "$OUT/dex" && zip -q "$OUT/app-unsigned.apk" classes*.dex )
( cd "$OUT" && zip -qr "$OUT/app-unsigned.apk" lib )

echo "[6/7] align"
"$BT/zipalign" -f -p 4 "$OUT/app-unsigned.apk" "$OUT/app-aligned.apk"

echo "[7/7] sign"
[ -f "$KS" ] || "$JAVA_HOME/bin/keytool" -genkeypair -keystore "$KS" -alias offlinedrive \
  -storepass android -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
  -dname "CN=Offline Drive Debug" >/dev/null 2>&1
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android \
  --out "$APK" "$OUT/app-aligned.apk" 2>/dev/null
echo "APK: $APK  ($(stat -c%s "$APK" | awk '{printf "%.1f MB",$1/1048576}'))"
