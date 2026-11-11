#!/bin/bash
set -euo pipefail
hearlo_root="$(cd "$(dirname "$0")/.." && pwd)"
hearlo_build="${HEARLO_BUILD_DIR:-$hearlo_root/build/menu-app-release}"
case "$hearlo_build" in
    /*) ;;
    *) hearlo_build="$hearlo_root/$hearlo_build" ;;
esac
hearlo_identity="${HEARLO_SIGNING_IDENTITY:?Set HEARLO_SIGNING_IDENTITY to an Apple Development or Developer ID Application identity}"
if [ "$hearlo_identity" = "-" ]; then
    printf '%s\n' 'The application requires a team signature for authenticated XPC.' >&2
    exit 1
fi
# macOS Bash with nounset rejects an empty optional-argument array.
hearlo_cmake_options=(-S "$hearlo_root" -B "$hearlo_build" -DCMAKE_BUILD_TYPE=RelWithDebInfo
    -DHEARLO_BUILD_DETECTOR=ON -DHEARLO_BUILD_APP=ON
    "-DHEARLO_ONNXRUNTIME_ROOT=${HEARLO_ONNXRUNTIME_ROOT:-$hearlo_root/build/deps/onnxruntime-1.31.0}"
    "-DHEARLO_ACOUSTIC_MODEL_DIR=${HEARLO_ACOUSTIC_MODEL_DIR:-$hearlo_root/build/models/acoustic-en-expanded-v3-w256-gain18-gemm}")
if [ -n "${HEARLO_ACOUSTIC_MODEL_KIND:-}" ]; then
    hearlo_cmake_options+=("-DHEARLO_ACOUSTIC_MODEL_KIND=$HEARLO_ACOUSTIC_MODEL_KIND")
fi
if [ -n "${HEARLO_KNF_ROOT:-}" ]; then
    hearlo_cmake_options+=("-DHEARLO_KNF_ROOT=$HEARLO_KNF_ROOT")
fi
for hearlo_key in HEARLO_QWEN_MODEL_DIR HEARLO_GGML_ROOT HEARLO_GGML_LIBRARY_DIR; do
    hearlo_value="${!hearlo_key:-}"
    if [ -n "$hearlo_value" ]; then hearlo_cmake_options+=("-D$hearlo_key=$hearlo_value"); fi
done
cmake "${hearlo_cmake_options[@]}"
cmake --build "$hearlo_build" --parallel 2
ctest --test-dir "$hearlo_build" --output-on-failure

hearlo_app="$hearlo_build/Hearlo.app"
hearlo_worker="$hearlo_app/Contents/Helpers/HearloAudioProbe.app"
hearlo_detector="$hearlo_worker/Contents/XPCServices/HearloDetector.xpc"
hearlo_sign_options=(--force --sign "$hearlo_identity" --timestamp=none --options runtime)
for hearlo_target in "$hearlo_detector"/Contents/Frameworks/*.dylib "$hearlo_detector" "$hearlo_worker"; do
    codesign "${hearlo_sign_options[@]}" "$hearlo_target"
done
codesign "${hearlo_sign_options[@]}" --identifier com.gravtice.hearlo.bridge \
    "$hearlo_app/Contents/MacOS/HearloBridge"
codesign "${hearlo_sign_options[@]}" --identifier com.gravtice.hearlo.audio.permission \
    "$hearlo_app/Contents/Helpers/HearloAudioPermission"
codesign "${hearlo_sign_options[@]}" "$hearlo_app"
codesign --verify --deep --strict "$hearlo_app"
printf 'Experimental application built: %s\n' "$hearlo_app"
