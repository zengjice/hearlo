#!/bin/bash
set -euo pipefail
hearlo_root="$(cd "$(dirname "$0")/.." && pwd)"
hearlo_build="${HEARLO_BUILD_DIR:-$hearlo_root/build/local}"
case "$hearlo_build" in
    /*) ;;
    *) hearlo_build="$hearlo_root/$hearlo_build" ;;
esac
cmake -S "$hearlo_root" -B "$hearlo_build" -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$hearlo_build" --parallel 4
ctest --test-dir "$hearlo_build" --output-on-failure

hearlo_signing_identity="${HEARLO_SIGNING_IDENTITY:--}"
codesign --force --sign "$hearlo_signing_identity" --timestamp=none \
    "$hearlo_build/HearloAudio.driver"
codesign --force --sign "$hearlo_signing_identity" --timestamp=none --options runtime \
    "$hearlo_build/HearloAudioProbe.app"
codesign --verify --strict "$hearlo_build/HearloAudio.driver"
codesign --verify --strict "$hearlo_build/HearloAudioProbe.app"
printf 'Local prototype built: %s\n' "$hearlo_build"
