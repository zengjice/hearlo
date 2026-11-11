#!/bin/bash
set -euo pipefail
hearlo_root="$(cd "$(dirname "$0")/.." && pwd)"
hearlo_build="${HEARLO_BUILD_DIR:-$hearlo_root/build/local}"
hearlo_package="${HEARLO_PACKAGE_PATH:-$hearlo_root/dist/HearloAudio-S0.pkg}"
case "$hearlo_build" in
    /*) ;;
    *) hearlo_build="$hearlo_root/$hearlo_build" ;;
esac
case "$hearlo_package" in
    /*) ;;
    *) hearlo_package="$hearlo_root/$hearlo_package" ;;
esac
hearlo_driver="$hearlo_build/HearloAudio.driver"
if [ ! -f "$hearlo_driver/Contents/MacOS/HearloAudio" ]; then
    printf 'Build the driver first with HEARLO_BUILD_DIR=%s bash Tools/build-local.sh\n' "$hearlo_build" >&2
    exit 1
fi
codesign --verify --strict "$hearlo_driver"
hearlo_version="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$hearlo_driver/Contents/Info.plist")"
hearlo_build_number="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$hearlo_driver/Contents/Info.plist")"
hearlo_stage="$(mktemp -d "$hearlo_build/driver-package.XXXXXX")"
trap 'rm -rf "$hearlo_stage"' EXIT
mkdir -p "$hearlo_stage/root/Library/Audio/Plug-Ins/HAL" "$(dirname "$hearlo_package")"
ditto --noextattr "$hearlo_driver" "$hearlo_stage/root/Library/Audio/Plug-Ins/HAL/HearloAudio.driver"
pkgbuild --analyze --root "$hearlo_stage/root" "$hearlo_stage/components.plist"
python3 - "$hearlo_stage/components.plist" <<'PY'
import plistlib
import sys
from pathlib import Path
file = Path(sys.argv[1])
components = plistlib.loads(file.read_bytes())
for component in components:
    component['BundleIsRelocatable'] = False
file.write_bytes(plistlib.dumps(components))
PY
pkgbuild --root "$hearlo_stage/root" --install-location / --ownership recommended \
    --component-plist "$hearlo_stage/components.plist" \
    --identifier com.gravtice.hearlo.audio.driver.s0 --version "$hearlo_version.$hearlo_build_number" \
    "$hearlo_package"
printf 'S0 package built: %s\n' "$hearlo_package"
printf 'S0 package only; not notarized. It does not restart coreaudiod or change default devices.\n'
