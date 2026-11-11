#!/bin/bash
set -euo pipefail
hearlo_root="$(cd "$(dirname "$0")/.." && pwd)"
hearlo_build="${HEARLO_BUILD_DIR:-$hearlo_root/build/menu-app-release}"
hearlo_package="${HEARLO_PACKAGE_PATH:-$hearlo_root/dist/Hearlo-Engineering.dmg}"
case "$hearlo_build" in /*) ;; *) hearlo_build="$hearlo_root/$hearlo_build" ;; esac
case "$hearlo_package" in /*) ;; *) hearlo_package="$hearlo_root/$hearlo_package" ;; esac
if [ -e "$hearlo_package" ]; then
    printf 'Output already exists: %s\n' "$hearlo_package" >&2
    exit 1
fi
hearlo_app="$hearlo_build/Hearlo.app"
codesign --verify --deep --strict "$hearlo_app"
python3 - "$hearlo_app" <<'PY'
from pathlib import Path
import plistlib, re, subprocess, sys
app = Path(sys.argv[1])
info = plistlib.loads((app/'Contents/Info.plist').read_bytes())
if info.get('CFBundleIdentifier') != 'com.gravtice.hearlo':
    raise SystemExit('Expected the Hearlo application bundle')
worker = app/'Contents/Helpers/HearloAudioProbe.app'
detector = worker/'Contents/XPCServices/HearloDetector.xpc'
targets = [app, app/'Contents/MacOS/HearloBridge', app/'Contents/Helpers/HearloAudioPermission',
           worker, detector, *sorted((detector/'Contents/Frameworks').glob('*.dylib'))]
teams = set()
for target in targets:
    result = subprocess.run(['codesign', '-d', '--verbose=4', str(target)], capture_output=True, text=True, check=True)
    flags = re.search(r'flags=0x([0-9a-fA-F]+)', result.stderr)
    team = re.search(r'^TeamIdentifier=([A-Z0-9]+)$', result.stderr, re.MULTILINE)
    if not flags or not int(flags.group(1), 16) & 0x10000 or not team:
        raise SystemExit(f'Expected a team signature and Hardened Runtime: {target}')
    teams.add(team.group(1))
if len(teams) != 1:
    raise SystemExit('All code must have the same signing team for authenticated XPC')
PY
hearlo_stage="$(mktemp -d "$hearlo_build/app-package.XXXXXX")"
trap 'rm -rf "$hearlo_stage"' EXIT
mkdir -p "$hearlo_stage/root" "$(dirname "$hearlo_package")"
ditto --noextattr "$hearlo_app" "$hearlo_stage/root/Hearlo.app"
codesign --verify --deep --strict "$hearlo_stage/root/Hearlo.app"
ln -s /Applications "$hearlo_stage/root/Applications"
cp "$hearlo_root/Tools/Packaging/安装与使用.txt" "$hearlo_stage/root/安装与使用.txt"
hdiutil create -quiet -volname Hearlo -fs HFS+ -format UDZO \
    -srcfolder "$hearlo_stage/root" "$hearlo_stage/Hearlo.dmg"
hdiutil verify -quiet "$hearlo_stage/Hearlo.dmg"
mv "$hearlo_stage/Hearlo.dmg" "$hearlo_package"
printf 'Engineering disk image: %s\n' "$hearlo_package"
printf '%s\n' 'Local engineering build only; this command does not notarize or publish it.'
