from pathlib import Path
import copy
import hashlib
import json
import plistlib
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BUILDS = Path('/Volumes/Inbox/Hearlo/build')
APP = BUILDS / 'gravtice-compact-window-b33/Hearlo.app'
PREVIOUS = BUILDS / 'gravtice-source-idle-review-b32/Hearlo.app'
PACKAGE = Path('dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b33-Gravtice.dmg')
WORKER = Path('Contents/Helpers/HearloAudioProbe.app')
DETECTOR = WORKER / 'Contents/XPCServices/HearloDetector.xpc'


def sha(file):
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inventory(folder):
    return {str(path.relative_to(folder)): sha(path) for path in folder.rglob('*') if path.is_file()}


def verify(app):
    subprocess.run(['codesign', '--verify', '--deep', '--strict', str(app)], check=True)
    for rel in [Path('.'), WORKER, DETECTOR]:
        info = plistlib.loads((app / rel / 'Contents/Info.plist').read_bytes())
        assert info['CFBundleVersion'] == '33', info
        signature = subprocess.run(['codesign', '-d', '--verbose=4', str(app / rel)],
                                   check=True, capture_output=True, text=True).stderr
        assert 'TeamIdentifier=2DD2PWDD7Y\n' in signature
    assert plistlib.loads((app / 'Contents/Info.plist').read_bytes())['CFBundleIdentifier'] == 'com.gravtice.hearlo'


assert '100% tests passed out of 1' in (HERE / 'tests.log').read_text()
verify(APP)
assert inventory(APP / DETECTOR / 'Contents/Resources') == inventory(PREVIOUS / DETECTOR / 'Contents/Resources')
assert sha(APP / 'Contents/Resources/AppIcon.icns') == sha(PREVIOUS / 'Contents/Resources/AppIcon.icns')
subprocess.run(['hdiutil', 'verify', '-quiet', str(PACKAGE)], check=True)
with tempfile.TemporaryDirectory(prefix='hearlo-b33-dmg-') as tmp:
    mount = Path(tmp) / 'mount'
    mount.mkdir()
    subprocess.run(['hdiutil', 'attach', '-quiet', '-readonly', '-nobrowse', '-mountpoint', str(mount), str(PACKAGE)], check=True)
    try:
        verify(mount / 'Hearlo.app')
        assert inventory(mount / 'Hearlo.app') == inventory(APP)
        assert (mount / 'Applications').readlink() == Path('/Applications')
        assert 'Build33' in (mount / '安装与使用.txt').read_text()
    finally:
        subprocess.run(['hdiutil', 'detach', '-quiet', str(mount)], check=True)

digest = sha(PACKAGE)
registry_path = ROOT / 'config/processing-profiles.json'
registry = json.loads(registry_path.read_text())
assert registry['delivered_profile'] in ('build32', 'build33')
profile = copy.deepcopy(registry['profiles']['build32'])
profile.update(build_number=33, installer={'path': str(PACKAGE), 'sha256': digest})
profile['ui_defaults']['window_height_points'] = 840
registry['profiles']['build33'] = profile
registry['delivered_profile'] = 'build33'
changed = {'App/HearloApp.swift'}
for file, locked in registry['delivered_source_sha256'].items():
    current = sha(ROOT / file)
    if file in changed:
        registry['delivered_source_sha256'][file] = current
    else:
        assert locked == current, file
registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + '\n')
checked = subprocess.check_output(['python3', 'Tools/QwenTrial/check_profiles.py', '--artifacts'], text=True)
(HERE / 'profiles.log').write_text(checked)
with tempfile.TemporaryDirectory(prefix='hearlo-b33-tracked-') as tmp:
    for file in subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0'):
        if not file:
            continue
        dest = Path(tmp) / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / file, dest, follow_symlinks=False)
    tracked = subprocess.check_output(['python3', 'Tools/QwenTrial/check_profiles.py'], cwd=tmp, text=True)
(HERE / 'checkout-profiles.log').write_text(tracked)
result = {'build': 33, 'package': str(PACKAGE), 'size_bytes': PACKAGE.stat().st_size, 'sha256': digest,
    'namespace': 'com.gravtice.hearlo', 'team': '2DD2PWDD7Y', 'readonly_image_matches_signed_app': True,
    'model_payloads_and_icon_match_build32': True, 'app_build_script_test_passed': True, 'default_content_height_points': 840, 'window_visual_retest': False,
    'profile_check': checked.strip(), 'checkout_profile_check': tracked.strip(), 'actual_feishu_exit_tested': False}
(HERE / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(result, ensure_ascii=False, indent=2))
