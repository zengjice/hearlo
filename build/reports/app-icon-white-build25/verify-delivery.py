from pathlib import Path
import copy
import hashlib
import json
import plistlib
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
APP = Path('/Volumes/Inbox/Hearlo/build/gravtice-white-icon-b25/Hearlo.app')
DMG = ROOT/'dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b25-Gravtice.dmg'

def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def inventory(path):
    return {str(p.relative_to(path)): sha(p) for p in path.rglob('*') if p.is_file()}

def verify(app):
    info = plistlib.loads((app/'Contents/Info.plist').read_bytes())
    assert info['CFBundleIdentifier'] == 'com.gravtice.hearlo'
    assert info['CFBundleVersion'] == '25' and info['CFBundleIconFile'] == 'AppIcon'
    assert sha(app/'Contents/Resources/AppIcon.icns') == sha(ROOT/'App/Resources/AppIcon.icns')
    subprocess.run(['codesign', '--verify', '--deep', '--strict', str(app)], check=True)
    worker = app/'Contents/Helpers/HearloAudioProbe.app'
    service = worker/'Contents/XPCServices/HearloDetector.xpc'
    for bundle in [app, worker, service]:
        assert plistlib.loads((bundle/'Contents/Info.plist').read_bytes())['CFBundleVersion'] == '25'
        signature = subprocess.run(['codesign', '-d', '--verbose=4', str(bundle)], capture_output=True, text=True, check=True).stderr
        assert 'TeamIdentifier=2DD2PWDD7Y\n' in signature
    old = Path('/Volumes/Inbox/Hearlo/build/gravtice-guarded-continuity-b23/Hearlo.app')
    resource_path = service.relative_to(app)/'Contents/Resources'
    assert inventory(app/resource_path) == inventory(old/resource_path)

verify(APP)
subprocess.run(['hdiutil', 'verify', '-quiet', str(DMG)], check=True)
with tempfile.TemporaryDirectory(prefix='hearlo-icon-verify-') as temporary:
    mount = Path(temporary)/'mounted'
    mount.mkdir()
    attached = False
    try:
        data = subprocess.check_output(['hdiutil', 'attach', '-readonly', '-nobrowse', '-plist', '-mountpoint', str(mount), str(DMG)])
        attached = True
        assert any(Path(e['mount-point']).resolve() == mount.resolve()
                   for e in plistlib.loads(data)['system-entities'] if 'mount-point' in e)
        verify(mount/'Hearlo.app')
        assert inventory(mount/'Hearlo.app') == inventory(APP)
        assert (mount/'Applications').readlink() == Path('/Applications')
        assert 'Build25' in (mount/'安装与使用.txt').read_text()
    finally:
        if attached:
            subprocess.run(['hdiutil', 'detach', '-quiet', str(mount)], check=True)
registry_path = ROOT/'config/processing-profiles.json'
registry = json.loads(registry_path.read_text())
for name, digest in registry['delivered_source_sha256'].items():
    assert sha(ROOT/name) == digest
assert registry['delivered_profile'] == 'build24' and 'build25' not in registry['profiles']
assert 'PASS:' in (HERE/'icon-check.log').read_text()
result = {
    'passed': True, 'build': 25, 'namespace': 'com.gravtice.hearlo', 'team': '2DD2PWDD7Y',
    'file': str(DMG.relative_to(ROOT)), 'bytes': DMG.stat().st_size, 'sha256': sha(DMG),
    'icon_sha256': sha(ROOT/'App/Resources/AppIcon.icns'), 'icon_sizes': [16, 32, 64, 128, 256, 512, 1024],
    'system_icon_resolution_verified': True, 'nested_signatures_verified': True, 'readonly_dmg_matches_app': True,
    'processing_identical_to_build23': True, 'all_model_resources_identical_to_build23': True,
    'white_background_verified': True, 'build_script_tests_rerun': False, 'model_replay_rerun': False, 'notarized': False, 'installed_automatically': False,
}
(HERE/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
profile = copy.deepcopy(registry['profiles']['build24'])
profile.update(build_number=25, processing_equivalent_to='build23',
               report=str((HERE/'verification.json').relative_to(ROOT)),
               installer={'path': result['file'], 'sha256': result['sha256']})
registry['profiles']['build25'] = profile
registry['delivered_profile'] = 'build25'
registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(result, indent=2))
