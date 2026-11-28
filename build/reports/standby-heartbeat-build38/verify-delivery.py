"""Verify the signed disk image against its build and the previously shipped payload."""
import contextlib
import hashlib
import json
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKER = Path('Contents/Helpers/HearloAudioProbe.app')
DETECTOR = WORKER / 'Contents/XPCServices/HearloDetector.xpc'
EXPECTED_SIGNER = '2DD2PWDD7Y'
VERSION = '0.2.0'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(folder):
    return {str(file.relative_to(folder)): sha(file) for file in folder.rglob('*') if file.is_file()}


@contextlib.contextmanager
def read_only_image(package):
    with tempfile.TemporaryDirectory(prefix='hearlo-dmg-') as tmp:
        mount = Path(tmp) / 'mount'
        mount.mkdir()
        subprocess.run(['hdiutil', 'attach', '-quiet', '-readonly', '-nobrowse', '-mountpoint', str(mount), str(package)],
                       check=True)
        try:
            yield mount
        finally:
            subprocess.run(['hdiutil', 'detach', '-quiet', str(mount)], check=True)


def check_app(app):
    subprocess.run(['codesign', '--verify', '--deep', '--strict', str(app)], check=True)
    infos = [plistlib.loads((app/rel/'Contents/Info.plist').read_bytes()) for rel in (Path('.'), WORKER, DETECTOR)]
    assert all(info['CFBundleVersion'] == '38' for info in infos)
    assert infos[0]['CFBundleShortVersionString'] == VERSION
    assert infos[0]['CFBundleIdentifier'] == 'com.gravtice.hearlo'
    assert infos[0]['LSMinimumSystemVersion'] == '14.2'
    binary = app/'Contents/MacOS/Hearlo'
    assert subprocess.check_output(['lipo', '-archs', str(binary)], text=True).strip() == 'arm64'
    assert infos[0]['HearloQwenMetal'] == 'ON'
    assert infos[0]['HearloModelKind'] == 'mfa-linear'
    frameworks = sorted((app/DETECTOR/'Contents/Frameworks').glob('*.dylib'))
    targets = [app, app/'Contents/MacOS/HearloBridge', app/'Contents/Helpers/HearloAudioPermission',
               app/WORKER, app/DETECTOR, *frameworks]
    assert frameworks
    for target in targets:
        code = subprocess.run(['codesign', '-d', '--verbose=4', str(target)], check=True,
                              capture_output=True, text=True).stderr
        assert re.search(fr'^TeamIdentifier={EXPECTED_SIGNER}$', code, re.M), target
        assert 'Authority=Developer ID Application:' in code, target
        assert int(re.search(r'flags=0x([0-9a-fA-F]+)', code)[1], 16) & 0x10000, target
    return len(targets)


def main():
    built, package, previous = map(Path, sys.argv[1:])
    test_log = (HERE/'build-sign-test.log').read_text()
    total = re.search(r'100% tests passed(?:, 0 tests failed)? out of (\d+)', test_log)
    assert total and int(total[1]) > 0
    assert all(test in test_log for test in ('audio-source-standby', 'bridge-source-idle', 'process-details', 'diagnostic-export'))
    subprocess.run(['hdiutil', 'verify', '-quiet', str(package)], check=True)
    prior = json.loads((ROOT/'config/processing-profiles.json').read_text())['profiles']['build37']['installer']
    assert sha(previous) == prior['sha256']
    with read_only_image(previous) as mount:
        previous_app = mount/'Hearlo.app'
        previous_models = inventory(previous_app/DETECTOR/'Contents/Resources')
        previous_icon = sha(previous_app/'Contents/Resources/AppIcon.icns')
    with read_only_image(package) as mount:
        app = mount/'Hearlo.app'
        code_objects = check_app(app)
        assert inventory(app) == inventory(built)
        assert previous_models and inventory(app/DETECTOR/'Contents/Resources') == previous_models
        assert sha(app/'Contents/Resources/AppIcon.icns') == previous_icon
        assert (mount/'Applications').readlink() == Path('/Applications')
        assert (mount/'安装与使用.txt').read_bytes() == (ROOT/'Tools/Packaging/安装与使用.txt').read_bytes()
    report = {'build':38, 'version':VERSION, 'namespace':'com.gravtice.hearlo', 'signing_team':EXPECTED_SIGNER,
              'signed_code_objects':code_objects, 'size_bytes':package.stat().st_size, 'sha256':sha(package),
              'ctest_passed':int(total[1]), 'disk_image_verified':True, 'mounted_payload_matches_build':True,
              'model_payloads_and_icon_match_build37':True, 'feishu_airpods_live_tested':False, 'notarized':False}
    (HERE/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
