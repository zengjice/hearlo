from pathlib import Path
import hashlib
import json
import plistlib
import re
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DMG=ROOT/'dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b22-Gravtice.dmg'
APP=Path('/Volumes/Inbox/Hearlo/build/gravtice-onset-adapted-b22/Hearlo.app')
OLD=Path('/Volumes/Inbox/Hearlo/build/gravtice-continuous-mute-b21/Hearlo.app')
SERVICE=Path('Contents/Helpers/HearloAudioProbe.app/Contents/XPCServices/HearloDetector.xpc')

def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def files(path):
    return {str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()}

def verify(app):
    info=plistlib.loads((app/'Contents/Info.plist').read_bytes())
    assert info['CFBundleIdentifier']=='com.gravtice.hearlo' and info['CFBundleVersion']=='22'
    subprocess.run(['codesign','--verify','--deep','--strict',str(app)],check=True)
    for bundle in [app, app/'Contents/Helpers/HearloAudioProbe.app', app/SERVICE]:
        assert plistlib.loads((bundle/'Contents/Info.plist').read_bytes())['CFBundleVersion']=='22'
        signed=subprocess.run(['codesign','-d','--verbose=4',str(bundle)],check=True,capture_output=True,text=True).stderr
        assert re.search(r'^TeamIdentifier=2DD2PWDD7Y$',signed,re.M)
    resources=app/SERVICE/'Contents/Resources'
    new_files=files(resources); old_files=files(OLD/SERVICE/'Contents/Resources')
    changed={k for k in new_files.keys() | old_files.keys() if new_files.get(k)!=old_files.get(k)}
    assert changed=={'qwen-head.onnx','qwen-model.json'}, changed
    metadata=json.loads((resources/'qwen-model.json').read_text())
    assert metadata['head_source_sha256']=='44f7285c45ca82b866495d72d60f502f29abaf3e3fa3e67e5d6471f8b0d251df'
    assert metadata['deployed_action_head_parameters']==143048
    assert sha(resources/'qwen-head.onnx')=='e80428ac6f07dad1abf3f05795c53a2604ceae2230d44424717e0725ff81b695'
    assert not any(p.suffix.lower() in ('.wav','.f32','.npz','.mp3','.m4a','.flac') for p in app.rglob('*') if p.is_file())
    for exe in [app/'Contents/MacOS/Hearlo',app/'Contents/Helpers/HearloAudioProbe.app/Contents/MacOS/HearloAudioProbe',app/SERVICE/'Contents/MacOS/HearloDetector']:
        assert subprocess.check_output(['lipo','-archs',str(exe)],text=True).strip()=='arm64'
    return {'namespace':info['CFBundleIdentifier'],'build':info['CFBundleVersion'],'team':'2DD2PWDD7Y',
            'architecture':'arm64','unchanged_encoder_frontend_and_lightweight_resources':True,'raw_audio_or_training_cache_in_app':False}

def main():
    assert '100% tests passed out of 51' in (HERE/'tests.log').read_text()
    assert '100% tests passed out of 4' in (HERE/'sanitize.log').read_text()
    gain=json.loads((HERE/'gain-verification.json').read_text()); assert gain['passed'] and gain['native_product']['fixed_arrival_gain_exact']
    prior=ROOT/'build/research/qwen-b20-onset-adaptation-v1'
    assert json.loads((prior/'export-verification.json').read_text())['passed']
    assert json.loads((prior/'post-listening-dev-evaluation.json').read_text())['passed']
    assert 'PASS slow_second_start_progress_and_cancel' in (APP.parent/'Testing/Temporary/LastTest.log').read_text()
    result=verify(APP)
    subprocess.run(['hdiutil','verify','-quiet',str(DMG)],check=True)
    with tempfile.TemporaryDirectory(prefix='hearlo-b22-verify-') as directory:
        mount=Path(directory)/'mounted';mount.mkdir();attached=False
        try:
            raw=subprocess.check_output(['hdiutil','attach','-readonly','-nobrowse','-plist','-mountpoint',str(mount),str(DMG)])
            attached=True
            assert any(Path(x['mount-point']).resolve()==mount.resolve() for x in plistlib.loads(raw)['system-entities'] if x.get('mount-point'))
            verify(mount/'Hearlo.app')
            assert (mount/'Applications').readlink()==Path('/Applications')
            guide=(mount/'安装与使用.txt').read_text()
            assert 'Build22' in guide and '3毫秒' in guide and '不再按6段或128MiB滚动清理' in guide
            assert files(mount/'Hearlo.app')==files(APP)
        finally:
            if attached:subprocess.run(['hdiutil','detach','-quiet',str(mount)],check=True)
    result.update(passed=True,scope='New fixed single head and timely touching mute merge, no span expansion; original boundary gate failure and late joins remain',
        quality_accepted=False,original_training_gate_passed=False,model_training_this_turn=False,single_action_head=True,
        file=str(DMG.relative_to(ROOT)),bytes=DMG.stat().st_size,sha256=sha(DMG),
        read_only_mount_verified=True,all_mounted_files_match_build=True,signature_verified=True,
        native_full_replay_rerun=True,engineering_tests_passed=51,sanitizer_tests_passed=4,
        notarized=False,installed_automatically=False,source_buffer_ms=100)
    (HERE/'delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
