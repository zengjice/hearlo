from pathlib import Path
import hashlib,json,plistlib,re,subprocess,tempfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BUILD=Path('/Volumes/Inbox/Hearlo/build/gravtice-guarded-continuity-b23')
APP=BUILD/'Hearlo.app'
DMG=ROOT/'dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b23-Gravtice.dmg'
SERVICE=Path('Contents/Helpers/HearloAudioProbe.app/Contents/XPCServices/HearloDetector.xpc')
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def files(path):return {str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()}
def verify(app):
    info=plistlib.loads((app/'Contents/Info.plist').read_bytes())
    assert info['CFBundleIdentifier']=='com.gravtice.hearlo' and info['CFBundleVersion']=='23'
    subprocess.run(['codesign','--verify','--deep','--strict',str(app)],check=True)
    for bundle in [app,app/'Contents/Helpers/HearloAudioProbe.app',app/SERVICE]:
        assert plistlib.loads((bundle/'Contents/Info.plist').read_bytes())['CFBundleVersion']=='23'
        text=subprocess.run(['codesign','-d','--verbose=4',str(bundle)],check=True,capture_output=True,text=True).stderr
        assert re.search(r'^TeamIdentifier=2DD2PWDD7Y$',text,re.M)
    resources=app/SERVICE/'Contents/Resources';model=ROOT/'build/models/qwen-guarded-continuity-b23'
    for name in ['qwen-head.onnx','qwen-encoder.bin','qwen-frontend.bin','qwen-model.json']:
        assert sha(resources/name)==sha(model/name),name
    assert sha(resources/'qwen-head.onnx')=='55cd44aa75a358c002bfe4c4fb437dd77c878014c638a1bf82c723900e4df348'
    metadata=json.loads((resources/'qwen-model.json').read_text());assert metadata['deployed_action_heads']==2 and metadata['profile_id']=='build23'
    old=Path('/Volumes/Inbox/Hearlo/build/gravtice-onset-adapted-b22/Hearlo.app')/SERVICE/'Contents/Resources'
    for path in old.iterdir():
        if path.is_file() and path.name not in ('qwen-head.onnx','qwen-model.json'):assert sha(path)==sha(resources/path.name),path.name
    assert not any(p.suffix.lower() in ('.wav','.f32','.npz','.mp3','.m4a','.flac') for p in app.rglob('*') if p.is_file())
    for executable in [app/'Contents/MacOS/Hearlo',app/'Contents/Helpers/HearloAudioProbe.app/Contents/MacOS/HearloAudioProbe',app/SERVICE/'Contents/MacOS/HearloDetector']:
        assert subprocess.check_output(['lipo','-archs',str(executable)],text=True).strip()=='arm64'
def main():
    assert '100% tests passed out of 51' in (HERE/'tests.log').read_text()
    assert '100% tests passed out of 5' in (HERE/'sanitize.log').read_text()
    native=json.loads((HERE/'native-verification.json').read_text());assert native['passed']
    verify(APP);subprocess.run(['hdiutil','verify','-quiet',str(DMG)],check=True)
    with tempfile.TemporaryDirectory(prefix='hearlo-b23-verify-') as folder:
        mount=Path(folder)/'mounted';mount.mkdir();attached=False
        try:
            data=subprocess.check_output(['hdiutil','attach','-readonly','-nobrowse','-plist','-mountpoint',str(mount),str(DMG)])
            attached=True
            entities=plistlib.loads(data)['system-entities']
            (HERE/'mount-verification.json').write_text(json.dumps({'requested_mount':str(mount),'reported_mounts':[x['mount-point'] for x in entities if 'mount-point' in x]},indent=2)+'\n')
            assert any(Path(x['mount-point']).resolve()==mount.resolve() for x in entities if 'mount-point' in x)
            verify(mount/'Hearlo.app');assert files(mount/'Hearlo.app')==files(APP)
            assert (mount/'Applications').readlink()==Path('/Applications')
            guide=(mount/'安装与使用.txt').read_text();assert 'Build23' in guide and '半个周期' in guide
        finally:
            if attached:subprocess.run(['hdiutil','detach','-quiet',str(mount)],check=True)
    result={'passed':True,'build':23,'namespace':'com.gravtice.hearlo','team':'2DD2PWDD7Y','architecture':'arm64',
        'file':str(DMG.relative_to(ROOT)),'bytes':DMG.stat().st_size,'sha256':sha(DMG),
        'deployed_qwen_action_heads':2,'encoder_frontend_and_lightweight_unchanged':True,'source_buffer_ms':100,
        'production_worker_used':True,'signature_verified':True,'read_only_mount_verified':True,'all_files_match':True,
        'engineering_tests_passed':51,'sanitizer_tests_passed':5,'native_full_replay_passed':True,
        'quality_accepted':False,'physical_latency_measured':False,'notarized':False,'installed_automatically':False}
    (HERE/'delivery.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
