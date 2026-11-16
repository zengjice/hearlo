from pathlib import Path
import hashlib
import json
import os
import subprocess

ROOT=Path('/Users/zengjice/Projects/hearlo')
HERE=Path(__file__).resolve().parent
BUILD=Path('/Volumes/Inbox/Hearlo/build/gravtice-guarded-continuity-b23')
APP=BUILD/'Hearlo.app'
IDENTITY='666AADDC7B21F861D8BA9A1885D7F797AA3B4B54'
DMG=Path('/Volumes/Inbox/Hearlo/releases/Hearlo-0.2.0-Dual-Model-GPU-Trial-b23-Gravtice.dmg')
assert '100% tests passed' in (HERE/'tests.log').read_text()
assert '100% tests passed out of 5' in (HERE/'sanitize.log').read_text()
assert IDENTITY in subprocess.check_output(['security','find-identity','-v','-p','codesigning'],text=True)
worker=APP/'Contents/Helpers/HearloAudioProbe.app'
service=worker/'Contents/XPCServices/HearloDetector.xpc'
for target in [*sorted((service/'Contents/Frameworks').glob('*.dylib')),service,worker]:
    subprocess.run(['codesign','--force','--sign',IDENTITY,'--timestamp=none','--options','runtime',str(target)],check=True)
for identifier,path in [('com.gravtice.hearlo.bridge',APP/'Contents/MacOS/HearloBridge'),
                        ('com.gravtice.hearlo.audio.permission',APP/'Contents/Helpers/HearloAudioPermission')]:
    subprocess.run(['codesign','--force','--sign',IDENTITY,'--timestamp=none','--options','runtime','--identifier',identifier,str(path)],check=True)
subprocess.run(['codesign','--force','--sign',IDENTITY,'--timestamp=none','--options','runtime',str(APP)],check=True)
subprocess.run(['codesign','--verify','--deep','--strict',str(APP)],check=True)
probe=BUILD/'Detector/HearloPlaybackReplay.app'
subprocess.run(['ditto',str(service),str(probe/'Contents/XPCServices/HearloDetector.xpc')],check=True)
subprocess.run(['codesign','--force','--sign',IDENTITY,'--timestamp=none','--options','runtime',str(probe)],check=True)
subprocess.run(['codesign','--verify','--deep','--strict',str(probe)],check=True)
(HERE/'signed.json').write_text(json.dumps({'app':str(APP),'team':'2DD2PWDD7Y','identity':IDENTITY,'probe':str(probe)},indent=2)+'\n')
