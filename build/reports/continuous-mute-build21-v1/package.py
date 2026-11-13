from pathlib import Path
import json
import os
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BUILD=Path('/Volumes/Inbox/Hearlo/build/gravtice-continuous-mute-b21')
DMG=Path('/Volumes/Inbox/Hearlo/releases/Hearlo-0.2.0-Dual-Model-GPU-Trial-b21-Gravtice.dmg')
LINK=ROOT/'dist'/DMG.name
assert not LINK.exists() and not LINK.is_symlink() and not DMG.exists()
for name in ('policy-parity.json','native-policy-verification.json','gain-verification.json'):
    data=json.loads((HERE/name).read_text());assert data['passed']
    if name=='gain-verification.json':assert data['native_product']['fixed_arrival_gain_exact']
env=dict(os.environ,HEARLO_BUILD_DIR=str(BUILD),HEARLO_PACKAGE_PATH=str(DMG))
with (HERE/'package.log').open('w') as log:
    subprocess.run(['bash',str(ROOT/'Tools/package-app.sh')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
LINK.symlink_to(DMG)
print(str(LINK),flush=True)
