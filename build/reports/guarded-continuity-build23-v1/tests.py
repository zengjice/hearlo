from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent
BUILD=Path('/Volumes/Inbox/Hearlo/build/gravtice-guarded-continuity-b23')
with (HERE/'tests.log').open('w') as log:
    subprocess.run(['ctest','--test-dir',str(BUILD),'--output-on-failure','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
print('51 engineering tests passed',flush=True)
