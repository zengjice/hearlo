from pathlib import Path
import json
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
p=json.loads((HERE/'protocol.json').read_text())
out=HERE/'data/native-replay';out.mkdir(exist_ok=False)
args=[str(Path(p['probe'])/'Contents/MacOS/HearloPlaybackReplay'),
      str(ROOT/'build/research/b20-frame-diagnosis-v1/data/source-stereo.f32'),
      str(out/'gain48.f32'),str(out/'inference.json'),'mute','qwen-metal','--trace','960']
with (out/'run.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
print('Deferred native replay completed',flush=True)
