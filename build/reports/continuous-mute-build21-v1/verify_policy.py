from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BUILD=Path('/Volumes/Inbox/Hearlo/build/gravtice-continuous-mute-b21')
sys.path.insert(0,str(ROOT/'Tools/DetectorReplay'))
from confirmed_continuation import ContinuationGate

def read(path):return json.loads(path.read_text())

output=Path('/Volumes/Inbox/Hearlo/experiments/continuous-mute-build21-v1')
output.mkdir(exist_ok=True)
link=HERE/'data'
if not link.exists():link.symlink_to(output,target_is_directory=True)
rows=[]
for item in read(ROOT/'datasets/2026-11-10-v1/manifests/qwen-exposed-dev.json')['contexts']:
    key=str(item['id'])
    query=ROOT/f'build/research/meeting-primary-adaptation-v1/native/dev-{key}/queries.csv'
    logits=ROOT/f'build/research/qwen-single-head-anchored-v1/dev-logits/{key}.npz'
    rows.append(('dev-'+key,np.loadtxt(query,delimiter=',',ndmin=2)[:,5],np.load(logits)['logits'].astype(float)))
query=ROOT/'build/research/meeting-primary-adaptation-v1/native/meeting/queries.csv'
logits=ROOT/'build/research/qwen-single-head-anchored-v1/train-logits/meeting.npz'
rows.append(('old-meeting',np.loadtxt(query,delimiter=',',ndmin=2)[:,5],np.load(logits)['logits'].astype(float)))
new=ROOT/'build/research/b20-frame-diagnosis-v1'
query=np.loadtxt(new/'data/phase-15595/queries.csv',delimiter=',',ndmin=2)
rows.append(('b20',query[:,1],query[:,3:].reshape(-1,3,2)))
fixture=output/'policy-fixture.csv';counts=[]
with fixture.open('w') as f:
    for key,cells,logits in rows:
        probabilities=np.exp(-np.logaddexp(0,-(logits[...,1]-logits[...,0])))
        policy=ContinuationGate(0.005040474721221557);accepted=0
        for cell,p in zip(cells,probabilities):
            decision=policy.accept(int(cell),p);accepted+=int(decision)
            f.write(f'{key},{int(cell)},{p[0]:.17g},{p[1]:.17g},{p[2]:.17g},{int(decision)}\n')
        counts.append({'stream':key,'rows':len(cells),'accepted':accepted})
run=subprocess.run([str(BUILD/'qwen-confirmation-tests'),str(fixture)],check=True,capture_output=True,text=True)
# The original phase reconstruction supplies identical immutable model input.
pcm=np.fromfile(new/'data/analysis16.f32',dtype='<f4')
aligned=np.r_[np.zeros(24959,dtype=np.float32),pcm]
aligned.astype('<f4').tofile(output/'analysis-aligned16.f32')
result={'passed':True,'streams':len(rows),'rows':sum(r['rows'] for r in counts),'counts':counts,
        'stdout':run.stdout,'fixture_sha256':hashlib.sha256(fixture.read_bytes()).hexdigest(),
        'policy_sha256':hashlib.sha256((ROOT/'Detector/Qwen/QwenConfirmation.hpp').read_bytes()).hexdigest(),
        'encoder_input_sha256':hashlib.sha256((output/'analysis-aligned16.f32').read_bytes()).hexdigest()}
(HERE/'policy-parity.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='counts'},indent=2))
