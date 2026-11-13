from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BUILD=Path('/Volumes/Inbox/Hearlo/build/gravtice-continuous-mute-b21')
MODEL=BUILD/'Hearlo.app/Contents/Helpers/HearloAudioProbe.app/Contents/XPCServices/HearloDetector.xpc/Contents/Resources'
INPUT=HERE/'data/analysis-aligned16.f32'
OUTPUT=HERE/'data/native-confirmation.csv'
assert not OUTPUT.exists(), 'Keep completed inference; do not silently repeat it'
assert hashlib.sha256((MODEL/'qwen-head.onnx').read_bytes()).hexdigest()=='68380223b4682f211a5d279763b800f48e8e598f5df121398c9933ec6b96c0c1'
assert hashlib.sha256(INPUT.read_bytes()).hexdigest()==json.loads((HERE/'policy-parity.json').read_text())['encoder_input_sha256']
args=[str(BUILD/'Detector/Qwen/qwen-native-probe'),'stream',str(MODEL),str(INPUT),str(OUTPUT)]
(HERE/'native-policy-protocol.json').write_text(json.dumps({'command':args,'hardware_audio_used':False,'cloud_used':False},indent=2)+'\n')
with (HERE/'native-policy.log').open('w') as log:
    subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
actual=np.loadtxt(OUTPUT,delimiter=',',ndmin=2)
reference=np.loadtxt(ROOT/'build/research/b20-frame-diagnosis-v1/data/phase-15595/queries.csv',delimiter=',',ndmin=2)
assert np.array_equal(actual[:,1:3],reference[:,:2]) and np.all(actual[:,0]==0)
logits=reference[:,3:].reshape(-1,3,2)
probabilities=np.exp(-np.logaddexp(0,-(logits[...,1]-logits[...,0])))
expected=[];last_end=None;threshold=0.005040474721221557
for cell,p in zip(reference[:,1].astype(int),probabilities):
    confidence=min(p[:2]) if last_end is not None and cell-2<=last_end else min(p)
    accepted=confidence>=threshold
    if accepted:last_end=cell
    expected.append((confidence,accepted,(cell-2)*320 if accepted else 0,cell*320 if accepted else 0))
expected=np.array(expected)
error=float(np.max(np.abs(actual[:,3]-expected[:,0])))
assert error<1e-6 and np.array_equal(actual[:,4:7],expected[:,1:4])
result={'passed':True,'rows':len(actual),'accepted':int(actual[:,4].sum()),'maximum_probability_error':error,
        'ordered_cells_and_commands_exact':True,'source_buffer_ms':100,'model_head_sha256':hashlib.sha256((MODEL/'qwen-head.onnx').read_bytes()).hexdigest(),
        'output_sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),'scope':'Direct GPU detector on frozen phase-aligned input; no hardware or human quality inference'}
(HERE/'native-policy-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
