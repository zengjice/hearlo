import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
from evaluate import HERE, PROTOCOL, spans, activity

EXT = Path('/Volumes/Inbox/Hearlo/experiments/target-speaker-audition-v1')
rate = 16000
config = PROTOCOL['eval']
audio, sr = sf.read(EXT/(config['id']+'.wav'),dtype='float32')
assert sr==rate
a,b=config['score']
start,end=config['listen']
assert a<=start<end<=b
# Warm the DSP on the preceding source. Append its exact delay to recover the tail.
source=audio[:b*rate]
padded=np.pad(source,(0,640)).astype('float32')
effect=subprocess.run([str(EXT/'render')],input=padded.tobytes(),capture_output=True,check=True)
wet=np.frombuffer(effect.stdout,'float32')[640:][a*rate:b*rate]
dry=audio[a*rate:b*rate]
assert len(wet)==len(dry) and np.all(np.isfinite(wet))
window=slice((start-a)*rate,(end-a)*rate)
versions={'original':dry[window]}
masks=np.load(HERE/'render-masks.npz')
changed={}
for key in ['annotated','auto']:
    envelope=np.repeat(masks[key].astype(np.float32),160)
    for left,right in spans(masks[key]):
        begin=int(left)*160
        finish=int(right)*160
        fade=min(128,(finish-begin)//2)
        edge=.5-.5*np.cos(np.linspace(0,np.pi,fade))
        envelope[begin:begin+fade]=edge
        envelope[finish-fade:finish]=edge[::-1]
    out=dry + envelope*(wet-dry)
    assert np.array_equal(out[envelope==0],dry[envelope==0])
    versions[key]=out[window]
    changed[key]=float(envelope[window].sum()/rate)
r0,r1=config['reference']
versions['reference']=audio[r0*rate:r1*rate]
gain=min(4, .92/max(np.abs(v).max() for v in versions.values()))
folder=HERE/'listen'
folder.mkdir(exist_ok=True)
files={}
for key,v in versions.items():
    path=folder/(key+'.wav')
    sf.write(path,gain*v,rate,subtype='PCM_16')
    restored,returned_rate=sf.read(path,dtype='int16')
    assert returned_rate==rate and len(restored)==len(v)
    files[key]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'duration_sec':len(v)/rate}
raw,_=sf.read(folder/'original.wav',dtype='int16')
for key in ['annotated','auto']:
    processed,_=sf.read(folder/(key+'.wav'),dtype='int16')
    assert np.array_equal(processed[~np.repeat(masks[key],160)[window]],raw[~np.repeat(masks[key],160)[window]])
active,ids=activity(config,config['listen'])
solo_target=active[:,ids.index(config['target'])] & (active.sum(axis=1)==1)
assert np.array_equal(solo_target,masks['annotated'][(start-a)*100:(end-a)*100])
manifest={'dataset':'AISHELL-4, Beijing Shell Shell Technology Co., Ltd., CC BY-SA 4.0',
          'meeting':config['id'],'speaker':config['target'],'excerpt_sec':[start,end],
          'reference_sec':[r0,r1],'gain_all_variants':float(gain),'effect_seconds_weighted':changed,
          'audio':files,'choice':json.loads((HERE/'chosen.json').read_text()),'phase':'research listening sample'}
(folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(manifest)
