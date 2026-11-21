"""Score a short post-turn suffix in place of a scheduled short speaker window."""
import sys
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'target-speaker-reference-v3'))
from embed import extractor,embedding,source
import replay

HERE=Path(__file__).resolve().parent

def boundaries(f):
    boundary=0
    quiet=0
    for i in range(len(f['solo'])):
        for k in range(4):
            now=i*40+k*10
            if f['change'][i,k] or f['overlap'][i,k]>=.50:
                boundary=now
            solo=f['solo'][i,k]>=.50 and f['overlap'][i,k]<=.30
            if solo:
                if quiet>=200:
                    boundary=now
                quiet=0
            else:
                quiet+=10
        yield boundary

def prepare(split):
    if split=='holdout':
        c=json.loads((HERE/'holdout/config.json').read_text())
        path=replay.ASSETS.with_name('target-speaker-onset-v4')/(c['meeting']+'.wav')
        f=np.load(HERE/'holdout/new-features.npz')
    else:
        c=replay.CONFIG[split];path=source(split)
        f=np.load(replay.HERE/(split+'-features.npz'))
    audio,sr=sf.read(path,dtype='float32')
    assert sr==16000
    model=extractor()
    refs=np.stack([embedding(model,audio[a*sr:b*sr]) for a,b in c['references'].values()])
    base=c['score'][0]*sr
    cut=np.full(len(f['solo']),-1,int)
    costs=np.zeros(len(cut))
    scores=np.full((len(cut),len(refs)),np.nan)
    for i,start in enumerate(boundaries(f)):
        end=i*40+80
        if i%2 or not 400<=end-start<800:continue
        t=perf_counter()
        scores[i]=refs @ embedding(model,audio[base+start*16:base+end*16])
        costs[i]=(perf_counter()-t)*1000
        cut[i]=start
    np.savez(HERE/(split+'-prefix.npz'),start=cut,costs=costs,scores=scores)
    print(split,'cropped hops',sum(cut>=0),flush=True)

if __name__=='__main__':
    for split in sys.argv[1:]:prepare(split)
