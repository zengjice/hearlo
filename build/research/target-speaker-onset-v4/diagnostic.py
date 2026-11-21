"""Post-hoc diagnostic only: start the CAM++ window at a labeled solo onset."""
import json
import numpy as np
import soundfile as sf
from experiment import HERE, replay, labels
from embed import embedding,extractor,source

model=extractor()
out={}
for split in ('dev','repeat','new','holdout'):
    if split=='holdout':
        c=json.loads((HERE/'holdout/config.json').read_text())
        wav=replay.ASSETS.with_name('target-speaker-onset-v4')/(c['meeting']+'.wav')
        get_labels=lambda span: labels(*span)
    else:
        c=replay.CONFIG[split]
        wav=source(split)
        get_labels=lambda span:replay.annotations(c,span)
    first,last=c['score']
    # Look beyond score edges only for boundary validation; actual scored waveforms always lie inside.
    marks,ids=get_labels([first-1,last+1])
    x,sr=sf.read(wav,dtype='float32')
    assert sr==16000
    names=list(c['references'])
    refs=np.stack([embedding(model,x[a*sr:b*sr]) for a,b in c['references'].values()])
    cells=[]
    for i,id in enumerate(ids):
        for a,b in replay.intervals(marks[:,i] & (marks.sum(1)==1)):
            if a<100 or a>=(last-first+1)*100 or b-a<200:continue
            t=(first-1)*100+int(a)
            if t+200>last*100:continue
            values={}
            for length in (40,60,80):
                samples=x[t*160:(t+length)*160]
                values[str(length)]=(refs @ embedding(model,samples)).tolist()
            cells.append(dict(solo=id,begin_s=t/100,similarities=values))
    out[split]=dict(targets=names,turns=cells)
    for j,p in enumerate(names):
        for duration in ('40','60','80'):
            pos=[r['similarities'][duration][j] for r in cells if r['solo']==p]
            neg=[r['similarities'][duration][j] for r in cells if r['solo']!=p]
            print(split,p,duration,sum(v>=.5 for v in pos),len(pos),sum(v>=.5 for v in neg),len(neg))
(HERE/'oracle-boundary.json').write_text(json.dumps(out,indent=2)+'\n')
