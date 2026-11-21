"""Development-only calibration and a frozen, block-deadline-aware test."""
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import soundfile as sf

from acquire import HERE, EXT, V4, holdout, replay, regions
from experiment import schedule
from prefix import boundaries
from embed import embedding, extractor, source

DEV=['dev','cal1','cal2']
REG=['repeat','new','holdout']
DURATIONS=(400,600,800)

def read(path):return json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def inputs(split):
    if split in DEV[1:]+['blind','holdout']:
        out=V4/'holdout' if split=='holdout' else HERE/split
        c=read(out/'config.json')
        folder=replay.ASSETS.with_name('target-speaker-onset-v4') if split=='holdout' else EXT
        ann=Path(c.get('annotation',folder/(c['meeting']+'.rttm')))
        holdout.rttm=ann;holdout.meeting=c['meeting']
        return c,folder/(c['meeting']+'.wav'),out/'new-features.npz',lambda span:holdout.labels(*span)
    c=replay.CONFIG[split]
    return c,source(split),replay.HERE/(split+'-features.npz'),lambda span:replay.annotations(c,span)

def templates(model,x,c):
    return np.stack([embedding(model,x[a*16000:b*16000]) for a,b in c['references'].values()])

def gold(split,model):
    cache=HERE/(split+'-gold.json')
    if cache.exists():return read(cache)
    c,path,_,label=inputs(split)
    first,last=c['score']; marks,ids=label([first-1,last+1])
    x,sr=sf.read(path,dtype='float32');assert sr==16000
    refs=templates(model,x,c)
    turns=[]
    for i,who in enumerate(ids):
        for a,b in replay.intervals(marks[:,i] & (marks.sum(1)==1)):
            t=(first-1)*100+int(a)
            if a<100 or b-a<200 or t+200>last*100:continue
            audio=x[t*160:(t+80)*160]
            sims=[(refs @ embedding(model,audio[:d*16])).tolist() for d in DURATIONS]
            turns.append(dict(who=who,centiseconds=t,scores=sims))
    result={'targets':list(c['references']),'turns':turns}
    save(cache,result)
    return result

def trials(rows):
    for g in rows:
        for turn in g['turns']:
            for j,who in enumerate(g['targets']):
                yield turn['who']==who, np.array(turn['scores'])[:,j]

def thresholds(rows):
    neg=np.array([s for target,s in trials(rows) if not target])
    assert len(neg)>0 and any(p for p,_ in trials(rows))
    return ((np.floor(neg.max(axis=0)*100)+1)/100).tolist()

def accuracy(rows,T):
    cases=list(trials(rows))
    report=[]
    for i,d in enumerate(DURATIONS):
        positive=np.array([s[i] for ok,s in cases if ok])
        negative=np.array([s[i] for ok,s in cases if not ok])
        report.append(dict(duration_ms=d,tp=int(sum(positive>=T[i])),positive=len(positive),
                           fp=int(sum(negative>=T[i])),negative=len(negative)))
    return report

def calibrate():
    model=extractor()
    dg={s:gold(s,model) for s in DEV}
    cut=thresholds(dg.values())
    folds={}
    for s in DEV:
        fold=thresholds([dg[k] for k in DEV if k!=s])
        folds[s]=dict(thresholds=fold,metrics=accuracy([dg[s]],fold))
    frozen=dict(calibration_groups=DEV,thresholds=cut,pooled=accuracy(dg.values(),cut),folds=folds,
                inputs={s:digest(HERE/(s+'-gold.json')) for s in DEV},protocol_sha256=digest(HERE/'protocol.json'))
    p=HERE/'frozen.json'
    if p.exists():assert read(p)==frozen
    else:save(p,frozen)
    print('frozen',cut,frozen['pooled'],flush=True)

def active_inputs(split,f,c,path):
    cuts=np.array(list(boundaries(f)))
    if split in ['dev']+REG:
        src=V4/(split+'-prefix.npz')
    else:
        src=HERE/(split+'-prefix.npz')
        if not src.exists():
            model=extractor();x,rate=sf.read(path,dtype='float32'); assert rate==16000
            refs=templates(model,x,c);offset=c['score'][0]*16000
            starts=np.full(len(cuts),-1); costs=np.zeros(len(cuts)); scores=np.full((len(cuts),len(refs)),np.nan)
            for i in range(0,len(cuts),2):
                end=i*40+80;start=cuts[i]
                if not 400<=end-start<800:continue
                tic=perf_counter()
                scores[i]=refs @ embedding(model,x[offset+start*16:offset+end*16])
                costs[i]=(perf_counter()-tic)*1000
                starts[i]=start
            np.savez(src,start=starts,costs=costs,scores=scores)
    crop=dict(np.load(src))
    observed=np.arange(len(cuts))*40+80
    use=crop['start']>=0
    np.testing.assert_array_equal(use,(np.arange(len(cuts))%2==0)&(observed-cuts>=400)&(observed-cuts<800))
    assert np.array_equal(crop['start'][use],cuts[use])
    scores=f['scores'].copy();costs=f['costs'].copy()
    scores[use,0]=crop['scores'][use];costs[use,1]=np.maximum(crop['costs'][use],costs[use,1])
    return {**f,'scores':scores,'costs':costs},cuts

def duration_bin(ms):return 0 if ms<500 else (1 if ms<700 else 2)

def early_mask(f,j,cuts,T):
    early=np.zeros(f['solo'].shape,bool)
    boundary=0;quiet=0
    for i,(timely,long,short) in enumerate(schedule(f,j)):
        start=i*40;observed=start+80
        eligible=(timely and long and observed-long[-1][0]<=240 and len(short)==2 and
                  short[1][0]-short[0][0]==80 and observed-short[-1][0]<=160)
        anchor=-1
        if eligible:
            a,b=(cuts[(end-80)//40] for end,_ in short)
            if a==b and all(400<=end-a<=1000 and v>=T[duration_bin(min(800,end-a))] for end,v in short):
                anchor=a
        for k in range(4):
            now=start+k*10;solo=f['solo'][i,k];overlap=f['overlap'][i,k]
            if f['change'][i,k] or overlap>=.50:boundary=now
            if solo>=.50 and overlap<=.30:
                if quiet>=200:boundary=now
                quiet=0
            else:quiet+=10
            early[i,k]=(anchor==boundary and 0<=now-boundary<=1000 and solo>=.70 and overlap<=.20)
    return early.ravel()

def summary(mask,base,marks,ids,who,first):
    long,onset,hand=regions(marks,ids,who)
    count=marks.sum(1);other=(count==1)&~marks[:,ids.index(who)]
    change=mask & ~base
    row=replay.metrics(mask,marks,ids,who)
    row['onset']={'wet_s':int((onset&mask).sum())/100,'total_s':int(onset.sum())/100}
    row['handoff']={'wet_s':int((hand&mask).sum())/100,'total_s':int(hand.sum())/100}
    for name,area in [('other',other),('overlap',count>=2),('handoff',hand),('silence',count==0),('onset',onset)]:
        row['added_'+name+'_s']=int((change&area).sum())/100
    row['wrong_segments_new']=[[round(first+a/100,2),round(first+b/100,2)] for a,b in replay.intervals(change&other)]
    return row

def evaluate(split, frozen):
    c,path,npz,label=inputs(split)
    f=dict(np.load(npz)); active,cuts=active_inputs(split,f,c,path)
    marks,ids=label(c['score']);rows={};masks={}
    for j,who in enumerate(c['references']):
        base,_=replay.route(f,j,'short_veto')
        if split in ['dev','repeat','new']:
            assert np.array_equal(base,np.load(replay.HERE/(split+'-short-veto-masks.npz'))[who])
        # Both controls and calibrated candidate use the same cropped work and observed completion times.
        core,_=replay.route(active,j,'short_veto')
        modes={'base':base,'flat':core|early_mask(active,j,cuts,[.50]*3),
               'candidate':core|early_mask(active,j,cuts,frozen['thresholds'])}
        rows[who]={k:summary(v,base,marks,ids,who,c['score'][0]) for k,v in modes.items()}
        for k,v in modes.items():masks[who+'_'+k]=v
    model=extractor()
    g=gold(split,model)
    result=dict(meeting=c['meeting'],score=c['score'],references=c['references'],people=rows,
                gold=accuracy([g],frozen['thresholds']),gold_flat=accuracy([g],[.50]*3),
                freeze_sha256=digest(HERE/'frozen.json'))
    np.savez_compressed(HERE/(split+'-masks.npz'),**masks)
    save(HERE/(split+'-results.json'),result)
    for who,r in rows.items():
        print(split,who,[(k,x['onset'],x['other']['wet_s'],x['added_overlap_s']) for k,x in r.items()],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':calibrate()
    else:
        frozen=read(HERE/'frozen.json')
        for split in sys.argv[1:]:evaluate(split,frozen)
