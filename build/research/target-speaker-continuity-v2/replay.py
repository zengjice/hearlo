"""Replay the frozen speaker-routing policies with measured FIFO completion times."""
import bisect
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import sherpa_onnx as sherpa
import soundfile as sf

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'target-speaker-audition-v1'
ASSETS = Path('/Volumes/Inbox/Hearlo/experiments/target-speaker-audition-v1')
EXTRA = ASSETS.with_name('target-speaker-continuity-v2')
CONFIG = json.loads((HERE/'protocol.json').read_text())
RATE = 16000
STEP = 640
WINDOW = 19200


def embedding(extractor, data):
    stream = extractor.create_stream()
    stream.accept_waveform(RATE, data)
    stream.input_finished()
    v = np.asarray(extractor.compute(stream))
    return v / max(np.linalg.norm(v), 1e-10)


def features(split):
    c=CONFIG[split]
    source=(EXTRA if split=='new' else ASSETS)/(c['meeting']+'.wav')
    x,sr=sf.read(source,dtype='float32')
    first,last=c['score']
    assert x.ndim==1 and sr==RATE and len(x)>last*RATE+STEP
    audio=np.pad(x[first*RATE:last*RATE+STEP],(25600,0))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    segmenter=ort.InferenceSession(str(ASSETS/'segmentation.onnx'),opt,providers=['CPUExecutionProvider'])
    extractor=sherpa.SpeakerEmbeddingExtractor(sherpa.SpeakerEmbeddingExtractorConfig(
        model=str(ASSETS/'campplus.onnx'),provider='cpu',num_threads=1))
    refs=np.stack([embedding(extractor,x[a*RATE:b*RATE]) for a,b in c['references'].values()])
    count=(last-first)*25
    solo=np.zeros((count,4)); overlap=np.zeros_like(solo); change=np.zeros_like(solo,dtype=bool)
    costs=np.zeros((count,3)); scores=np.full((count,2,len(refs)),np.nan)
    centers=WINDOW-2*STEP+np.arange(4)*160+80
    idx=np.rint((centers-495)/270).astype(int)
    for i in range(count):
        end=25600+(i+2)*STEP
        t=perf_counter()
        probs=np.exp(segmenter.run(None,{'x':audio[end-WINDOW:end][None,None]})[0][0])
        cur=probs[idx,1:4]
        solo[i]=cur.sum(axis=1); overlap[i]=probs[idx,4:].sum(axis=1)
        # Compare tracks only within a single forward pass: slot indices can permute between calls.
        before=np.stack([probs[j-9:j-3,1:4].mean(0) for j in idx])
        change[i]=(cur.argmax(1)!=before.argmax(1)) & (cur.max(1)>.55) & (before.max(1)>.55)
        costs[i,0]=(perf_counter()-t)*1000
        for j,(period,width) in enumerate(((2,12800),(4,25600))):
            if i%period:continue
            t=perf_counter()
            scores[i,j]=refs @ embedding(extractor,audio[end-width:end])
            costs[i,j+1]=(perf_counter()-t)*1000
    np.savez(HERE/(split+'-features.npz'),solo=solo,overlap=overlap,change=change,costs=costs,scores=scores)
    print(split,'done',np.round(np.percentile(costs,95,axis=0),2),flush=True)


def route(f, ref_id, policy):
    continuation = policy in ('continuity','fresh_entry','short_veto')
    long = policy=='long' or continuation
    lane = int(long)
    fresh_ms = 240 if long else 160
    ttl_ms = 160
    clock = 0.
    ready, evidence, values = [], [], []
    short_ready, short_evidence, short_values = [], [], []
    wet = np.zeros(f['solo'].shape,dtype=bool)
    locked=False
    last_wet=-10000
    boundary=None
    unavailable=0
    for i,(solo,overlap,change) in enumerate(zip(f['solo'],f['overlap'],f['change'])):
        start=i*40; observed=start+80; deadline=start+100
        clock=max(clock,observed)+f['costs'][i,0]
        fast_ready=clock
        if policy=='short_veto' and np.isfinite(f['scores'][i,0,ref_id]):
            clock+=f['costs'][i,1]
            short_ready.append(clock)
            short_evidence.append(observed)
            short_values.append(f['scores'][i,0,ref_id])
        score=f['scores'][i,lane,ref_id]
        if np.isfinite(score):
            clock+=f['costs'][i,1+lane]
            ready.append(clock);evidence.append(observed);values.append(score)
        j=bisect.bisect_right(ready,deadline)-1
        valid=j>=0 and observed-evidence[j]<=fresh_ms and fast_ready<=deadline
        # V1 demands this block's scoring work meet its original deadline.
        if policy=='synchronous' and clock>deadline: valid=False
        short_ok=True
        if policy=='short_veto':
            q=bisect.bisect_right(short_ready,deadline)-1
            short_ok=q>=0 and observed-short_evidence[q]<=160 and short_values[q]>=.35
        if not valid:
            unavailable+=1
            locked=False
            continue
        for k in range(4):
            now=start+k*10
            if continuation:
                if change[k] or overlap[k]>=.50:
                    boundary=now
                    locked=False
            if not continuation:
                wet[i,k]=values[j]>=.50 and solo[k]>=.70 and overlap[k]<=.20
                continue
            if now-last_wet>=ttl_ms or values[j]<.35:
                locked=False
            if boundary is not None and evidence[j]-boundary<800:
                continue
            strict=values[j]>=.50 and solo[k]>=.70 and overlap[k]<=.20
            if strict and policy in ('fresh_entry','short_veto'):
                strict=(j>=2 and evidence[j]-evidence[j-2]==320
                        and min(values[j-2:j+1])>=.50
                        and (boundary is None or evidence[j-2]-boundary>=800))
            sustain=locked and values[j]>=.35 and solo[k]>=.50 and overlap[k]<=.30
            if (strict or sustain) and short_ok:
                wet[i,k]=True
                locked=True
                last_wet=now
    return wet.ravel(),unavailable


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def annotations(c,span):
    p=(EXTRA if c['meeting']=='L_R003S01C02' else HERE.parent/'aishell4-data-pilot-v1/sources')/(c['meeting']+'.rttm')
    rows=[s.split() for s in p.read_text().splitlines()]
    ids=sorted(set(r[7] for r in rows))
    ts=span[0]+(np.arange((span[1]-span[0])*100)+.5)/100
    marks=np.zeros((len(ts),len(ids)),bool)
    for row in rows:
        a=float(row[3]);b=a+float(row[4])
        marks[(ts>=a)&(ts<b),ids.index(row[7])]=True
    return marks,ids


def metrics(mask,marks,ids,person):
    index=ids.index(person)
    count=marks.sum(axis=1)
    target=marks[:,index] & (count==1)
    other=~marks[:,index] & (count==1)
    long=np.zeros_like(target); lag=[]
    for a,b in intervals(target):
        if b-a>=200:
            long[a:b]=True
            hits=np.flatnonzero(mask[a:b])
            lag.append(None if not hits.size else int(hits[0])*10)
    def stat(region):
        changed=np.count_nonzero(mask & region)
        n=np.count_nonzero(region)
        return dict(total_s=n/100,wet_s=changed/100,fraction=changed/n if n else None)
    wrong=[]
    for q in range(len(ids)):
        if q==index: continue
        for a,b in intervals(marks[:,q] & other):
            if b-a>=50 and mask[a:b].mean()>=.9: wrong.append([ids[q],a/100,b/100])
    runs=intervals(mask); target_runs=intervals(mask & target)
    max_run=lambda rs:int(max((b-a for a,b in rs),default=0))*10
    return dict(long=stat(long),other=stat(other),overlap=stat(count>=2),silence=stat(count==0),total_target=stat(target),
                changed_runs=len(runs),longest_ms=max_run(runs),longest_correct_ms=max_run(target_runs),
                first_hit_ms=lag,wrong_whole_turns=wrong)


def evaluate(split):
    c=CONFIG[split]
    f=dict(np.load(HERE/(split+'-features.npz')))
    marks,ids=annotations(c,c['score'])
    reports={};masks={}
    for k,(who,span) in enumerate(c['references'].items()):
        assert span[1]<=c['score'][0] or span[0]>=c['score'][1]
        enroll,enroll_ids=annotations(c,span)
        speaker_column=enroll_ids.index(who)
        assert np.mean(enroll[:,speaker_column])>=.95
        assert not np.any(np.delete(enroll,speaker_column,axis=1))
        reports[who]={}
        for policy in ('synchronous','available','long','continuity'):
            mask,skipped=route(f,k,policy)
            row=metrics(mask,marks,ids,who)
            row['blocks_without_timely_evidence']=skipped
            reports[who][policy]=row
            masks[who+'_'+policy]=mask
            print(split,who,policy,row['long']['wet_s'],row['long']['fraction'],row['other']['wet_s'],row['other']['fraction'],row['overlap']['wet_s'],row['longest_correct_ms'],flush=True)
    (HERE/(split+'-results.json')).write_text(json.dumps(reports,indent=2)+'\n')
    np.savez(HERE/(split+'-masks.npz'),**masks)


if __name__=='__main__':
    for name in sys.argv[1:]:
        features(name)
        evaluate(name)
