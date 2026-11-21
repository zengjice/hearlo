"""Replay identity decisions with the same evidence and block deadlines as the listened-to version."""
from pathlib import Path
import bisect
import json
import sys
from collections import Counter

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'target-speaker-reference-v3'))
from score import regions,stat
import replay
from holdout import labels

def schedule(f,who):
    long_obs=[];short_obs=[]
    long_ready=[];short_ready=[]
    clock=0.
    for i,(seg,short_cost,long_cost) in enumerate(f['costs']):
        now=i*40
        observed=now+80
        deadline=now+100
        clock=max(observed,clock)+seg
        seg_ready=clock<=deadline
        for lane,(cost,obs,ready) in enumerate(((short_cost,short_obs,short_ready),(long_cost,long_obs,long_ready))):
            value=f['scores'][i,lane,who]
            if np.isfinite(value):
                clock+=cost
                obs.append((observed,value))
                ready.append(clock)
        j=bisect.bisect_right(long_ready,deadline)
        q=bisect.bisect_right(short_ready,deadline)
        yield seg_ready,long_obs[max(0,j-3):j],short_obs[max(0,q-2):q]

def trace(f,who,policy):
    shape=f['solo'].shape
    wet=np.zeros(shape,bool)
    reason=np.empty(shape, dtype='U30')
    locked=False
    last_wet=-10000
    boundary=None
    for i,(seg_ready,lr,sr) in enumerate(schedule(f,who)):
        start=i*40
        observed=start+80
        if not seg_ready or not lr or observed-lr[-1][0]>240:
            reason[i]='late_or_missing'
            locked=False
            continue
        le,lv=lr[-1]
        short_fresh=bool(sr and observed-sr[-1][0]<=160)
        short_ok=short_fresh and sr[-1][1]>=.35
        for k in range(4):
            now=start+k*10
            solo=f['solo'][i,k];overlap=f['overlap'][i,k]
            if f['change'][i,k] or overlap>=.50:
                boundary=now
                locked=False
            if now-last_wet>=160 or lv<.35:
                locked=False
            post=boundary is None or le-boundary>=800
            post_three=boundary is None or (len(lr)==3 and lr[0][0]-boundary>=800)
            three=len(lr)==3 and lr[-1][0]-lr[0][0]==320 and all(v>=.50 for _,v in lr)
            strict=post_three and three and solo>=.70 and overlap<=.20
            sustain=locked and lv>=.35 and solo>=.50 and overlap<=.30
            if post and short_ok and (strict or sustain):
                wet[i,k]=True
                reason[i,k]='wet'
                locked=True
                last_wet=now
                continue
            early=(policy=='early' and short_ok and len(sr)==2 and sr[1][0]-sr[0][0]==80
                   and min(v for _,v in sr)>=.50 and lv>=.35 and solo>=.70 and overlap<=.20
                   and (boundary is None or sr[0][0]-boundary>=800))
            if policy=='prefix' and short_ok and len(sr)==2 and sr[1][0]-sr[0][0]==80:
                c1,c2=(f['crop'][(end-80)//40] for end,_ in sr)
                early=(c1>=0 and c1==c2 and (boundary is None or c1>=boundary)
                       and min(v for _,v in sr)>=.50 and solo>=.70 and overlap<=.20)
            if early:
                wet[i,k]=True
                reason[i,k]='early'
                continue
            # Exclusive first failed prerequisite; simultaneous blockers may also be present.
            if not post:why='post_change_800ms'
            elif not short_ok:why='short_identity'
            elif solo<(.50 if locked else .70) or overlap>(.30 if locked else .20):why='solo_or_overlap'
            elif lv<.50:why='long_identity'
            elif not three:why='three_anchors'
            elif not post_three:why='three_after_change'
            else:raise AssertionError((i,k,lv,solo,overlap))
            reason[i,k]=why
    return wet.ravel(),reason.ravel()

def evaluate(split,policy):
    if split=='holdout':
        c=json.loads((HERE/'holdout/config.json').read_text())
        f=dict(np.load(HERE/'holdout/new-features.npz'))
        marks,ids=labels(*c['score'])
    else:
        c=replay.CONFIG[split]
        f=dict(np.load(replay.HERE/(split+'-features.npz')))
        marks,ids=replay.annotations(c,c['score'])
    result={}
    for j,person in enumerate(c['references']):
        baseline,_=replay.route(f,j,'short_veto')
        traced,_=trace(f,j,'base')
        assert np.array_equal(traced,baseline)
        if split!='holdout':
            with np.load(replay.HERE/(split+'-short-veto-masks.npz')) as original:
                assert np.array_equal(original[person],baseline)
        active=f
        if policy=='prefix':
            with np.load(HERE/(split+'-prefix.npz')) as cropped:
                cut=cropped['start']
                use=cut>=0
                scores=f['scores'].copy()
                costs=f['costs'].copy()
                scores[use,0]=cropped['scores'][use]
                costs[use,1]=np.maximum(cropped['costs'][use],costs[use,1])
                active={**f,'crop':cut,'scores':scores,'costs':costs}
        mask,why=trace(active,j,policy)
        long,onset,handoff=regions(marks,ids,person)
        other=(marks.sum(1)==1) & ~marks[:,ids.index(person)]
        overlap=marks.sum(1)>=2
        added=mask & ~baseline
        lost=baseline & ~mask
        row=replay.metrics(mask,marks,ids,person)
        row['onset']=stat(mask,onset);row['handoff']=stat(mask,handoff)
        row['added_s']={name:round((added & region).sum()/100,2) for name,region in
                        [('onset',onset),('other',other),('overlap',overlap),('handoff',handoff),('long',long),('silence',marks.sum(1)==0)]}
        row['lost_long_s']=float((long & lost).sum()/100)
        row['onset_reasons_s']={str(k):v/100 for k,v in Counter(why[onset]).items()}
        assert abs(sum(row['onset_reasons_s'].values())-row['onset']['total_s'])<1e-8
        row['turns']=[]
        for a,b in replay.intervals(onset):
            row['turns'].append(dict(start_s=round(c['score'][0]+a/100,2),
                                     wet_s=float(mask[a:b].sum()/100),
                                     reasons={str(k):v/100 for k,v in Counter(why[a:b]).items()}))
        row['added_other_intervals']=[[round(c['score'][0]+a/100,2),round(c['score'][0]+b/100,2)] for a,b in replay.intervals(added & other)]
        result[person]=row
    (HERE/(split+'-'+policy+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    policy,*splits=sys.argv[1:]
    for s in splits:
        for person,r in evaluate(s,policy).items():
            print(s,person,r['onset_reasons_s'],r['other']['wet_s'],r['overlap']['wet_s'],r['added_s'])
