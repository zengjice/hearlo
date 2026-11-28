"""Test the narrow long-turn route without changing how V2 identifies a speaker."""
import sys

import numpy as np

from compare import HERE, inputs
import trial

TURN_CELLS=400
SETTLE_CELLS=120


def long_gate(f):
    """Wait for 1.2 seconds of uninterrupted estimated solo after a boundary."""
    solo=f['solo'].ravel()
    overlap=f['overlap'].ravel()
    change=f['change'].ravel()
    history=(solo>=.50)&(overlap<=.30)
    gate=np.zeros_like(history)
    count=0
    for k in range(len(history)):
        if change[k] or not history[k]:
            count=0
        else:
            count+=1
        gate[k]=count>=SETTLE_CELLS
    return gate


def measure(name):
    c,_,feature,label=inputs(name)
    with np.load(feature) as z:
        f=dict(z)
    marks,ids=label(c['score'])
    count=marks.sum(axis=1)
    gate=long_gate(f)
    rows={}
    for j,who in enumerate(c['references']):
        base,_=trial.replay.route(f,j,'short_veto')
        safe=base&gate
        selected=marks[:,ids.index(who)]
        long=np.zeros(len(base),bool)
        after=np.zeros(len(base),bool)
        count_turns=0
        for start,end in trial.replay.intervals(selected&(count==1)):
            if end-start>=TURN_CELLS:
                long[start:end]=True
                after[start+SETTLE_CELLS:end]=True
                count_turns+=1
        rows[who]={'turns_4s':count_turns}
        for mode,mask in [('base',base),('settled',safe)]:
            r=trial.summary(mask,base,marks,ids,who,c['score'][0])
            r['4s_target_full']=metric(long,mask)
            r['4s_target_after_1200ms']=metric(after,mask)
            r['passes_restricted_numeric']=bool(count_turns>=2 and r['4s_target_after_1200ms']['fraction']>=.70 and
                                                r['other']['fraction']<=.005 and not r['wrong_whole_turns'])
            rows[who][mode]=r
        assert not np.any(safe&~base)
    return dict(meeting=c['meeting'],score=c['score'],people=rows)


def metric(region,mask):
    whole=int(region.sum())
    hits=int((region&mask).sum())
    return dict(wet_s=hits/100,total_s=whole/100,fraction=hits/whole if whole else None)


if __name__=='__main__':
    trials={name:measure(name) for name in sys.argv[1:]}
    trial.save(HERE/'long-turn-results.json',trials)
    for name,g in trials.items():
        for who,rows in g['people'].items():
            print(name,who,rows['turns_4s'],[(k,d['4s_target_after_1200ms'],d['other']['wet_s'],d['overlap']['wet_s'],d['passes_restricted_numeric'])
                                           for k,d in rows.items() if k!='turns_4s'])
