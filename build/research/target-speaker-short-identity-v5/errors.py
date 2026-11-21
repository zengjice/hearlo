"""Describe the evidence actually available at each added non-target or overlap interval."""
import numpy as np
from trial import HERE, DEV, REG, read, save, inputs, active_inputs, schedule, replay
from trial import duration_bin

def inspect(split):
    c,path,feature,label=inputs(split)
    f=dict(np.load(feature));active,cuts=active_inputs(split,f,c,path)
    marks,ids=label(c['score']);answers=[]
    masks=np.load(HERE/(split+'-masks.npz'))
    for j,who in enumerate(c['references']):
        target=marks[:,ids.index(who)]
        count=marks.sum(1);other=(count==1)&~target;overlap=count>=2
        delta=masks[who+'_candidate'] & ~masks[who+'_base']
        trace=list(schedule(active,j))
        for name,region in [('other',other),('overlap',overlap)]:
            for a,b in replay.intervals(delta & region):
                i=a//4;_,_,short=trace[i]
                evidence=[]
                for end,score in short:
                    observed_start=cuts[(end-80)//40]
                    length=min(800,end-observed_start) if end-observed_start>=400 else 800
                    lo=max(0,(end-length)//10);hi=min(len(marks),end//10)
                    evidence.append(dict(length_ms=int(length),score=float(score),
                                         bin=duration_bin(length),target_alone_s=int((target[lo:hi]&(count[lo:hi]==1)).sum())/100,
                                         other_alone_s=int(other[lo:hi].sum())/100,
                                         overlap_s=int(overlap[lo:hi].sum())/100))
                answers.append(dict(target=who,kind=name,source_seconds=[round(c['score'][0]+a/100,2),round(c['score'][0]+b/100,2)],
                                    start_cause='also_present_in_flat_control' if masks[who+'_flat'][a] else 'only_with_calibration',
                                    short_windows=evidence))
    return answers
if __name__=='__main__':
    results={s:inspect(s) for s in DEV+REG+['blind']}
    save(HERE/'error-windows.json',results)
    for s,rows in results.items():
        if rows:print(s,rows[:3])
