"""Inspect frozen score distributions and the portion lost to actual deadlines."""
import sys
import numpy as np
from compare import choose, inputs, HERE
import trial


def describe(scores):
    return {'count':len(scores),'median':float(np.median(scores)) if len(scores) else None,
            'max':float(scores.max()) if len(scores) else None,'hit_at_0_85':int((scores>=.85).sum())}


def diagnose(split):
    conf,_,features,labels=inputs(split)
    first,last=conf['score']
    marks,ids=labels(conf['score'])
    f=dict(np.load(features))
    c=marks.sum(axis=1)
    rows={}
    for who in conf['references']:
        with np.load(HERE/(split+'-'+who+'-stream.npz')) as n:
            p=n['probability']
            wet=n['wet']
        trace=marks[:,ids.index(who)]
        n=len(marks)//16
        full=lambda m:m[:n*16].reshape(n,16).all(axis=1)
        target=(c==1)&trace
        positives=p[:n][full(target)]
        negatives=p[:n][full((c==1)&~trace)]
        instant,_,_,_=choose(p,np.zeros_like(p),f)
        ideal=trial.summary(instant,wet,marks,ids,who,first)
        rows[who]=dict(target_solo_scores=describe(positives),other_solo_scores=describe(negatives),
                       overall_score_max=float(p.max()),threshold_crossings=int((p>=.85).sum()),
                       zero_cpu_time_onset=ideal['onset'],zero_cpu_time_long=ideal['long'])
        print(split,who,rows[who],flush=True)
    return rows


if __name__=='__main__':
    trial.save(HERE/'score-diagnostics.json',{split:diagnose(split) for split in sys.argv[1:]})
