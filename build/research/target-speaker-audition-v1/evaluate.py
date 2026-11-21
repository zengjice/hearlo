import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / 'protocol.json').read_text())
ANNOTATIONS = HERE.parent / 'aishell4-data-pilot-v1/sources'


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def activity(config, bounds):
    start, end = bounds
    time = start + (np.arange((end-start)*100) + 0.5) / 100
    path = ANNOTATIONS / (config['id'] + '.rttm')
    rows = [row.split() for row in path.read_text().splitlines()]
    speakers = sorted({r[7] for r in rows})
    active = np.zeros((len(time),len(speakers)), bool)
    for row in rows:
        t, length = map(float,row[3:5])
        active[(time >= t) & (time < t+length),speakers.index(row[7])] = True
    return active, speakers


def compute(config, scores, model, threshold):
    reference, ids = activity(config,config['reference'])
    k = ids.index(config['target'])
    assert reference[:,k].all() and np.all(reference.sum(axis=1)==1)
    ref, _ = activity(config,config['score'])
    count = ref.sum(axis=1)
    target = ref[:,k] & (count==1)
    other = ~ref[:,k] & (count==1)
    elapsed = scores['elapsed_ms']
    compute_ms = elapsed[:,0]+elapsed[:,1 if model=='pvad' else 2]
    times_ok = np.repeat(compute_ms<=20,4)
    solo = (scores['solo']>=.70) & (scores['overlap']<=.20)
    raw = scores[model]>=threshold
    mask = raw & solo & times_ok
    long_target = np.zeros_like(mask)
    onset_lags = []
    for start,end in spans(target):
        if end-start >= 200:
            long_target[start:end] = True
            hits = np.flatnonzero(mask[start:end])
            onset_lags.append(int(hits[0])*10 if len(hits) else None)
    def stats(region):
        n=int(region.sum())
        h=int(np.count_nonzero(mask & region))
        return {'seconds':n/100,'changed_sec':h/100,'fraction':h/n if n else None}
    wrong_turns = []
    for j,who in enumerate(ids):
        if j==k: continue
        for a,b in spans(other & ref[:,j]):
            if b-a>=50 and mask[a:b].mean()>=.90:
                wrong_turns.append([who,config['score'][0]+a/100,config['score'][0]+b/100])
    return mask, target, {
        'model':model,'threshold':threshold,'long_target':stats(long_target),'target':stats(target),
        'non_target':stats(other),'overlap':stats(count>=2),'silence':stats(count==0),
        'wrong_turns_proxy':wrong_turns,'onset_ms_long_target':onset_lags,
        'false_sec_before_overlap_and_deadline_gate':float(np.count_nonzero(raw & other)/100),
        'overlap_veto_recall_at_point20':float(np.mean(scores['overlap'][count>=2]>.20)) if np.any(count>=2) else None,
        'deadline_misses':int(np.sum(compute_ms>20)),'blocks':len(compute_ms),
        'compute_ms_p95':float(np.percentile(compute_ms,95)),
        'utterance_proxy':'continuous same non-target speaker alone >=0.5s and >=90% changed'
    }


def choose(rows):
    candidates = [r for r in rows if r['non_target']['fraction']<=.005 and r['long_target']['fraction']>0]
    if candidates:
        return max(candidates,key=lambda r:(r['long_target']['fraction'],-r['non_target']['fraction']))
    useful = [r for r in rows if r['long_target']['fraction']>=.30]
    return min(useful or rows, key=lambda r:(r['non_target']['fraction'],-r['long_target']['fraction']))


def write(name, data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    split=sys.argv[1]
    scores=np.load(HERE/(split+'-scores.npz'))
    if split=='dev':
        rows=[compute(PROTOCOL[split], scores, model, t)[2] for model,values in PROTOCOL['models'].items() for t in values]
        write('dev-results.json',rows)
        winner=choose(rows)
        write('chosen.json',{'model':winner['model'],'threshold':winner['threshold'],
               'dev_scores_sha256':hashlib.sha256((HERE/'dev-scores.npz').read_bytes()).hexdigest()})
        for r in rows:print(r['model'],r['threshold'],round(r['long_target']['fraction'],4),round(r['non_target']['fraction'],4))
    else:
        winner=json.loads((HERE/'chosen.json').read_text())
        mask,target,result=compute(PROTOCOL[split],scores,winner['model'],winner['threshold'])
        write('eval-results.json',result)
        np.savez(HERE/'render-masks.npz',auto=mask,annotated=target)
        print(json.dumps(result,ensure_ascii=False))
