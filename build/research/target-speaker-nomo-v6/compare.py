"""Evaluate stream-time target identity against the V2 routing and independent labels."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import soundfile as sf

from acquire_fresh import HERE, EXT, GROUPS, acquire
from experiment import regions

sys.path.insert(0, str(HERE.parent/'target-speaker-short-identity-v5'))
import trial

MODEL = EXT/'upstream'
CHUNK_MS = 160
BLOCK_MS = 40
THRESHOLD = .85


def inputs(split):
    if split not in GROUPS:
        return trial.inputs(split)
    folder = HERE/split
    c = trial.read(folder/'config.json')
    acquire.holdout.meeting = c['meeting']
    acquire.holdout.rttm = Path(c['annotation'])
    return c, EXT/(c['meeting']+'.wav'), folder/'new-features.npz', lambda span:acquire.holdout.labels(*span)


def ready_probability(end, costs):
    completion = []
    clock = 0.
    for t, cost in zip(end, costs):
        clock = max(t, clock) + cost
        completion.append(clock)
    return np.array(completion)


def choose(probability, cost, f):
    wet = np.zeros(f['solo'].shape, dtype=bool)
    # The identity worker and V2 segmentation use separate work queues.
    end = np.arange(1, len(probability) + 1) * CHUNK_MS
    complete = ready_probability(end, cost)
    block = np.arange(len(wet)) * BLOCK_MS
    latest = np.minimum(np.searchsorted(end, block+80, side='right'),
                        np.searchsorted(complete, block+100, side='right'))-1
    boundary = 0
    seg_complete = 0.
    for i, (start, index) in enumerate(zip(block, latest)):
        seg_complete = max(start+80, seg_complete) + f['costs'][i,0]
        for k, (single, overlap, switched) in enumerate(zip(f['solo'][i], f['overlap'][i], f['change'][i])):
            frame = start+k*10
            if seg_complete>start+100:
                # An unknown transition during a missed segmentation block invalidates earlier identity.
                boundary = frame+10
                continue
            if switched or overlap>=.50:
                boundary = frame
            if index<0 or start+80-end[index]>200:
                continue
            wet[i,k] = (end[index]-CHUNK_MS>=boundary and probability[index]>=THRESHOLD
                        and single>=.70 and overlap<=.20)
    return wet.ravel(), end, complete, latest


def model_session():
    import torch
    sys.path.insert(0, str(MODEL))
    from nomo_pvad import NomoPVAD, NomoPVADSession
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = NomoPVAD(str(MODEL/'weights/nomo_pvad.pt'), eres2netv2_dir=str(EXT/'enrollment'))
    return NomoPVADSession(model)


def score_group(split, session):
    c, path, features, label = inputs(split)
    f = dict(np.load(features))
    first, last = c['score']
    marks, ids = label(c['score'])
    data, rate = sf.read(path, dtype='float32')
    assert rate == 16000 and data.ndim == 1
    hop = rate * CHUNK_MS // 1000
    meeting = data[first*rate:min(len(data),last*rate+1280)]
    rows = {}
    for j,(who,(a,b)) in enumerate(c['references'].items()):
        session.set_enrollment(data[a*rate:b*rate])
        probability = []
        costs = []
        for pos in range(0,len(meeting)-hop+1,hop):
            t = perf_counter()
            p = session.process_chunk(meeting[pos:pos+hop])
            costs.append((perf_counter()-t)*1000)
            probability.append(p)
        probability, costs = np.array(probability),np.array(costs)
        wet, end, complete, latest = choose(probability,costs,f)
        base,_ = trial.replay.route(f,j,'short_veto')
        old = HERE.parent/'target-speaker-short-identity-v5'
        if split not in GROUPS:
            with np.load(old/(split+'-masks.npz')) as masks:
                assert np.array_equal(base,masks[who+'_base'])
        baseline = trial.summary(base,base,marks,ids,who,first)
        candidate = trial.summary(wet,base,marks,ids,who,first)
        error_map = trial.read(old/'error-windows.json')
        known = []
        for error in error_map.get(split,[]):
            if error['target'] != who:
                continue
            a,b = [round((t-first)*100) for t in error['source_seconds']]
            ix = np.unique(latest[np.arange(a,b)//4])
            seen = [{'end_source_s':float(first+end[i]/1000),'p':float(probability[i])} for i in ix if i>=0]
            known.append(dict(kind=error['kind'],source_seconds=error['source_seconds'],
                              scores_available=seen,candidate_wet_s=int(wet[a:b].sum())/100))
        # Count per-block protection results only after one model chunk can have arrived.
        blocks = np.arange(len(f['solo']))*40
        eligible = blocks+80>=CHUNK_MS
        chosen = latest[eligible]
        recent = (chosen>=0)&(blocks[eligible]+80-end[np.maximum(0,chosen)]<=200)
        latency = {str(p):float(np.percentile(costs,p)) for p in [50,95,99]}
        rows[who] = dict(base=baseline,candidate=candidate,known_errors=known,
                         cpu_chunk_cost_ms=latency,completion_lag_p95_ms=float(np.percentile(complete-end,95)),
                         no_recent_score_blocks=int((~recent).sum()),eligible_blocks=int(eligible.sum()),
                         onset_gain_pp=round(100*(candidate['onset']['wet_s']-baseline['onset']['wet_s'])/candidate['onset']['total_s'],4))
        np.savez_compressed(HERE/(split+'-'+who+'-stream.npz'), probability=probability,
                            costs_ms=costs,completion_ms=complete,wet=wet,base=base)
        trial.save(HERE/(split+'-partial.json'),dict(meeting=c['meeting'],score=c['score'],people=rows))
        print(split,who,'P95',round(latency['95'],1),'onset',
              baseline['onset']['wet_s'],candidate['onset']['wet_s'],'other',
              baseline['other']['wet_s'],candidate['other']['wet_s'],flush=True)
    trial.save(HERE/(split+'-results.json'),dict(meeting=c['meeting'],score=c['score'],people=rows))


def smoke(session):
    ref,rate=sf.read(MODEL/'examples/enroll.wav',dtype='float32')
    test,_=sf.read(MODEL/'examples/test.wav',dtype='float32')
    assert rate==16000
    session.set_enrollment(ref)
    actual=[]
    for i in range(0,len(test)-2559,2560):
        t=perf_counter()
        p=session.process_chunk(test[i:i+2560])
        actual.append([float(p),(perf_counter()-t)*1000])
    print('example first five and last five probabilities:',[round(p,3) for p,_ in actual[:5]],
          [round(p,3) for p,_ in actual[-5:]],flush=True)
    assert np.mean([p for p,_ in actual[:5]])>np.mean([p for p,_ in actual[-5:]])
    trial.save(HERE/'runtime.json',{'example_chunk_probabilities_and_ms':actual,
        'upstream_weights_sha256':trial.digest(MODEL/'weights/nomo_pvad.pt'),
        'speaker_enrollment_weights_sha256':trial.digest(EXT/'enrollment/pretrained_eres2netv2.ckpt')})


if __name__=='__main__':
    session=model_session()
    for split in sys.argv[1:]:
        if split=='smoke':
            smoke(session)
        else:
            score_group(split,session)
