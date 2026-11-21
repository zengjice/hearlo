"""Compare only enrollment, with bit-identical V2 routing as the replay control."""
import hashlib
import json
import numpy as np
import soundfile as sf
from embed import ASSETS, CONFIG, HERE, RATE, embedding, extractor, source
from replay import HERE as V2
from replay import annotations, intervals, metrics, route

def seconds(mask):
    return np.count_nonzero(mask)/100

def stat(mask,region):
    return {'s':seconds(mask & region), 'total_s':seconds(region)}

def regions(labels,ids,person):
    count=labels.sum(axis=1)
    present=labels[:,ids.index(person)]
    target=present & (count==1)
    other=~present & (count==1)
    long=np.zeros_like(target)
    onset=long.copy()
    handoff=long.copy()
    for a,b in intervals(target):
        if b-a>=200:
            long[a:b]=True
            onset[a:a+100]=True
    for a,b in intervals(other):
        if present[max(0,a-50):a].any():
            handoff[a:min(a+100,b)]=True
    return long,onset,handoff

def compare(split,registrations,model):
    base=dict(np.load(V2/(split+'-features.npz')))
    vectors=dict(np.load(HERE/(split+'-embeddings.npz')))
    old_masks=dict(np.load(V2/(split+'-short-veto-masks.npz')))
    config=CONFIG[split]
    labels,ids=annotations(config,config['score'])
    # Optimistic ceiling for this fixed segmentation and timing; never used for rendering.
    fast_only_scores = np.where(np.isfinite(base['scores'][:,:,:1]), 1., np.nan)
    optimistic,_ = route({**base,'scores':fast_only_scores},0,'short_veto')
    rows={}
    for idx,(person,chosen) in enumerate(registrations.items()):
        a,b=chosen['original_centiseconds']
        wav,rate=sf.read(source(split),start=a*160,stop=b*160,dtype='float32')
        assert rate==RATE
        a1,b1=chosen['replacement_centiseconds']
        p=ASSETS.with_name('target-speaker-reference-v3')/(split+'-'+person+'.wav')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==chosen['sha256']
        alternate,rate=sf.read(p,dtype='float32')
        assert len(wav)==len(alternate)==(b1-a1)*160 and rate==RATE
        ref=embedding(model,wav); alt=embedding(model,alternate)
        mean=ref+alt
        refs=np.stack([ref,alt,mean/np.linalg.norm(mean)])
        sims=np.full((len(base['solo']),2,3),np.nan)
        for lane,(name,period) in enumerate([('short',2),('long',4)]):
            sims[::period,lane]=vectors[name] @ refs.T
        delta=np.nanmax(np.abs(sims[:,:,0]-base['scores'][:,:,idx]))
        assert delta<1e-5, (split,person,delta)
        f={**base,'scores':sims}
        long,onset,handoff=regions(labels,ids,person)
        masks={}; by={}
        for j,name in enumerate(['original','replacement','both']):
            mask,_=route(f,j,'short_veto')
            if j==0: assert np.array_equal(mask,old_masks[person])
            m=metrics(mask,labels,ids,person)
            m['first_second']=stat(mask,onset)
            m['after_first_second']=stat(mask,long & ~onset)
            m['handoff']=stat(mask,handoff)
            m['passes_solo']=bool(m['long']['fraction']>=.7 and m['other']['fraction']<=.005 and not m['wrong_whole_turns'])
            by[name]=m
            masks[name]=mask
        original=masks['original'];alternate_mask=masks['replacement']
        partition={}
        for name,reg in [('long',long),('first_second',onset),('after_first_second',long & ~onset)]:
            partition[name]={'missed_with_both_refs_separately_s':seconds(~original & ~alternate_mask & reg),
                             'recovered_by_replacement_s':seconds(~original & alternate_mask & reg),
                             'lost_by_replacement_s':seconds(original & ~alternate_mask & reg),
                             'covered_by_both_refs_separately_s':seconds(original & alternate_mask & reg)}
            assert abs(sum(partition[name].values())-seconds(reg))<1e-8
        assert all(not np.any(mask & ~optimistic) for mask in masks.values())
        missed_onset = onset & ~original & ~alternate_mask
        ceiling = {'all_first_seconds':stat(optimistic,onset),
                   'common_missed_first_seconds_blocked_even_with_maximal_identity_s':seconds(missed_onset & ~optimistic)}
        rows[person]={'optimistic_identity_diagnostic':ceiling,'original_similarity_replay_max_error':float(delta),'original_mask_identical':True,
                      'reference_cosine':float(ref@alt),'policies':by,'paired':partition}
    return rows

if __name__=='__main__':
    registrations=json.loads((HERE/'registrations.json').read_text())
    model=extractor()
    out={split:compare(split,reg,model) for split,reg in registrations.items()}
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for split,people in out.items():
        for person,row in people.items():
            for name,m in row['policies'].items():
                print(split,person,name,round(m['long']['fraction']*100,1),m['other']['wet_s'],
                      m['overlap']['wet_s'],m['first_second']['s'],m['after_first_second']['s'],m['handoff'],m['passes_solo'])
            print('  missed',row['paired'])
