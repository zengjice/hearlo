"""Summarize the fixed acceptance checks and separate onset boundary errors from identity scores."""
from pathlib import Path
import json
import numpy as np
from trial import HERE,DEV,REG,read,save,digest,inputs,boundaries,replay

def run():
    fhash=digest(HERE/'frozen.json')
    groups=DEV+REG+['blind']
    regrows=[]
    pooled_dev=0;pooled_fresh=0;fresh_long_delta=0
    all_safe=True;all_product=True
    for split in groups:
        r=read(HERE/(split+'-results.json'))
        assert r['freeze_sha256']==fhash
        c,path,features,label=inputs(split)
        grid=np.array(list(boundaries(dict(np.load(features)))))
        btimes=np.unique(grid)/1000+c['score'][0]
        oracle=read(HERE/(split+'-gold.json'))
        for who,variants in r['people'].items():
            base=variants['base']; cand=variants['candidate']
            delta=round(cand['onset']['wet_s']-base['onset']['wet_s'],2)
            long_delta=round(cand['long']['wet_s']-base['long']['wet_s'],2)
            if split in DEV:pooled_dev+=delta
            if split=='blind':pooled_fresh+=delta;fresh_long_delta+=long_delta
            safe=all(cand['added_'+k+'_s']==0 for k in ('other','handoff','overlap'))
            all_safe &= safe
            product=cand['long']['fraction']>=.7 and cand['other']['fraction']<=.005 and not cand['wrong_whole_turns']
            all_product &= product
            pairs=zip(base['first_hit_ms'],cand['first_hit_ms'])
            earlier=later=0
            for a,b in pairs:
                a=float('inf') if a is None else a;b=float('inf') if b is None else b
                earlier+=b<a;later+=b>a
            ref_onsets=[t['centiseconds']/100 for t in oracle['turns'] if t['who']==who]
            near=sum(np.any(abs(btimes[btimes>c['score'][0]]-t)<=.200001) for t in ref_onsets)
            regrows.append(dict(split=split,target=who,onset_delta=delta,long_delta=long_delta,earlier=int(earlier),
                                later=int(later),gold_turns=len(ref_onsets),boundary_within_200ms=int(near),safe=bool(safe),numeric_product=bool(product)))
    result=dict(rows=regrows,pooled_dev_first_second_delta_s=round(pooled_dev,2),pooled_fresh_first_second_delta_s=round(pooled_fresh,2),
                fresh_long_delta_s=round(fresh_long_delta,2),no_new_misrouting=bool(all_safe),
                issue_audition=bool(pooled_dev>0 and pooled_fresh>0 and fresh_long_delta>=0 and all_safe),
                all_previous_numeric_gates=bool(all_product))
    save(HERE/'decision.json',result)
    print(result)
if __name__=='__main__':run()
