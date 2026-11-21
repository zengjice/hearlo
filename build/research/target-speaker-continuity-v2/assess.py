import json
import numpy as np
from replay import CONFIG,HERE,annotations,intervals,metrics,route

def diagnostic(split,policy):
    config=CONFIG[split]
    f=dict(np.load(HERE/(split+'-features.npz')))
    labels,ids=annotations(config,config['score'])
    rows={};masks={}
    for col,person in enumerate(config['references']):
        mask,missing=route(f,col,policy)
        row=metrics(mask,labels,ids,person)
        overlap=labels.sum(axis=1)>=2
        target=labels[:,ids.index(person)]
        bad=mask & ~target & (labels.sum(axis=1)==1)
        row['wrong_source_intervals_s']=[[round(config['score'][0]+a/100,2),round(config['score'][0]+b/100,2)] for a,b in intervals(bad)]
        row['overlap_target_present_s']=np.count_nonzero(mask & overlap & target)/100
        row['blocks_without_timely_evidence']=missing
        row['passed_numeric_solo_gates']=bool(row['long']['fraction']>=.70 and row['other']['fraction']<=.005 and not row['wrong_whole_turns'])
        rows[person]=row
        masks[person]=mask
        print(split,person,policy,row['long']['fraction'],row['other']['fraction'],row['other']['wet_s'],row['overlap']['wet_s'],row['longest_correct_ms'])
    name=split+'-'+policy.replace('_','-')
    np.savez(HERE/(name+'-masks.npz'),**masks)
    (HERE/(name+'.json')).write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':
    import sys
    for split in sys.argv[1:]:
        for policy in ('fresh_entry','short_veto'):diagnostic(split,policy)
