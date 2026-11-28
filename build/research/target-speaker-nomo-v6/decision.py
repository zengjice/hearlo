"""Apply the predeclared reuse and promotion criteria to the complete runs."""
from compare import HERE
import trial

names=['blind','repeat','cal2','holdout','room3','room4']
fresh={'room3','room4'}
rows={}
for name in names:
    r=trial.read(HERE/(name+'-results.json'))
    rows[name]={}
    for who,p in r['people'].items():
        a=p['base']
        b=p['candidate']
        criteria={
            'fresh_onset_gain_15pp':p['onset_gain_pp']>=15 if name in fresh else None,
            'fresh_long_70pc':b['long']['fraction']>=.70 if name in fresh else None,
            'fresh_other_at_most_0_5pc':b['other']['fraction']<=.005 if name in fresh else None,
            'no_wrong_whole_turn':not b['wrong_whole_turns'],
            'no_added_overlap':b['added_overlap_s']==0,
            'no_added_handoff':b['added_handoff_s']==0,
        }
        rows[name][who]=dict(criteria=criteria,pass_all=all(v for v in criteria.values() if v is not None),
                             first_second_gain_pp=p['onset_gain_pp'],long_solo_fraction=b['long']['fraction'],
                             inference_p95_ms=p['cpu_chunk_cost_ms']['95'])
result=dict(eligible_for_audition=all(r['pass_all'] for all_people in rows.values() for r in all_people.values()),
            protocol_sha256=trial.digest(HERE/'protocol.json'),results=rows)
trial.save(HERE/'decision.json',result)
print('eligible_for_audition',result['eligible_for_audition'])
