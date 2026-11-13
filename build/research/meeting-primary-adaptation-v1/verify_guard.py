"""A fixed old-head guard permits removal of actions, never newly added actions."""
import numpy as np
import torch
import experiment as e
from regression import metrics


def guarded(old,new):
    a=old[...,1]-old[...,0];b=new[...,1]-new[...,0]
    return np.stack([np.zeros_like(a),np.minimum(a,b)],axis=-1)


def main():
    torch.set_num_threads(1)
    folder=e.HERE/'guarded';folder.mkdir(exist_ok=False)
    e.save('guarded/protocol.json',{'mechanism':'Per-cell minimum of original and adapted log-odds, same fixed threshold and same prefix; both heads share one audio encoder. Export as one ONNX action graph.',
         'reason':'Adapted-only head reduced same-meeting KEEP but added 160ms known KEEP in 50-context exposed regression; stop direct replacement.',
         'training_updates':0,'new_encoder_calls':0,'new_threshold_selections':0,
         'model_sha256':e.sha(e.HERE/'focused-replay/model.npz'),'original_sha256':e.sha(e.ORIGINAL),
         'gate':'Same meeting <=1.470s KEEP, >=95% target coverage, no new KEEP hits; old targets previously >=half must remain so, and KEEP cannot increase.',
         'limitation':'May retain misses or remove useful old actions; cannot establish new-meeting quality. Measure extra CPU-head time in complete native path.'})
    rows=e.read(e.HERE/'dev-sources.json')['rows'];results=[];lost=[];new_keep=[];before_keep=after_keep=0
    for key,row in rows.items():
        cache=e.Cache(key);old=cache.rows[:,9:].reshape(-1,3,2)
        with np.load(cache.path/'focused-logits.npz') as z:new=z['logits']
        result=guarded(old,new);count=row['job']['samples']*3
        before=e.prediction(cache,old,count);after=e.prediction(cache,result,count)
        assert not np.any(after&~before)
        baseline=metrics(row['job'],before);updated=metrics(row['job'],after)
        before_keep+=baseline['keep_predicted_samples'];after_keep+=updated['keep_predicted_samples']
        for a,b in zip(baseline['targets'],updated['targets']):
            if a['covered_half'] and not b['covered_half']:lost.append({'context':key,**b,'before':a['fraction']})
        for a,b in zip(baseline['protected'],updated['protected']):
            if a['predicted_samples']==0 and b['predicted_samples']>0:new_keep.append({'context':key,**b})
        results.append({'context':key,'before':baseline,'after':updated,'predictions_subset_of_baseline':True})
    cache=e.Cache('meeting');old=cache.rows[:,9:].reshape(-1,3,2)
    head=e.model(e.HERE/'focused-replay/model.npz');result=guarded(old,cache.evaluate(head))
    meeting=e.meeting_score(cache,result);baseline=e.read(e.HERE/'native-baseline.json')
    meeting_pass=(meeting['known']['keep']['predicted_seconds']<=1.47 and meeting['known']['weaken']['coverage']>=.95 and set(meeting['explicit_keep_hit_ids'])<=set(baseline['explicit_keep_hit_ids']))
    regression_pass=not lost and not new_keep and after_keep<=before_keep
    np.savez_compressed(folder/'meeting-logits.npz',logits=result)
    e.save('guarded/result.json',{'passed':meeting_pass and regression_pass,'meeting_passed':meeting_pass,'regression_passed':regression_pass,
         'meeting':meeting,'baseline_keep_prediction_ms':before_keep/48,'updated_keep_prediction_ms':after_keep/48,
         'baseline_targets_covered_half':sum(t['covered_half'] for r in results for t in r['before']['targets']),
         'updated_targets_covered_half':sum(t['covered_half'] for r in results for t in r['after']['targets']),
         'lost_targets':lost,'new_keep_hits':new_keep,'rows':results,'independent_quality_accepted':False})
    print('Guard result',meeting_pass,regression_pass,meeting['known'],'old KEEP ms',before_keep/48,after_keep/48,'lost',lost,flush=True)


if __name__=='__main__':main()
