"""Compare both heads once on the same 50 exposed native-prefix streams."""
import numpy as np
import torch
import experiment as e


def metrics(job,mask):
    keep=np.zeros(len(mask),bool)
    for a,b,label in job.get('source_safe_spans',[]):
        if label==0:keep[3*a:3*b]=True
    targets=[];protected=[]
    for row in job.get('intervals',[]):
        a,b=row['selected_samples'];fraction=float(mask[3*a:3*b].mean())
        if row['default_action']==1:targets.append({'id':row['candidate_id'],'fraction':fraction,'covered_half':fraction>=.5})
        elif row['default_action']==0:protected.append({'id':row['candidate_id'],'predicted_samples':int(mask[3*a:3*b].sum())})
    return {'keep_predicted_samples':int((keep&mask).sum()),'targets':targets,'protected':protected}


def main(model_path=None,output_file='dev-regression.json',logits_file='updated-logits.npz'):
    torch.set_num_threads(1)
    model_path=model_path or e.HERE/'model.npz'
    head=e.model(model_path);rows=e.read(e.HERE/'dev-sources.json')['rows']
    results=[];lost=[];new_keep=[];before_keep=after_keep=0;delta_max=0.
    for key,row in rows.items():
        cache=e.Cache(key);old=cache.rows[:,9:].reshape(-1,3,2)
        new=cache.evaluate(head)
        np.savez_compressed(e.HERE/'native'/key/logits_file,logits=new)
        count=row['job']['samples']*3
        baseline=metrics(row['job'],e.prediction(cache,old,count));updated=metrics(row['job'],e.prediction(cache,new,count))
        before_keep+=baseline['keep_predicted_samples'];after_keep+=updated['keep_predicted_samples']
        for a,b in zip(baseline['targets'],updated['targets']):
            assert a['id']==b['id']
            if a['covered_half'] and not b['covered_half']:lost.append({'context':key,**b,'before':a['fraction']})
        for a,b in zip(baseline['protected'],updated['protected']):
            assert a['id']==b['id']
            if a['predicted_samples']==0 and b['predicted_samples']>0:new_keep.append({'context':key,**b})
        results.append({'context':key,'before':baseline,'after':updated,
                        'native_capture_sha256':e.sha(cache.path/'queries.csv')})
        print(key,'keep',baseline['keep_predicted_samples'],'->',updated['keep_predicted_samples'],flush=True)
    passed=not lost and not new_keep and after_keep<=before_keep
    e.save(output_file,{'passed':passed,'contexts':len(results),
        'baseline_targets_covered_half':sum(t['covered_half'] for r in results for t in r['before']['targets']),
        'updated_targets_covered_half':sum(t['covered_half'] for r in results for t in r['after']['targets']),
        'baseline_keep_prediction_ms':before_keep/48,'updated_keep_prediction_ms':after_keep/48,
        'lost_targets':lost,'new_keep_hits':new_keep,'rows':results,
        'scope':'Prediction-only regression on previously exposed Dev; not independent generalization or real-time attenuation measurement.',
        'used_for_training':False,'threshold_changed':False,'model_sha256':e.sha(model_path)})
    print('Regression passed:',passed,'lost targets',len(lost),'new KEEP hits',len(new_keep),'KEEP ms',before_keep/48,'->',after_keep/48,flush=True)


if __name__=='__main__':main()
