import math
import numpy as np
import torch
import common as c

def margins(head,features):
    result=np.empty((len(features),features.shape[2]*4),np.float32)
    with torch.inference_mode():
        for start in range(0,len(features),32):
            x=torch.from_numpy(np.array(features[start:start+32],copy=True))
            y=head(x)['action'].reshape(len(x),-1,2)
            result[start:start+len(x)]=(y[...,1]-y[...,0]).numpy()
    return result

def main():
    assert c.read(c.HERE/'capture-completed.json')['completed']
    torch.set_num_threads(1);head=c.engine.model(c.INITIAL)
    offset=math.log(c.THRESHOLD/(1-c.THRESHOLD));phases=[];baselines=[]
    supervision=c.read(c.base.NEW/'manifests/boundary-priority-v1.json')['supervision']['ranges']
    for name,cache,shift in c.phase_rows():
        logits=cache.evaluate(head);native=cache.rows[:,9:].reshape(-1,3,2)
        if name!='original':
            assert np.abs(logits-native).max()<1e-3
            assert np.array_equal(c.accepted(cache,logits),c.accepted(cache,native))
        if name=='p0':
            spans=[(int((r[5]-2)*960-96),int(r[5]*960-96)) for r in cache.rows[c.accepted(cache,logits)]]
            expected=[(r['source_start'],r['source_end']) for r in c.read(c.HERE.parent/'qwen-render-deadline-v1/data/native-replay/inference.json')['playback_decisions']]
            assert spans==expected
        n=len(np.fromfile(cache.path/'analysis16.f32',dtype='<f4'))//320
        cells=np.full(n,-100,np.int64);starts=np.arange(n)*960+shift;ends=starts+960
        for r in supervision:
            if r['label']=='weaken':cells[(starts>=r['start'])&(ends<=r['end'])]=1
        independent=np.full(n,-100,np.int64)
        for r in supervision:
            if r['label']=='weaken':
                lo=max(0,-((shift-r['start'])//960));hi=min(n,(r['end']-shift)//960)
                independent[lo:hi]=1
        assert np.array_equal(cells,independent)
        labels=cache.labels(cells);delta=np.full(labels.shape,np.nan,np.float32)
        for row,logit in zip(cache.rows,logits,strict=True):delta[int(row[0]),row[6:9].astype(int)]=logit[:,1]-logit[:,0]
        assert np.isfinite(delta[labels==1]).all() and not (labels==0).any()
        groups={};boundary_cells=np.full(n,-100,np.int64)
        for t in c.targets():
            known_cells=np.full(n,-100,np.int64)
            known_cells[(starts>=t['start']+960)&(ends<=t['end']-960)]=1
            known=cache.labels(known_cells)==1
            groups[t['id']]=np.flatnonzero(known.any(axis=1))
            groups[t['id']+'-hard']=np.flatnonzero((known&(delta<offset)).any(axis=1))
            # Preserve existing soft scores immediately outside reviewed ranges;
            # do not turn these unreviewed boundary neighborhoods into negatives.
            near=((ends>t['start']-9600)&(starts<t['start']))|((ends>t['end'])&(starts<t['end']+9600))
            boundary_cells[near&(cells==-100)]=1
        anchor=delta.copy();anchor[labels!=-100]=np.nan
        anchor[cache.meta[:,1]<6*16000]=np.nan
        anchor_ids=np.flatnonzero(np.isfinite(anchor).any(axis=1))[::10]
        boundary=anchor.copy();boundary[cache.labels(boundary_cells)!=1]=np.nan
        boundary_ids=np.flatnonzero(np.isfinite(boundary).any(axis=1))
        assert len(anchor_ids) and len(boundary_ids)
        file=c.OUT/(name+'-labels.npz')
        np.savez_compressed(file,labels=labels,cells=cells,anchor=anchor,anchor_ids=anchor_ids,boundary=boundary,boundary_ids=boundary_ids,**groups)
        np.savez_compressed(c.HERE/(name+'-baseline-logits.npz'),logits=logits)
        mask=c.prediction(cache,logits,5561280,shift=shift)
        rows=[]
        for t in c.targets():
            a,b=t['start']+960,t['end']-960
            rows.append({'id':t['id'],'predicted_core_coverage':float(mask[a:b].mean()),'below_threshold_positive_queries':len(groups[t['id']+'-hard'])})
        baselines.append({'phase':name,'shift':shift,'commands':int(c.accepted(cache,logits).sum()),'targets':rows})
        phases.append({'name':name,'cache':str(cache.path),'shift':shift,'labels':str(file),'positive_cells':int((cells==1).sum()),
                       'query_sha256':c.sha(cache.path/'queries.csv'),'features_sha256':c.sha(cache.path/'features.f32'),'labels_sha256':c.sha(file)})
    old_inputs=c.read(c.PRIOR/'inputs.json')
    old_x=np.load(old_inputs['old_features'],mmap_mode='r')
    with np.load(old_inputs['old_labels_pools']) as z:old={k:z[k] for k in z.files}
    prior_inputs=c.read(c.base.PRIOR/'inputs.json')
    with np.load(prior_inputs['prior_supervised_inputs']['labels']) as z:domains=z['domains']
    old_delta=margins(head,old_x);pools={};old_y=old['labels']
    for domain,num in [('old',0),('meeting',1)]:
        for kind,action in [('positive',1),('negative',0)]:
            known=old_y==action;wrong=old_delta<offset if action else old_delta>=offset
            pools[domain+'_'+kind]=np.flatnonzero((domains==num)&known.any(axis=1))
            pools[domain+'_hard_'+kind]=np.flatnonzero((domains==num)&(known&wrong).any(axis=1))
    np.savez_compressed(c.OUT/'old-labels.npz',labels=old_y,**pools)
    anchor_x=np.load(old_inputs['old_anchor_features'],mmap_mode='r')
    anchor=margins(head,anchor_x);anchor[~np.isfinite(np.load(old_inputs['old_anchor_targets']))]=np.nan
    np.save(c.OUT/'old-anchor-targets.npy',anchor)
    inputs={k:old_inputs[k] for k in ['old_features','old_anchor_features','zero_features','zero_labels']}
    inputs.update(old_labels_pools=str(c.OUT/'old-labels.npz'),old_anchor_targets=str(c.OUT/'old-anchor-targets.npy'),phases=phases,
                  initial_sha256=c.sha(c.INITIAL),Dev_fitting=False,unknowns_are_labels=False)
    inputs['sha256']={inputs[k]:c.sha(c.Path(inputs[k])) for k in ['old_features','old_anchor_features','old_labels_pools','old_anchor_targets','zero_features','zero_labels']}
    c.save('inputs.json',inputs);c.save('baseline.json',{'rows':baselines,'p0_matches_actual_419_intervals':True})
    config={'steps':2000,'seed':20261113,'learning_rate':5e-5,'weight_decay':1e-4,'clip_norm':1.0,
        'initial_head_sha256':c.sha(c.INITIAL),'threshold':c.THRESHOLD,'deployed_action_heads':1,'trainable_parameters':143048,
        'new_phase_target_sampling':'2 uniform + 2 difficult per target per phase; three phases, three targets',
        'unknown_boundary_constraint':'MSE to frozen current log-odds only on unlabeled +/-200ms boundary neighborhoods; no invented negative labels',
        'source_buffer_ms':100,'render_defer_ms':10,'max_seconds':600,'max_rss_bytes':3*1024**3,
        'gates':{'p0_core_coverage_min':[.95,.99,.90],'no_phase_target_regression':True,'new_outside_200ms_per_target_max_ms':20,
                 'old_targets_retained':True,'new_known_keep_or_protected_samples':0,'synthetic_zero_commands':0,
                 'heldout_half_second_core_min':[.90,.95,.85],'native_third_full_6db_min':.85},
        'selection':'One final checkpoint only; stop on gate failure, no hyperparameter/threshold scan or automatic restart',
        'sources':{str(p.relative_to(c.ROOT)):c.sha(p) for p in [c.HERE/n for n in ['common.py','prepare_fit.py','train.py','evaluate.py','inputs.json']]}}
    c.save('training-protocol.json',config)
    print(c.read(c.HERE/'baseline.json'),flush=True)

if __name__=='__main__':main()
