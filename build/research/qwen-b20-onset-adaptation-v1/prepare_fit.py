import math
import numpy as np
import torch
import common as c

def margins(head,features):
    output=np.empty((len(features),features.shape[2]*4),np.float32)
    with torch.inference_mode():
        for a in range(0,len(features),32):
            x=torch.from_numpy(np.array(features[a:a+32],copy=True))
            y=head(x)['action'].reshape(len(x),-1,2)
            output[a:a+len(x)]=(y[...,1]-y[...,0]).numpy()
    return output

def main():
    torch.set_num_threads(1);head=c.engine.model(c.INITIAL)
    cache=c.engine.Cache(c.OUT/'native/b20')
    assert cache.width==30
    reference=np.loadtxt(c.RESEARCH/'data/phase-15595/queries.csv',delimiter=',',ndmin=2)
    assert np.array_equal(cache.rows[:,[1,5,2]],reference[:,:3])
    np.testing.assert_allclose(cache.rows[:,9:],reference[:,3:],atol=1e-5,rtol=0)
    actual=cache.evaluate(head);native=cache.rows[:,9:].reshape(-1,3,2)
    error=float(np.max(np.abs(actual-native)));assert error<1e-3
    assert np.array_equal(c.accepted(cache,actual),c.accepted(cache,native))
    source=c.read(c.NEW/'manifests/boundary-priority-v1.json')
    assert source['source_audio_sha256']=='4b9a37323082e35c9fa2b32208994fffa2083f8af053830f3148c79f12f56b5f'
    shift=c.new_clock();n=len(np.fromfile(cache.path/'analysis16.f32',dtype='<f4'))//320
    cells=np.full(n,-100,np.int64);independent=cells.copy();groups={}
    for r in source['supervision']['ranges']:
        if r['label']!='weaken':continue
        for k in range(n):
            if r['start']<=k*960+shift and (k+1)*960+shift<=r['end']:cells[k]=1
        lo=max(0,-((shift-r['start'])//960));hi=min(n,(r['end']-shift)//960)
        independent[lo:hi]=1
    assert np.array_equal(cells,independent) and (cells==1).any() and not (cells==0).any()
    labels=cache.labels(cells)
    native_delta=np.full(labels.shape,np.nan,np.float32)
    for row in cache.rows:native_delta[int(row[0]),row[6:9].astype(int)]=row[10::2]-row[9::2]
    assert np.isfinite(native_delta[labels==1]).all()
    threshold_margin=math.log(c.THRESHOLD/(1-c.THRESHOLD))
    for target in c.targets():
        target_cells=np.full(n,-100,np.int64)
        within=(np.arange(n)*960+shift>=target['start']+960)&((np.arange(n)+1)*960+shift<=target['end']-960)
        target_cells[within]=1;known=cache.labels(target_cells)==1
        groups[target['id']]=np.flatnonzero(known.any(axis=1))
        groups[target['id']+'-hard']=np.flatnonzero((known&(native_delta<threshold_margin)).any(axis=1))
        assert len(groups[target['id']])
    # Never label unknown background. Only the current head supplies soft retention targets there.
    new_anchor=native_delta.copy();new_anchor[labels!=-100]=np.nan
    new_anchor[cache.meta[:,1]*3+shift<6*48000]=np.nan
    available=np.flatnonzero(np.isfinite(new_anchor).any(axis=1))
    new_anchor_ids=available[::10]
    old_inputs=c.read(c.PRIOR/'inputs.json');prior=old_inputs['prior_supervised_inputs']
    for key in ('features','labels'):assert c.sha(prior[key])==prior[key+'_sha256']
    old_x=np.load(prior['features'],mmap_mode='r')
    with np.load(prior['labels']) as data:old_y=data['labels'];domains=data['domains']
    old_delta=margins(head,old_x);pools={}
    for domain,num in (('old',0),('meeting',1)):
        for kind,action in (('positive',1),('negative',0)):
            known=old_y==action;wrong=old_delta<threshold_margin if action else old_delta>=threshold_margin
            pools[domain+'_'+kind]=np.flatnonzero((domains==num)&known.any(axis=1))
            pools[domain+'_hard_'+kind]=np.flatnonzero((domains==num)&(known&wrong).any(axis=1))
    files=old_inputs['new_files']
    for row in files.values():assert c.sha(row['path'])==row['sha256']
    anchor_x=np.load(files['anchor-features.npy']['path'],mmap_mode='r')
    prior_anchor=np.load(files['anchor-targets.npy']['path'],mmap_mode='r')
    anchor_y=margins(head,anchor_x);anchor_y[~np.isfinite(prior_anchor)]=np.nan
    np.save(c.OUT/'old-anchor-targets.npy',anchor_y)
    np.savez_compressed(c.OUT/'old-labels-pools.npz',labels=old_y,**pools)
    np.savez_compressed(c.OUT/'new-labels-pools.npz',labels=labels,cells=cells,anchor=new_anchor,anchor_ids=new_anchor_ids,**groups)
    np.savez_compressed(c.HERE/'baseline-b20-logits.npz',logits=native)
    inputs={'passed':True,'source_clock_shift':shift,'native_queries':len(cache.rows),'native_calls':len(cache.calls),
        'native_torch_max_logit_error':error,'commands_identical':True,'independent_label_projection_exact':True,
        'new_positive_cells':int((cells==1).sum()),'new_negative_cells':0,'new_group_sizes':{k:len(v) for k,v in groups.items()},
        'old_pool_sizes':{k:len(v) for k,v in pools.items()},'new_unknown_anchor_calls':len(new_anchor_ids),
        'old_features':prior['features'],'old_labels_pools':str(c.OUT/'old-labels-pools.npz'),
        'old_anchor_features':files['anchor-features.npy']['path'],'old_anchor_targets':str(c.OUT/'old-anchor-targets.npy'),
        'zero_features':files['zero-features.npy']['path'],'zero_labels':files['zero-labels.npy']['path'],
        'new_labels_pools':str(c.OUT/'new-labels-pools.npz'),'new_cache':str(cache.path),
        'unknowns_added_as_truth':False,'Dev_fitting':False,'old_train_contexts':281,'old_meeting_seconds':97.3}
    paths=[inputs[k] for k in ('old_features','old_labels_pools','old_anchor_features','old_anchor_targets','zero_features','zero_labels','new_labels_pools')]
    paths.extend([cache.path/'queries.csv',cache.path/'features.f32',cache.path/'analysis16.f32',c.INITIAL,c.NEW/'manifests/boundary-priority-v1.json',c.VIEW/'manifest.json'])
    inputs['sha256']={str(p):c.sha(p) for p in paths};c.save('inputs.json',inputs)
    config={'steps':2000,'seed':20261112,'learning_rate':1e-4,'weight_decay':1e-4,'clip_norm':1.0,
        'initial_head_sha256':c.sha(c.INITIAL),'threshold':c.THRESHOLD,'source_buffer_ms':100,
        'deployed_action_heads':1,'trainable_parameters':143048,'confirmation':'strict-entry-adjacent-pair-v1','mute_edges_ms':3,
        'new_onset_improvement_ms_min':100,'new_first_6db_coverage_min':.90,'new_boundary_extra_ms_max':20,
        'steps_selection':'Final only; stop on gate failure, no scan or automatic restart',
        'sources':{str(p.relative_to(c.ROOT)):c.sha(p) for p in [c.HERE/n for n in ('PLAN.md','common.py','prepare_fit.py','train.py','evaluate.py','inputs.json')]}}
    c.save('training-protocol.json',config)
    print({k:v for k,v in inputs.items() if k in ('passed','native_queries','native_calls','native_torch_max_logit_error','new_positive_cells','new_group_sizes','old_pool_sizes')},flush=True)

if __name__=='__main__':main()
