"""Frozen old-head entry; either frozen head may sustain an already adjacent interval."""
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PHASE=HERE.parent/'qwen-phase-continuity-v1'
sys.path.insert(0,str(PHASE))
import common as c

def accepted(cache,old,new):
    old=c.probabilities(old);new=c.probabilities(new)
    result=[];last=None
    for cell,a,b in zip(cache.rows[:,5].astype(int),old,new,strict=True):
        adjacent=last is not None and cell-2<=last
        hit=min(a)>=c.THRESHOLD or (adjacent and (min(a[:2])>=c.THRESHOLD or min(b[:2])>=c.THRESHOLD))
        result.append(hit)
        if hit:last=cell
    return np.array(result)

def mask(cache,old,new,n,shift=-96):
    result=np.zeros(n,bool)
    for cell in cache.rows[accepted(cache,old,new),5].astype(int):
        a,b=max(0,(cell-2)*960+shift),min(n,cell*960+shift)
        if b>a:result[a:b]=True
    return result

def main():
    assert not c.read(PHASE/'dev-evaluation.json')['passed']
    protocol={'initial_head_sha256':c.sha(c.INITIAL),'continuation_head_sha256':c.sha(PHASE/'model.npz'),
        'rule':'Old strict three-cell entry; on an adjacent accepted interval, either old pair or adapted pair may continue. A real gap requires old strict entry again.',
        'deployed_heads':2,'shared_encoder':1,'new_training':False,'threshold':c.THRESHOLD,
        'posthoc_architecture_after_single_head_failure':True,'Dev_is_independent':False,
        'audition_gate':'Retain all baseline half-covered targets, no added known KEEP/protected contact in 281 Train/old meeting/fixed Dev, no synthetic zero; p0 core minima 95/99/90%, p0 extra boundary at most20ms. Full original gate and other-origin boundary failures stay reported; this is a limited local audition, not product acceptance.',
        'single_candidate_no_threshold_scan':True,'product_modified':False}
    with (HERE/'protocol.json').open('x') as f:json.dump(protocol,f,indent=2);f.write('\n')
    records=[];lost=[]
    entries=[]
    for r in c.read(c.base.VIEW/'manifest.json')['train']:
        entries.append(('train',str(r['id']),r['job'],r['samples16']*3,r['cache'],c.PRIOR/f"train-logits/{r['id']}.npz",PHASE/f"train-logits/{r['id']}.npz"))
    dataset=ROOT/'datasets/2026-11-10-v1'
    for r in c.read(dataset/'manifests/qwen-exposed-dev.json')['contexts']:
        entries.append(('dev',str(r['id']),r['source_context'],len(np.load(dataset/r['input']['file'])['quantized_PCM'])*3,
            HERE.parent/f"meeting-primary-adaptation-v1/native/dev-{r['id']}",c.PRIOR/f"post-listening-dev-logits/{r['id']}.npz",PHASE/f"dev-logits/{r['id']}.npz"))
    for stage,key,job,n,path,a_file,b_file in entries:
        cache=c.engine.Cache(path);old=np.load(a_file)['logits'];new=np.load(b_file)['logits']
        a=c.prediction(cache,old,n);b=mask(cache,old,new,n);assert np.all(b[a])
        before=c.base.base.mask_stats(job,a);after=c.base.base.mask_stats(job,b)
        keep=np.zeros(n,bool);protected=keep.copy()
        for lo,hi,label in job.get('source_safe_spans',[]):
            if label==0:keep[lo*3:hi*3]=True
        for t in job.get('intervals',[]):
            if t['default_action']==0:
                lo,hi=t['selected_samples'];protected[lo*3:hi*3]=True
        missing=[x['id'] for x,y in zip(before['targets'],after['targets'],strict=True) if x['covered_half'] and not y['covered_half']]
        lost.extend(missing)
        records.append({'stage':stage,'id':key,'new_keep_samples':int((keep&b&~a).sum()),'new_protected_samples':int((protected&b&~a).sum()),
            'before_half':sum(t['covered_half'] for t in before['targets']),'after_half':sum(t['covered_half'] for t in after['targets']),
            'zero_commands':int(accepted(cache,old,new).sum()) if job.get('synthetic_zero') else 0})
    cache=c.engine.Cache(HERE.parent/'meeting-primary-adaptation-v1/native/meeting')
    old=np.load(c.PRIOR/'train-logits/meeting.npz')['logits'];new=np.load(PHASE/'train-logits/meeting.npz')['logits']
    source=c.read(dataset/'manifests/meeting-ec32e540.json')['source_supervision'];n=max(r['end'] for r in source)
    a=c.prediction(cache,old,n);b=mask(cache,old,new,n);assert np.all(b[a])
    meeting_keep=sum(int((b[r['start']:r['end']]&~a[r['start']:r['end']]).sum()) for r in source if r['label']=='keep')
    phases=[]
    for name,cache,shift in [*c.phase_rows(),('p05',c.phase_cache('p05'),23904)]:
        old=np.load(PHASE/(name+'-baseline-logits.npz'))['logits'] if name!='p05' else cache.rows[:,9:].reshape(-1,3,2)
        new=np.load(PHASE/(name+'-logits.npz'))['logits'];a=c.prediction(cache,old,5561280,shift);b=mask(cache,old,new,5561280,shift)
        assert np.all(b[a]);rows=[]
        for t in c.targets():
            lo,hi=t['start'],t['end'];extra=int((b[lo-9600:lo]&~a[lo-9600:lo]).sum()+(b[hi:hi+9600]&~a[hi:hi+9600]).sum())/48
            rows.append({'id':t['id'],'before_core':float(a[lo+960:hi-960].mean()),'after_core':float(b[lo+960:hi-960].mean()),'extra_boundary_ms':extra})
        phases.append({'phase':name,'commands':int(accepted(cache,old,new).sum()),'targets':rows})
    p0=next(r for r in phases if r['phase']=='p0')
    keep=sum(r['new_keep_samples'] for r in records);protected=sum(r['new_protected_samples'] for r in records);zero=sum(r['zero_commands'] for r in records)
    passed=not lost and keep==protected==meeting_keep==zero==0 and all(r['after_core']>=minimum and r['extra_boundary_ms']<=20 for r,minimum in zip(p0['targets'],[.95,.99,.90],strict=True))
    report={'limited_audition_gate_passed':passed,'new_keep_samples':keep,'new_protected_samples':protected,'meeting_new_keep_samples':meeting_keep,
        'lost_targets':lost,'zero_commands':zero,'phases':phases,'contexts':records,'quality_accepted':False,
        'full_single_head_gates_passed':False,'posthoc_architecture':True,'unseen_phase_boundary_gate_passed':all(r['extra_boundary_ms']<=20 for r in phases[-1]['targets'])}
    (HERE/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='contexts'},indent=2),flush=True)

if __name__=='__main__':main()
