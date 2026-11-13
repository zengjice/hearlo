import argparse
import numpy as np
import torch
import common as c

def contexts(head,stage):
    if stage=='train':
        rows=[(str(r['id']),r['job'],r['samples16']*3,r['cache'],c.PRIOR/f"train-logits/{r['id']}.npz") for r in c.read(c.base.VIEW/'manifest.json')['train']]
    else:
        dataset=c.ROOT/'datasets/2026-11-10-v1'
        rows=[(str(r['id']),r['source_context'],len(np.load(dataset/r['input']['file'])['quantized_PCM'])*3,
               c.HERE.parent/f"meeting-primary-adaptation-v1/native/dev-{r['id']}",c.PRIOR/f"post-listening-dev-logits/{r['id']}.npz")
              for r in c.read(dataset/'manifests/qwen-exposed-dev.json')['contexts']]
    out=c.HERE/(stage+'-logits');out.mkdir(exist_ok=False);result=[];lost=[]
    for key,job,n,path,file in rows:
        cache=c.engine.Cache(path);old=np.load(file)['logits'];new=cache.evaluate(head)
        np.savez_compressed(out/(key+'.npz'),logits=new)
        a=c.prediction(cache,old,n);b=c.prediction(cache,new,n)
        before=c.base.base.mask_stats(job,a);after=c.base.base.mask_stats(job,b)
        keep=np.zeros(n,bool);protected=keep.copy()
        for lo,hi,label in job.get('source_safe_spans',[]):
            if label==0:keep[lo*3:hi*3]=True
        for t in job.get('intervals',[]):
            if t['default_action']==0:
                lo,hi=t['selected_samples'];protected[lo*3:hi*3]=True
        missing=[x['id'] for x,y in zip(before['targets'],after['targets'],strict=True) if x['covered_half'] and not y['covered_half']]
        lost.extend([{'context':key,'target':value} for value in missing])
        result.append({'id':key,'before':before,'after':after,'new_keep_samples':int((keep&b&~a).sum()),
                       'new_protected_samples':int((protected&b&~a).sum()),'zero_commands':int(c.accepted(cache,new).sum()) if job.get('synthetic_zero') else 0})
    keep=sum(r['new_keep_samples'] for r in result);protected=sum(r['new_protected_samples'] for r in result);zeros=sum(r['zero_commands'] for r in result)
    return {'passed':not lost and keep==protected==zeros==0,'contexts':len(result),'new_keep_samples':keep,'new_protected_samples':protected,
            'before_half':sum(t['covered_half'] for r in result for t in r['before']['targets']),
            'after_half':sum(t['covered_half'] for r in result for t in r['after']['targets']),'lost_targets':lost,'zero_commands':zeros,'rows':result}

def phases(head,rows,heldout=False):
    config=c.read(c.HERE/'training-protocol.json')['gates'];results=[]
    for name,cache,shift in rows:
        old=np.load(c.HERE/(name+'-baseline-logits.npz'))['logits'] if not heldout else cache.rows[:,9:].reshape(-1,3,2)
        new=cache.evaluate(head);np.savez_compressed(c.HERE/(name+'-logits.npz'),logits=new)
        a=c.prediction(cache,old,5561280,shift);b=c.prediction(cache,new,5561280,shift);targets=[]
        for i,t in enumerate(c.targets()):
            lo,hi=t['start'],t['end'];before=float(a[lo+960:hi-960].mean());after=float(b[lo+960:hi-960].mean())
            extra=int((b[lo-9600:lo]&~a[lo-9600:lo]).sum()+(b[hi:hi+9600]&~a[hi:hi+9600]).sum())/48
            minimum=config['heldout_half_second_core_min'][i] if heldout else config['p0_core_coverage_min'][i] if name=='p0' else before
            passed=after+1e-12>=max(before,minimum) and extra<=config['new_outside_200ms_per_target_max_ms']
            targets.append({'id':t['id'],'before_core_prediction':before,'after_core_prediction':after,'new_outside_boundary_ms':extra,'passed':passed})
        results.append({'phase':name,'commands_before':int(c.accepted(cache,old).sum()),'commands_after':int(c.accepted(cache,new).sum()),'targets':targets,'passed':all(t['passed'] for t in targets)})
    return {'passed':all(r['passed'] for r in results),'rows':results}

def old_meeting(head):
    cache=c.engine.Cache(c.HERE.parent/'meeting-primary-adaptation-v1/native/meeting');old=np.load(c.PRIOR/'train-logits/meeting.npz')['logits'];new=cache.evaluate(head)
    np.savez_compressed(c.HERE/'train-logits/meeting.npz',logits=new)
    source=c.read(c.ROOT/'datasets/2026-11-10-v1/manifests/meeting-ec32e540.json')['source_supervision'];n=max(r['end'] for r in source)
    a=c.prediction(cache,old,n);b=c.prediction(cache,new,n);keep=0;rows=[]
    for r in source:
        if r['label']=='keep':keep+=int((b[r['start']:r['end']]&~a[r['start']:r['end']]).sum())
    for part in c.read(c.HERE.parent/'meeting-primary-adaptation-v1/review-snapshot.json')['saved'].values():
        for t in part['annotations']:
            if t['label']=='weaken':rows.append({'id':t['id'],'before':float(a[t['start']:t['end']].mean()),'after':float(b[t['start']:t['end']].mean())})
    lost=[r for r in rows if r['before']>=.5 and r['after']<.5]
    return {'passed':keep==0 and not lost,'new_keep_samples':keep,'lost_targets':lost,'before_half':sum(r['before']>=.5 for r in rows),'after_half':sum(r['after']>=.5 for r in rows),'targets':rows}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['train','dev','heldout']);args=parser.parse_args()
    torch.set_num_threads(1);head=c.engine.model(c.HERE/'model.npz')
    assert c.read(c.HERE/'training-result.json')['model_sha256']==c.sha(c.HERE/'model.npz')
    if args.stage=='train':
        new=phases(head,c.phase_rows());old=contexts(head,'train');meeting=old_meeting(head)
        cache=c.engine.Cache('/Volumes/Inbox/Hearlo/experiments/qwen-single-head-anchored-v1/native/zero10')
        zero=int(c.accepted(cache,cache.evaluate(head)).sum())
        report={'passed':new['passed'] and old['passed'] and meeting['passed'] and zero==0,'phases':new,'old_train':old,'old_meeting':meeting,'zero_commands':zero}
    else:
        assert c.read(c.HERE/'train-evaluation.json')['passed'],'Stop after failed Train gates'
        if args.stage=='dev':report=contexts(head,'dev')
        else:report=phases(head,[('p05',c.phase_cache('p05'),24000-96)],heldout=True)
    report.update(model_sha256=c.sha(c.HERE/'model.npz'),independent_blind_evaluation=False,quality_accepted=False)
    c.save(args.stage+'-evaluation.json',report)
    if args.stage=='train':print({'passed':report['passed'],'phases':new,'old_train':{k:v for k,v in old.items() if k!='rows'},'meeting':meeting,'zero':zero},flush=True)
    else:print({k:v for k,v in report.items() if k!='rows'} if args.stage=='dev' else report,flush=True)

if __name__=='__main__':main()
