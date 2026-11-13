"""One new mechanism: prioritize original false-positive KEEP prefixes within the same fixed 500-step recipe."""
import math
import os
import resource
import time
import numpy as np
import torch
from torch.nn import functional as F
import experiment as e
OUT=e.HERE/'focused-replay'
def save(name,value):
    with (OUT/name).open('x') as f:e.json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    evidence=e.read(e.HERE/'native-prefix-verification.json');assert evidence['passed']
    for path,digest in evidence['sources'].items():assert e.sha(e.ROOT/path)==digest,path
    for path,digest in e.read(e.HERE/'old-replay.json')['sources'].items():assert e.sha(e.ROOT/path)==digest,path
    assert e.sha(e.ORIGINAL)==evidence['model_sha256']
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261110);rng=np.random.default_rng(20261110)
    head=e.model();original={k:v.detach().clone() for k,v in head.state_dict().items()}
    cache=e.Cache('meeting');labels=cache.labels(np.load(e.HERE/'cells20ms.npz')['action'])
    positive=np.flatnonzero((labels==1).any(axis=1));negative=np.flatnonzero((labels==0).any(axis=1))
    hard=np.array(e.read(OUT/'hard-negative-queries.json')['queries'],np.int64)
    old=np.load(e.HERE/'old-replay-features.npy',mmap_mode='r')
    old_labels=np.load(e.HERE/'old-replay-labels.npz')['labels'].reshape(len(old),-1)
    teacher=np.empty(old_labels.shape,np.float32)
    with torch.inference_mode():
        for start in range(0,len(old),16):
            logits=head(torch.from_numpy(np.array(old[start:start+16],copy=True)))['action'].reshape(-1,54*4,2)
            teacher[start:start+len(logits)]=(logits[...,1]-logits[...,0]).numpy()
    offset=math.log(e.THRESHOLD/(1-e.THRESHOLD))
    config={'steps':500,'seed':20261110,'optimizer':'AdamW','learning_rate':0.0001,'weight_decay':0.0001,
            'betas':[0.9,0.999],'epsilon':1e-8,'clip_norm':1.0,'cpu_threads':1,
            'new_batch':{'positive_query_draws':8,'negative_query_draws':4,'original_false_positive_query_draws':4,'replacement':True},
            'old_batch':8,'loss':'mean softplus(-(delta-logit(threshold))) over new positives + 2*mean softplus(delta-logit(threshold)) over new negatives + mean SmoothL1(delta, frozen old delta, beta=1) over old known cells',
            'unchanged_threshold':e.THRESHOLD,'trainable_parameters':143048,'frozen':'audio encoder, projector, pool',
            'new_context':'actual native prefix features, max30 positions, 28 real past positions; no future audio',
            'old_context':'437 old full-block known-label inputs for retention only, not counted as native prefix validation',
            'source_buffer_ms':100,'physical_added_p95_budget_ms':150,'Dev_training_used':False,
            'selection':'final checkpoint only; no threshold/seed/steps sweep or best-Dev selection',
            'stop':'nonfinite loss/gradient, clock/input mismatch, time>600s or RSS>3GiB; fail final gates -> stop this recipe',
            'meeting_gate':{'keep_prediction_seconds_max':1.47,'positive_prediction_coverage_min':0.95,'new_explicit_keep_hits':0},
            'regression_gate':'compare original and updated heads on identical native-prefix caches; retain all previously >=50%-covered reviewed targets and do not increase known KEEP prediction duration or add a hit to a previously unhit explicit KEEP interval',
            'sources':{str(p.relative_to(e.ROOT)):e.sha(p) for p in [e.ORIGINAL,e.HERE/'train_focused.py',OUT/'hard-negative-queries.json',e.HERE/'experiment.py',e.HERE/'native-prefix-verification.json',e.HERE/'old-replay.json',e.HERE/'label-audit.json']}}
    save('training-protocol.json',config)
    optimizer=torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],lr=config['learning_rate'],weight_decay=config['weight_decay'],foreach=False)
    save('training-started.json',{'pid':os.getpid(),'steps':500,'automatic_restart':False})
    head.train();started=time.monotonic();first_loss=None
    with (OUT/'training.jsonl').open('x',buffering=1) as log:
        for step in range(500):
            assert time.monotonic()-started<600
            assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<3*1024**3
            chosen=np.r_[rng.choice(positive,8),rng.choice(negative,4),rng.choice(hard,4)]
            x=cache.batch(chosen);truth=torch.from_numpy(labels[chosen])
            logits=head(x)['action'].reshape(len(chosen),-1,2)
            delta=logits[...,1]-logits[...,0]-offset
            loss_positive=F.softplus(-delta[truth==1]).mean()
            loss_negative=F.softplus(delta[truth==0]).mean()
            old_ids=rng.choice(len(old),8)
            old_output=head(torch.from_numpy(np.array(old[old_ids],copy=True)))['action'].reshape(8,-1,2)
            old_delta=old_output[...,1]-old_output[...,0]
            known=torch.from_numpy(old_labels[old_ids]!=-100)
            retention=F.smooth_l1_loss(old_delta[known],torch.from_numpy(teacher[old_ids])[known],beta=1.)
            loss=loss_positive+2*loss_negative+retention
            assert torch.isfinite(loss)
            if step==0:
                d=delta.detach().numpy();t=truth.numpy()
                independent=float(np.logaddexp(0,-d[t==1]).mean()+2*np.logaddexp(0,d[t==0]).mean())
                assert abs(float(loss.detach())-independent)<1e-5 and float(retention.detach())<1e-8
                first_loss=float(loss.detach())
            optimizer.zero_grad();loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([p for p in head.parameters() if p.requires_grad],1.)
            assert torch.isfinite(norm);optimizer.step()
            if step==0 or (step+1)%50==0:
                row={'step':step+1,'loss':float(loss.detach()),'positive':float(loss_positive.detach()),
                     'negative':float(loss_negative.detach()),'retention':float(retention.detach()),'seconds':time.monotonic()-started}
                log.write(e.json.dumps(row)+'\n');print(row,flush=True)
    head.eval()
    for name in ['pool.weight','pool.bias']:assert torch.equal(head.state_dict()[name],original[name])
    assert any(not torch.equal(v,original[k]) for k,v in head.state_dict().items())
    with (OUT/'model.npz').open('xb') as f:np.savez_compressed(f,**{k:v.detach().numpy() for k,v in head.state_dict().items()})
    score=e.meeting_score(cache,cache.evaluate(head));baseline=e.read(e.HERE/'native-baseline.json')
    passed=(score['known']['keep']['predicted_seconds']<=1.47 and score['known']['weaken']['coverage']>=.95 and
            set(score['explicit_keep_hit_ids'])<=set(baseline['explicit_keep_hit_ids']))
    save('meeting-fit-result.json',{'passed':passed,'score':score,'baseline':baseline,'independent_evaluation':False})
    save('training-result.json',{'completed':True,'steps':500,'model_sha256':e.sha(OUT/'model.npz'),
         'seconds':time.monotonic()-started,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         'first_loss_independently_checked':True,'first_loss':first_loss,'frozen_pool_unchanged':True,
         'meeting_gate_passed':passed,'product_changed':False})
    print('Meeting adaptation gate:',passed,score['known'],flush=True)


if __name__=='__main__':main()
