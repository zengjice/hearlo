import math
import os
import resource
import time
import numpy as np
import torch
from torch.nn import functional as F
import common as c

def main():
    config=c.read(c.HERE/'training-protocol.json');inputs=c.read(c.HERE/'inputs.json')
    assert c.sha(c.INITIAL)==config['initial_head_sha256']==inputs['initial_sha256']
    for p,digest in config['sources'].items():assert c.sha(c.ROOT/p)==digest,p
    for p,digest in inputs['sha256'].items():assert c.sha(c.Path(p))==digest,p
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed']);rng=np.random.default_rng(config['seed'])
    head=c.engine.model(c.INITIAL);original={k:v.detach().clone() for k,v in head.state_dict().items()}
    parameters=[p for p in head.parameters() if p.requires_grad];assert sum(p.numel() for p in parameters)==143048
    old_x=np.load(inputs['old_features'],mmap_mode='r')
    with np.load(inputs['old_labels_pools']) as z:old={k:z[k] for k in z.files}
    anchor_x=np.load(inputs['old_anchor_features'],mmap_mode='r');anchor_y=np.load(inputs['old_anchor_targets'],mmap_mode='r')
    zero_x=np.load(inputs['zero_features'],mmap_mode='r');zero_y=np.load(inputs['zero_labels'],mmap_mode='r')
    phases=[]
    for p in inputs['phases']:
        cache=c.engine.Cache(p['cache'])
        assert c.sha(cache.path/'features.f32')==p['features_sha256'] and c.sha(c.Path(p['labels']))==p['labels_sha256']
        with np.load(p['labels']) as z:labels={k:z[k] for k in z.files}
        phases.append((p['name'],cache,labels))
    offset=math.log(c.THRESHOLD/(1-c.THRESHOLD))
    def margin(x):
        y=head(x)['action'].reshape(len(x),-1,2);return y[...,1]-y[...,0]-offset
    def packed(x,ids):return torch.from_numpy(np.array(x[ids],copy=True))
    def retention(x,targets,squared=False):
        targets=torch.from_numpy(np.array(targets,copy=True));valid=torch.isfinite(targets);actual=margin(x)
        delta=actual[valid]-(targets[valid]-offset)
        loss=delta.square().mean() if squared else F.binary_cross_entropy_with_logits(actual[valid],torch.sigmoid(targets[valid]-offset))
        return loss,float(delta.detach().abs().max())
    optimizer=torch.optim.AdamW(parameters,lr=config['learning_rate'],weight_decay=config['weight_decay'],foreach=False)
    c.save('training-started.json',{'pid':os.getpid(),'automatic_restart':False,'Dev_used':False,'steps':config['steps']})
    started=time.monotonic();head.train()
    with (c.HERE/'training.jsonl').open('x',buffering=1) as log:
        for step in range(config['steps']):
            assert time.monotonic()-started<config['max_seconds'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<config['max_rss_bytes']
            ids=[]
            for domain in ['old','meeting']:
                for kind in ['positive','negative']:
                    pool=old[domain+'_'+kind];hard=old[domain+'_hard_'+kind]
                    ids.extend(rng.choice(pool,4));ids.extend(rng.choice(hard if len(hard) else pool,4))
            ids=np.array(ids);value=margin(packed(old_x,ids));truth=torch.from_numpy(old['labels'][ids])
            supervised=F.softplus(-value[truth==1]).mean()+2*F.softplus(value[truth==0]).mean()
            positives=[];anchors=[];boundaries=[];residuals=[]
            for _,cache,labels in phases:
                ids=[]
                for t in c.targets():
                    pool=labels[t['id']];hard=labels[t['id']+'-hard']
                    ids.extend(rng.choice(pool,2));ids.extend(rng.choice(hard if len(hard) else pool,2))
                ids=np.array(ids);value=margin(cache.batch(ids));known=torch.from_numpy(labels['labels'][ids])==1
                positives.append(F.softplus(-value[known]).mean())
                ids=rng.choice(labels['anchor_ids'],4)
                loss,res=retention(cache.batch(ids),labels['anchor'][ids]);anchors.append(loss);residuals.append(res)
                ids=rng.choice(labels['boundary_ids'],8)
                loss,res=retention(cache.batch(ids),labels['boundary'][ids],True);boundaries.append(loss);residuals.append(res)
            new_loss=torch.stack(positives).mean();new_retention=torch.stack(anchors).mean();boundary_loss=torch.stack(boundaries).mean()
            ids=rng.integers(len(anchor_x),size=16)
            old_retention,res=retention(packed(anchor_x,ids),anchor_y[ids]);residuals.append(res)
            ids=rng.integers(len(zero_x),size=4);value=margin(packed(zero_x,ids));known=torch.from_numpy(np.array(zero_y[ids],copy=True))==0
            zero_loss=F.softplus(value[known]).mean()
            loss=supervised+new_loss+old_retention+new_retention+boundary_loss+zero_loss
            assert torch.isfinite(loss)
            if step==0:assert max(residuals)<1e-3
            optimizer.zero_grad();loss.backward()
            for p in parameters:assert p.grad is not None and torch.isfinite(p.grad).all()
            norm=torch.nn.utils.clip_grad_norm_(parameters,config['clip_norm']);assert torch.isfinite(norm) and norm>0
            if step==0:c.save('first-batch.json',{'finite_gradients':True,'trainable_parameters':143048,'gradient_norm':float(norm),'anchor_max_residual':max(residuals),'unknown_hard_labels':False})
            optimizer.step()
            if step==0 or (step+1)%100==0:
                row={'step':step+1,'old':float(supervised.detach()),'positive':float(new_loss.detach()),'boundary':float(boundary_loss.detach()),
                     'old_anchor':float(old_retention.detach()),'new_anchor':float(new_retention.detach()),'zero':float(zero_loss.detach()),'seconds':time.monotonic()-started}
                log.write(c.json.dumps(row)+'\n');print(row,flush=True)
    for k in ['pool.weight','pool.bias']:assert torch.equal(head.state_dict()[k],original[k])
    with (c.HERE/'model.npz').open('xb') as f:np.savez_compressed(f,**{k:v.detach().numpy() for k,v in head.state_dict().items()})
    c.save('training-result.json',{'completed':True,'steps':config['steps'],'seconds':time.monotonic()-started,'model_sha256':c.sha(c.HERE/'model.npz'),
        'initial_head_sha256':c.sha(c.INITIAL),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'deployed_action_heads':1,
        'pool_unchanged':True,'Dev_used_for_training':False,'unknowns_used_as_human_labels':False,'product_changed':False})

if __name__=='__main__':main()
