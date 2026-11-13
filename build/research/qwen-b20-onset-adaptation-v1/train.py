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
    for path,digest in config['sources'].items():assert c.sha(c.ROOT/path)==digest,path
    for path,digest in inputs['sha256'].items():assert c.sha(path)==digest,path
    assert c.sha(c.INITIAL)==config['initial_head_sha256']
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed']);rng=np.random.default_rng(config['seed'])
    head=c.engine.model(c.INITIAL);original={k:v.detach().clone() for k,v in head.state_dict().items()}
    parameters=[p for p in head.parameters() if p.requires_grad];assert sum(p.numel() for p in parameters)==143048
    old_x=np.load(inputs['old_features'],mmap_mode='r')
    with np.load(inputs['old_labels_pools']) as z:old={k:z[k] for k in z.files}
    with np.load(inputs['new_labels_pools']) as z:new={k:z[k] for k in z.files}
    cache=c.engine.Cache(inputs['new_cache'])
    anchor_x=np.load(inputs['old_anchor_features'],mmap_mode='r');anchor_y=np.load(inputs['old_anchor_targets'],mmap_mode='r')
    zero_x=np.load(inputs['zero_features'],mmap_mode='r');zero_y=np.load(inputs['zero_labels'],mmap_mode='r')
    offset=math.log(c.THRESHOLD/(1-c.THRESHOLD))
    def margin(x):
        out=head(x)['action'].reshape(len(x),-1,2);return out[...,1]-out[...,0]-offset
    def packed(x,indices):return torch.from_numpy(np.array(x[indices],copy=True))
    def retained(x,target):
        y=torch.from_numpy(np.array(target,copy=True));valid=torch.isfinite(y);value=margin(x)
        return F.binary_cross_entropy_with_logits(value[valid],torch.sigmoid(y[valid]-offset)),float((value[valid]-(y[valid]-offset)).detach().abs().max())
    optimizer=torch.optim.AdamW(parameters,lr=config['learning_rate'],weight_decay=config['weight_decay'],foreach=False)
    c.save('training-started.json',{'pid':os.getpid(),'automatic_restart':False,'steps':config['steps'],'Dev_used':False})
    exposure=np.zeros(len(old_x),np.int64);new_exposure=np.zeros(len(cache.calls),np.int64)
    started=time.monotonic();head.train()
    with (c.HERE/'training.jsonl').open('x',buffering=1) as log:
        for step in range(config['steps']):
            assert time.monotonic()-started<600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<3*1024**3
            ids=[]
            for domain in ('old','meeting'):
                for kind in ('positive','negative'):
                    pool=old[domain+'_'+kind];hard=old[domain+'_hard_'+kind]
                    ids.extend(rng.choice(pool,4));ids.extend(rng.choice(hard if len(hard) else pool,4))
            ids=np.asarray(ids);np.add.at(exposure,ids,1)
            values=margin(packed(old_x,ids));truth=torch.from_numpy(old['labels'][ids])
            supervised=F.softplus(-values[truth==1]).mean()+2*F.softplus(values[truth==0]).mean()
            ids=[]
            for t in c.targets():
                pool=new[t['id']];hard=new[t['id']+'-hard']
                ids.extend(rng.choice(pool,4));ids.extend(rng.choice(hard if len(hard) else pool,4))
            ids=np.asarray(ids);np.add.at(new_exposure,ids,1)
            values=margin(cache.batch(ids));positive=torch.from_numpy(new['labels'][ids])==1
            new_loss=F.softplus(-values[positive]).mean()
            old_ids=rng.integers(len(anchor_x),size=16)
            old_retention,old_residual=retained(packed(anchor_x,old_ids),anchor_y[old_ids])
            new_ids=rng.choice(new['anchor_ids'],8)
            new_retention,new_residual=retained(cache.batch(new_ids),new['anchor'][new_ids])
            zero_ids=rng.integers(len(zero_x),size=4)
            zero_values=margin(packed(zero_x,zero_ids));zero_mask=torch.from_numpy(np.array(zero_y[zero_ids],copy=True))==0
            zero_loss=F.softplus(zero_values[zero_mask]).mean()
            loss=supervised+new_loss+old_retention+new_retention+zero_loss
            assert torch.isfinite(loss)
            if step==0:assert max(old_residual,new_residual)<1e-3
            optimizer.zero_grad();loss.backward()
            for p in parameters:assert p.grad is not None and torch.isfinite(p.grad).all()
            norm=torch.nn.utils.clip_grad_norm_(parameters,config['clip_norm']);assert torch.isfinite(norm) and norm>0
            if step==0:
                c.save('first-batch.json',{'finite_gradients':True,'trainable_tensors':len(parameters),'trainable_parameters':sum(p.numel() for p in parameters),
                    'gradient_norm_before_clip':float(norm),'old_anchor_residual':old_residual,'new_anchor_residual':new_residual,
                    'known_new_positive_cells_in_batch':int(positive.sum()),'new_unknowns_supervised':False})
            optimizer.step()
            if step==0 or (step+1)%100==0:
                row={'step':step+1,'old_supervised':float(supervised.detach()),'new_positive':float(new_loss.detach()),
                    'old_retention':float(old_retention.detach()),'new_retention':float(new_retention.detach()),'silence':float(zero_loss.detach()),'seconds':time.monotonic()-started}
                log.write(c.json.dumps(row)+'\n');print(row,flush=True)
    for k in ('pool.weight','pool.bias'):assert torch.equal(head.state_dict()[k],original[k])
    assert any(not torch.equal(v,original[k]) for k,v in head.state_dict().items())
    with (c.HERE/'model.npz').open('xb') as f:np.savez_compressed(f,**{k:v.detach().numpy() for k,v in head.state_dict().items()})
    np.savez_compressed(c.HERE/'training-exposure.npz',old=exposure,new=new_exposure)
    c.save('training-result.json',{'completed':True,'steps':config['steps'],'seconds':time.monotonic()-started,
        'model_sha256':c.sha(c.HERE/'model.npz'),'initial_head_sha256':c.sha(c.INITIAL),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'deployed_action_heads':1,'pool_unchanged':True,'Dev_used_for_training':False,'unknowns_used_as_human_labels':False,'product_changed':False})

if __name__=='__main__':main()
