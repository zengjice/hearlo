"""Matched acoustic data-volume and bounded-lookahead experiments."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from bounded_acoustic import array_digest, batch, digest, infer, load_data, make_model, score
from evaluate_pretrained_checkpoints import summarize


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',required=True,type=Path)
    parser.add_argument('--arm',required=True)
    args=parser.parse_args()
    plan=json.loads(args.plan.read_text())
    arm=next(a for a in plan['arms'] if a['name']==args.arm)
    root=args.plan.parent
    source_path=root/'execution-sources.json'
    sources=json.loads(source_path.read_text())
    for path,expected in {**plan['source_sha256'],**sources}.items():
        assert digest(path)==expected,path
    preflight_path=root/'preflight.json'
    preflight=json.loads(preflight_path.read_text())
    assert preflight['passed'] and preflight['plan_sha256']==digest(args.plan)
    assert preflight['execution_sources_sha256']==digest(source_path)
    output=Path(plan['output'])/args.arm
    if output.exists():raise ValueError('Preserve existing training outputs')
    assert torch.backends.mps.is_available()
    config=plan['training'];torch.set_num_threads(config['cpu_threads']);torch.manual_seed(config['seed'])
    train,dev,summary=load_data(plan)
    assert summary==preflight['data_summary']
    sampling=preflight['sampling'][arm['scope']]
    assert digest(sampling['path'])==sampling['sha256']
    crops=np.load(sampling['path'])
    assert array_digest(crops)==sampling['array_sha256']
    model=make_model(plan)
    assert {k:array_digest(v.numpy()) for k,v in model.state_dict().items()}==preflight['initial_tensor_sha256']
    model.to('mps')
    optimizer=torch.optim.AdamW([{'params':model.acoustic.parameters(),'lr':config['acoustic_lr']},
                                {'params':model.classifier.parameters(),'lr':config['head_lr']}],weight_decay=config['weight_decay'])
    output.mkdir(parents=True)
    (output/'source').mkdir()
    for path in sources:
        if Path(path).suffix=='.py':(output/'source'/Path(path).name).write_bytes(Path(path).read_bytes())
    np.save(output/'crops.npy',crops)
    history,candidates=[],[]
    counts=np.zeros(2,np.int64)
    started=time.monotonic()
    for epoch in range(config['epochs']+1):
        if epoch:
            model.train();losses=[]
            for step,crop in enumerate(crops[epoch-1]):
                index=(epoch-1)*config['steps']+step
                factor=.1+.9*.5*(1+math.cos(math.pi*index/(config['epochs']*config['steps']-1)))
                for group,base in zip(optimizer.param_groups,[config['acoustic_lr'],config['head_lr']]):group['lr']=base*factor
                x,c,y=batch(train[arm['scope']],crop,config['chunk'],arm['lookahead_frames'],'mps')
                target_cpu=y.cpu().numpy();counts+=np.bincount(target_cpu[target_cpu>=0],minlength=2)
                optimizer.zero_grad(set_to_none=True)
                loss=torch.nn.functional.cross_entropy(model(x,c),y,ignore_index=-100)
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
                optimizer.step();losses.append(float(loss.detach().cpu()))
            history.append({'epoch':epoch,'training_loss':float(np.mean(losses)),'elapsed_seconds':time.monotonic()-started})
            print(json.dumps({'arm':args.arm,**history[-1]}),flush=True)
        if epoch in plan['evaluation']['epochs']:
            p,loss=infer(model,dev,arm['lookahead_frames'],'mps')
            checkpoint=output/f'epoch-{epoch:02d}.pt'
            torch.save({'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'arm':args.arm,'plan_sha256':digest(args.plan)},checkpoint)
            native=score(p,dev,plan,arm['lookahead_frames'],output/f'epoch-{epoch:02d}.npz')
            if epoch==0:
                assert native['threshold_results']==preflight['initial_scores'][str(arm['lookahead_frames'])]['report']['threshold_results']
            candidate={'epoch':epoch,'development_loss':loss,'checkpoint':str(checkpoint),
                       'checkpoint_sha256':digest(checkpoint),'report':native}
            candidates.append(candidate)
            (output/f'epoch-{epoch:02d}.json').write_text(json.dumps(candidate,indent=2)+'\n')
            print(json.dumps({'arm':args.arm,'evaluated_epoch':epoch,'development_loss':loss,
                              'maximum_clean':max(r['provisionally_clean_effective_events'] for r in native['threshold_results'])}),flush=True)
        (output/'progress.json').write_text(json.dumps({'completed_epoch':epoch,'history':history,'evaluated_epochs':[c['epoch'] for c in candidates]})+'\n')
    assert counts.tolist()==sampling['sampled_keep_filler_frames']
    result={'arm':arm,'plan':plan,'plan_sha256':digest(args.plan),'execution_sources_sha256':digest(source_path),
            'preflight_sha256':digest(preflight_path),'sampling':sampling,'sampled_keep_filler_frames':counts.tolist(),
            'history':history,'candidates':candidates,'elapsed_seconds':time.monotonic()-started,
            'parameters':sum(p.numel() for p in model.parameters()),'data_summary':summary,
            'summary':summarize(candidates,plan['evaluation']['minimum_coverage'],plan['evaluation']['maximum_normal_runs_per_hour']),
            'model_enabled':False,'human_quality_verified':False,'integrated_latency_verified':False,
            'physical_latency_verified':False,'pilot_evaluated':False,'mvp_acceptance_verified':False}
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'arm':args.arm,'complete':True,'jointly_eligible_count':result['summary']['jointly_eligible_count']}),flush=True)


if __name__=='__main__':main()
