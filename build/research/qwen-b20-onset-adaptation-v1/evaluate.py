import argparse
import numpy as np
import torch
import common as c

def new_commands(cache,logits):
    if str(c.RESEARCH) not in c.sys.path:c.sys.path.insert(0,str(c.RESEARCH))
    timing=c.module('onset_recorded_timing',c.RESEARCH/'evaluate_continuation.py')
    # Read-only reconstruction of original reply-consumption clocks.
    import zipfile
    info=c.read(c.ROOT/'build/reports/meeting-07b63f3c-b20-v1/listen/recording.json')
    blocks=[]
    with zipfile.ZipFile(c.ROOT/info['source_zip']) as z:
        for segment in info['segments']:
            blocks.extend(c.json.loads(z.read('Hearlo-effect-sample/'+segment['directory']+'/timeline.json'))['audio_blocks'])
    ticks=np.array([r['gain_recorded_host_time'] for r in blocks])
    protocol=c.read(c.RESEARCH/'protocol.json');phase=c.read(c.RESEARCH/'local-diagnosis.json')['matched_phase']
    cursors={}
    for reply in c.read(c.RESEARCH/'recorded-events.json')['replies']:
        i=np.searchsorted(ticks,reply['observed_host_time'],side='right')-1
        if i<0:continue
        played=blocks[i]['source_start']+blocks[i]['frames']-protocol['source_start']
        cursors[reply['analysis_end']-phase['stream_first_analysis_sample']]=(played,played+4800)
    _,_,_,commands=timing.masks(cache.rows[:,[1,5]],c.probabilities(logits),info['frames'],rate=48000,clock_shift=c.new_clock(),cursors=cursors)
    return commands

def new_scores(cache,logits):
    replay=c.module('onset_native_gain',c.ROOT/'build/reports/continuous-mute-build21-v1/verify_gain.py')
    commands=new_commands(cache,logits)
    gain,_=replay.replay(replay.library('gravtice-continuous-mute-b21'),commands,5561280)
    mask=gain<=10**(-6/20);rows=[]
    for target in c.targets():
        a,b=target['start'],target['end'];positions=np.flatnonzero(mask[a:b])
        rows.append({'id':target['id'],'start':a,'end':b,'coverage_6db':float(mask[a:b].mean()),
            'onset_gap_ms':float(positions[0]/48) if len(positions) else (b-a)/48,
            'tail_gap_ms':float((b-a-1-positions[-1])/48) if len(positions) else (b-a)/48,
            'outside_200ms_deep_samples':int(mask[a-9600:a].sum()+mask[b:b+9600].sum())})
    return {'rows':rows,'commands':len(commands),'deep_seconds':float(mask.sum()/48000)},gain,commands

def verify_baseline(cache,logits,gain,commands):
    import soundfile as sf
    source,sr=sf.read(c.ROOT/'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav',dtype='float32',always_2d=True)
    expected,er=sf.read(c.RESEARCH/'data/candidate.wav',dtype='float32',always_2d=True)
    assert sr==er==48000 and np.array_equal(source*gain[:,None],expected)
    assert commands==c.read(c.RESEARCH/'continuation-commands.json')['candidate']
    assert np.array_equal(c.accepted(cache,logits),c.accepted(cache,cache.rows[:,9:].reshape(-1,3,2)))

def old_contexts(head,stage,output):
    if stage=='train':
        entries=c.read(c.VIEW/'manifest.json')['train']
        rows=[(r,str(r['id']),r['job'],r['samples16']*3,r['cache']) for r in entries]
    else:
        dataset=c.ROOT/'datasets/2026-11-10-v1'
        entries=c.read(dataset/'manifests/qwen-exposed-dev.json')['contexts'];rows=[]
        for r in entries:
            key=str(r['id']);n=len(np.load(dataset/r['input']['file'])['quantized_PCM'])*3
            rows.append((r,key,r['source_context'],n,str(c.HERE.parent/f'meeting-primary-adaptation-v1/native/dev-{key}')))
    results=[];lost=[];new_keep=0;new_protected=0;zero_hits=[]
    for _,key,job,n,path in rows:
        cache=c.engine.Cache(path)
        old_file=c.PRIOR/f'{stage}-logits/{key}.npz';old=np.load(old_file)['logits']
        new=old if head is None else cache.evaluate(head)
        if output is not None:np.savez_compressed(output/f'{key}.npz',logits=new)
        a=c.prediction(cache,old,n);b=c.prediction(cache,new,n)
        before=c.base.mask_stats(job,a);after=c.base.mask_stats(job,b)
        keep=np.zeros(n,bool)
        for lo,hi,label in job.get('source_safe_spans',[]):
            if label==0:keep[3*lo:3*hi]=True
        extra=int((keep&b&~a).sum());new_keep+=extra
        protected_extra=0
        for t in job.get('intervals',[]):
            if t['default_action']==0:
                lo,hi=t['selected_samples'];protected_extra+=int((b[3*lo:3*hi]&~a[3*lo:3*hi]).sum())
        new_protected+=protected_extra
        for old_target,new_target in zip(before['targets'],after['targets'],strict=True):
            assert old_target['id']==new_target['id']
            if old_target['covered_half'] and not new_target['covered_half']:lost.append({'context':key,**new_target})
        if job.get('synthetic_zero') and c.accepted(cache,new).any():zero_hits.append(key)
        results.append({'id':key,'before':before,'after':after,'new_keep_samples':extra,'new_protected_samples':protected_extra})
    return {'contexts':len(results),'rows':results,'lost_targets':lost,'new_keep_ms':new_keep/48,'new_protected_ms':new_protected/48,
        'before_half':sum(t['covered_half'] for r in results for t in r['before']['targets']),
        'after_half':sum(t['covered_half'] for r in results for t in r['after']['targets']),'zero_hits':zero_hits,
        'passed':not lost and new_keep==0 and new_protected==0 and not zero_hits}

def old_meeting(head,output):
    previous=c.HERE.parent/'meeting-primary-adaptation-v1';cache=c.engine.Cache(previous/'native/meeting')
    source=c.read(c.ROOT/'datasets/2026-11-10-v1/manifests/meeting-ec32e540.json')['source_supervision']
    n=max(r['end'] for r in source);old=np.load(c.PRIOR/'train-logits/meeting.npz')['logits']
    new=old if head is None else cache.evaluate(head)
    if output is not None:np.savez_compressed(output/'meeting.npz',logits=new)
    a=c.prediction(cache,old,n);b=c.prediction(cache,new,n);extra=0
    for r in source:
        if r['label']=='keep':extra+=int((b[r['start']:r['end']]&~a[r['start']:r['end']]).sum())
    rows=[]
    for part in c.read(previous/'review-snapshot.json')['saved'].values():
        for r in part['annotations']:
            if r['label']=='weaken':rows.append({'id':r['id'],'before':float(a[r['start']:r['end']].mean()),'after':float(b[r['start']:r['end']].mean())})
    lost=[r for r in rows if r['before']>=.5 and r['after']<.5]
    return {'targets':rows,'before_half':sum(r['before']>=.5 for r in rows),'after_half':sum(r['after']>=.5 for r in rows),
        'new_keep_ms':extra/48,'lost_targets':lost,'passed':not lost and extra==0}

def zero(head):
    cache=c.engine.Cache('/Volumes/Inbox/Hearlo/experiments/qwen-single-head-anchored-v1/native/zero10')
    current=c.engine.model(c.INITIAL) if head is None else head
    count=int(c.accepted(cache,cache.evaluate(current)).sum())
    return {'commands':count,'passed':count==0}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['baseline','train','dev']);args=parser.parse_args()
    torch.set_num_threads(1)
    baseline=args.stage=='baseline'
    head=None if baseline else c.engine.model(c.HERE/'model.npz')
    if not baseline:
        trained=c.read(c.HERE/'training-result.json');assert trained['completed'] and trained['model_sha256']==c.sha(c.HERE/'model.npz')
    if args.stage=='dev':
        assert c.read(c.HERE/'train-evaluation.json')['passed'],'Do not expose Dev after failed training gates'
        output=c.HERE/'dev-logits';output.mkdir(exist_ok=False)
        report=old_contexts(head,'dev',output)
        c.save('dev-evaluation.json',report);print({k:v for k,v in report.items() if k!='rows'},flush=True);return
    output=None
    if not baseline:output=c.HERE/'train-logits';output.mkdir(exist_ok=False)
    cache=c.engine.Cache(c.OUT/'native/b20');old=cache.rows[:,9:].reshape(-1,3,2)
    before,base_gain,commands=new_scores(cache,old);verify_baseline(cache,old,base_gain,commands)
    new=old if baseline else cache.evaluate(head)
    after,gain,commands=new_scores(cache,new)
    if not baseline:
        np.savez_compressed(c.HERE/'b20-logits.npz',logits=new)
        gain.astype('<f4').tofile(c.OUT/'candidate-gain48.f32');c.save('candidate-commands.json',commands)
    old_train=old_contexts(head,'train',output);meeting=old_meeting(head,output);silence=zero(head)
    extra_deep=(gain<=10**(-6/20))&(base_gain>10**(-6/20))
    changes=[]
    for a,b in zip(before['rows'],after['rows'],strict=True):
        lo,hi=a['start'],a['end']
        changes.append({'id':a['id'],'onset_improvement_ms':a['onset_gap_ms']-b['onset_gap_ms'],
            'coverage_change':b['coverage_6db']-a['coverage_6db'],
            'extra_boundary_ms':int(extra_deep[lo-9600:lo].sum()+extra_deep[hi:hi+9600].sum())/48})
    config=c.read(c.HERE/'training-protocol.json')
    checks={'onset_improvement':changes[0]['onset_improvement_ms']>=config['new_onset_improvement_ms_min'],
        'first_coverage':after['rows'][0]['coverage_6db']>=config['new_first_6db_coverage_min'],
        'other_coverage_retained':all(r['coverage_change']>=-1e-12 for r in changes[1:]),
        'boundary_growth_limited':all(r['extra_boundary_ms']<=config['new_boundary_extra_ms_max'] for r in changes),
        'old_train':old_train['passed'],'old_meeting':meeting['passed'],'analytic_zero':silence['passed']}
    report={'passed':all(checks.values()),'baseline_only':baseline,'checks':checks,'before':before,'after':after,'changes':changes,
        'old_train':old_train,'old_meeting':meeting,'synthetic_zero':silence,'model_training_scope':'Train/adaptation only; exposed Dev not fitted',
        'actual_arrival_scope':'Original reply consumption held fixed; not a fresh performance measurement','source_buffer_ms':100,'product_changed':False}
    c.save('baseline.json' if baseline else 'train-evaluation.json',report)
    print({'checks':checks,'changes':changes,'old_train':{k:v for k,v in old_train.items() if k!='rows'},'meeting':meeting,'zero':silence},flush=True)

if __name__=='__main__':main()
