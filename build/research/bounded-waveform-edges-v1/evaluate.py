"""Fixed bounded-waveform proposal on stored predictions, without inference."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import time
import zipfile
import numpy as np
import soundfile as sf

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'Tools/DetectorReplay'))
from bounded_waveform import refine_interval, EdgeConfig


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(mask, spans, targets):
    keep=np.zeros(len(mask),bool)
    for a,b,label in spans:
        if label==0:keep[a:b]=True
    return {'known_keep_samples':int((mask&keep).sum()),
            'targets':[{'id':key,'fraction':float(mask[a:b].mean()),
                        'covered_half':bool(mask[a:b].mean()>=.5)} for key,a,b in targets]}


def adjust(pcm,rate,commands,origin=0):
    baseline=np.zeros(len(pcm),bool); proposed=np.zeros(len(pcm),bool)
    movements=[];revised=[];times=[]
    for d in commands:
        a,b=d['source_start']-origin,d['source_end']-origin
        played=max(0,d['played_cursor']-origin);captured=min(len(pcm),d['captured_cursor']-origin)
        assert 0<=a<b<=captured and played<=captured
        baseline[max(a,played):b]=True
        t=time.perf_counter_ns()
        left,right,evidence=refine_interval(pcm,rate,a,b,played,captured)
        times.append((time.perf_counter_ns()-t)/1e6)
        proposed[max(left,played):right]=True
        revised.append({**d,'source_start':left+origin,'source_end':right+origin})
        if (left,right)!=(max(a,played),b):
            movements.append({'old_sec':[max(a,played)/rate,b/rate],
                              'new_sec':[left/rate,right/rate],
                              'delta_ms':[(left-max(a,played))*1000/rate,(right-b)*1000/rate],
                              'available_sec':captured/rate,'played_sec':played/rate,'evidence':evidence})
    return baseline,proposed,revised,{'commands':len(commands),'adjusted_commands':len(movements),
        'added_mask_ms':int((proposed&~baseline).sum())*1000/rate,
        'removed_mask_ms':int((baseline&~proposed).sum())*1000/rate,
        'python_function_p95_ms':float(np.percentile(times,95)) if times else None,'movements':movements}


def old_meeting():
    manifest=read(ROOT/'datasets/2026-11-10-v1/manifests/meeting-ec32e540.json')
    audio=ROOT/'datasets/2026-11-10-v1'/manifest['audio']
    x,rate=sf.read(audio,dtype='float32',always_2d=True)
    trace=read(ROOT/'build/reports/single-head-build17-v1/native-replay/inference.json')
    before,after,_,result=adjust(x,rate,trace['playback_decisions'])
    spans=[(r['start'],r['end'],0 if r['label']=='keep' else 1 if r['label']=='weaken' else -1)
           for r in manifest['source_supervision']]
    snapshot=read(ROOT/'build/research/meeting-primary-adaptation-v1/review-snapshot.json')['saved']
    targets=[(a['id'],a['start'],a['end']) for row in snapshot.values() for a in row['annotations'] if a['label']=='weaken']
    result.update(before=score(before,spans,targets),after=score(after,spans,targets),source_sha256=sha(audio))
    result['lost_targets']=[a['id'] for b,a in zip(result['before']['targets'],result['after']['targets'])
                            if b['covered_half'] and not a['covered_half']]
    keep=np.zeros(len(x),bool)
    for a,b,label in spans:
        if label==0:keep[a:b]=True
    result['additional_known_keep_samples']=int((after&~before&keep).sum())
    return result


def development():
    root=ROOT/'datasets/2026-11-10-v1'
    contexts=read(root/'manifests/qwen-exposed-dev.json')['contexts']
    previous={str(r['id']):r for r in read(ROOT/'build/research/qwen-single-head-anchored-v1/dev-evaluation.json')['rows']}
    results=[]
    for row in contexts:
        key=str(row['id']);job=row['source_context']
        with np.load(root/row['input']['file']) as values:x=values['quantized_PCM'].astype(np.float64)/32768
        cache=ROOT/'build/research/meeting-primary-adaptation-v1/native'/('dev-'+key)
        assert sha(cache/'queries.csv')==previous[key]['query_sha256']
        queries=np.loadtxt(cache/'queries.csv',delimiter=',',ndmin=2)
        logits_file=ROOT/'build/research/qwen-single-head-anchored-v1/dev-logits'/(key+'.npz')
        assert sha(logits_file)==previous[key]['logits_sha256']
        with np.load(logits_file) as values:logits=values['logits']
        probabilities=np.exp(-np.logaddexp(0,-(logits[...,1].astype(float)-logits[...,0]))).min(axis=1)
        commands=[]
        for q in queries[probabilities>=0.005040474721221557]:
            captured=min(len(x),int(q[1]));cell=int(q[5])
            commands.append({'source_start':max(0,(cell-2)*320-32),'source_end':min(len(x),cell*320-32),
                             'played_cursor':max(0,captured-1600),'captured_cursor':captured})
        before,after,_,result=adjust(x,16000,commands)
        spans=job.get('source_safe_spans',[])
        targets=[(r['candidate_id'],*r['selected_samples']) for r in job.get('intervals',[]) if r['default_action']==1]
        result.update(id=key,before=score(before,spans,targets),after=score(after,spans,targets))
        keep=np.zeros(len(x),bool)
        for a,b,label in spans:
            if label==0:keep[a:b]=True
        result['additional_known_keep_samples']=int((after&~before&keep).sum())
        result['lost_targets']=[a['id'] for b,a in zip(result['before']['targets'],result['after']['targets'])
                               if b['covered_half'] and not a['covered_half']]
        results.append(result)
    return {'contexts':len(results),'additional_known_keep_samples':sum(r['additional_known_keep_samples'] for r in results),
            'before_half':sum(t['covered_half'] for r in results for t in r['before']['targets']),
            'after_half':sum(t['covered_half'] for r in results for t in r['after']['targets']),
            'lost_targets':[{'context':r['id'],'target':t} for r in results for t in r['lost_targets']],
            'adjusted_commands':sum(r['adjusted_commands'] for r in results),'rows':results,
            'scope':'Cached actual-prefix logits; ideal zero-compute arrival. Not live performance.'}


def new_meeting():
    parent=ROOT/'build/reports/meeting-07b63f3c-b20-v1'
    info=read(parent/'listen/recording.json');origin=info['segments'][0]['source_start']
    commands=[]
    with zipfile.ZipFile(ROOT/info['source_zip']) as z:
        for segment in info['segments']:
            commands.extend(json.loads(z.read('Hearlo-effect-sample/'+segment['directory']+'/timeline.json'))['playback_decisions'])
    x,rate=sf.read(parent/'data/audio/original.wav',dtype='float32',always_2d=True)
    before,after,revised,result=adjust(x,rate,commands,origin)
    # Native gain replay retains original arrival time, buffer and 3 ms fades.
    spec=importlib.util.spec_from_file_location('recorded_replay',parent/'audit.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    baseline=module.replay(commands,origin,len(x),instant=False)
    proposed=module.replay(revised,origin,len(x),instant=False)
    old_audio,_=sf.read(parent/'data/audio/declick-3ms.wav',dtype='float32',always_2d=True)
    assert np.array_equal(x*baseline[:,None],old_audio)
    out=HERE/'data';external=Path('/Volumes/Inbox/Hearlo/experiments/bounded-waveform-edges-v1');external.mkdir(exist_ok=True)
    if not out.exists():out.symlink_to(external,target_is_directory=True)
    path=out/'boundary-candidate.wav';sf.write(path,x*proposed[:,None],rate,subtype='FLOAT')
    result.update(audio=str(path.relative_to(ROOT)),audio_sha256=sha(path),new_reference_labels=False,
                  source_zip_sha256=info['source_zip_sha256'],source_buffer_ms=100,
                  baseline_native_pcm_exact=True,zero_gain_sec=float((proposed==0).sum()/rate),
                  original_zero_gain_sec=float((baseline==0).sum()/rate),
                  processing_ms_added_to_previous_mask=int(((proposed<1)&(baseline==1)).sum())/48)
    (HERE/'new-commands.json').write_text(json.dumps(revised,indent=2)+'\n')
    return result


def main():
    protocol=read(HERE/'protocol.json')
    assert protocol['fixed_config']==vars(EdgeConfig())
    for path,digest in protocol['sources'].items():assert sha(ROOT/path)==digest,path
    old=old_meeting()
    dev=development()
    new=new_meeting()
    checks={'old_meeting_no_new_known_keep':old['additional_known_keep_samples']==0,
            'old_meeting_targets_retained':not old['lost_targets'],
            'dev_no_new_known_keep':dev['additional_known_keep_samples']==0,
            'dev_targets_retained':not dev['lost_targets']}
    result={'checks':checks,'regression_passed':all(checks.values()),'old_meeting':old,'development':dev,
            'new_meeting':new,'product_modified':False,'training':False,'new_model_inference':False,
            'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'Tools/DetectorReplay/bounded_waveform.py',HERE/'protocol.json']}}
    (HERE/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'checks':checks,'old':{k:v for k,v in old.items() if k not in ('movements','before','after')},
                      'dev':{k:v for k,v in dev.items() if k!='rows'},'new':{k:v for k,v in new.items() if k!='movements'}},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
