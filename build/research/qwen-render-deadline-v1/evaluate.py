from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PRIOR=ROOT/'build/reports/onset-adapted-build22-v1'
HEAD=ROOT/'build/research/qwen-b20-onset-adaptation-v1'

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    helper=module('saved_gap_audit',PRIOR/'analyze_saved_feedback.py')
    replay=module('current_native_gain',ROOT/'build/reports/continuous-mute-build21-v1/verify_gain.py')
    lib=replay.library('gravtice-onset-adapted-b22')
    targets=[a for row in read(ROOT/'datasets/2026-11-11-b20-v1/manifests/boundary-priority-v1.json')['saved'].values()
             for a in row['annotations'] if a['label']=='weaken']
    results={};traces={};gains={}
    for name,directory in [('baseline',PRIOR/'native-replay'),('deferred',HERE/'data/native-replay')]:
        trace=read(directory/'inference.json');traces[name]=trace
        assert not trace['failure'] and trace['requests']==trace['completed']==5793
        assert trace['input_frames48']==trace['output_source_frames48']==5561280 and trace['fixed_output_delay_frames48']==5760
        assert not any(trace[k] for k in ('timed_out','failed_requests','analysis_dropped48','analysis_skipped48','unmapped_spans','expired_spans','rejected_spans'))
        gain=np.fromfile(directory/'gain48.f32',dtype='<f4');gains[name]=gain
        expected,allowed=replay.replay(lib,trace['playback_decisions'],5561280)
        assert np.array_equal(gain,expected) and np.all(gain[~allowed]==1)
        spans=helper.gaps(gain)
        results[name]={'p95_ms':float(np.percentile([r['round_trip_us']/1000 for r in trace['reply_timings']],95)),
            'short_recovery_gaps':len(spans),'five_ms_gaps':sum(b-a==240 for a,b in spans),
            'recovery_duration_ms':sum(b-a for a,b in spans)/48,'commands':len(trace['playback_decisions']),
            'target_6db_coverage':[float((gain[t['start']:t['end']]<=10**(-6/20)).mean()) for t in targets],
            'native_gain_exact':True,'trace_sha256':sha(directory/'inference.json')}
    keys=lambda t:[(d['source_start'],d['source_end']) for d in t['playback_decisions']]
    parity=keys(traces['baseline'])==keys(traces['deferred'])
    base,new=results['baseline'],results['deferred'];trace=traces['deferred']
    # Bound the complete local matrix by its predicted union, not by unknown audio.
    # With an identical detector, scheduling cannot attenuate outside this union.
    sys.path.insert(0,str(HEAD));import common as c
    contexts=[]
    for r in read(c.VIEW/'manifest.json')['train']:
        contexts.append((str(r['id']),r['job'],r['samples16']*3,r['cache'],HEAD/f"train-logits/{r['id']}.npz"))
    dataset=ROOT/'datasets/2026-11-10-v1'
    for r in read(dataset/'manifests/qwen-exposed-dev.json')['contexts']:
        contexts.append((str(r['id']),r['source_context'],len(np.load(dataset/r['input']['file'])['quantized_PCM'])*3,
                         ROOT/f"build/research/meeting-primary-adaptation-v1/native/dev-{r['id']}",HEAD/f"post-listening-dev-logits/{r['id']}.npz"))
    protection=[]
    for key,job,n,path,logits in contexts:
        cache=c.engine.Cache(path);mask=c.prediction(cache,np.load(logits)['logits'],n)
        keep=np.zeros(n,bool);protected=np.zeros(n,bool)
        for lo,hi,label in job.get('source_safe_spans',[]):
            if label==0:keep[lo*3:hi*3]=True
        for t in job.get('intervals',[]):
            if t['default_action']==0:
                lo,hi=t['selected_samples'];protected[lo*3:hi*3]=True
        protection.append({'id':key,'known_keep_predicted_samples':int((keep&mask).sum()),
                           'existing_protected_predicted_samples':int((protected&mask).sum())})
    meeting=c.engine.Cache(ROOT/'build/research/meeting-primary-adaptation-v1/native/meeting')
    supervision=read(dataset/'manifests/meeting-ec32e540.json')['source_supervision']
    n=max(r['end'] for r in supervision);mask=c.prediction(meeting,np.load(HEAD/'train-logits/meeting.npz')['logits'],n)
    meeting_keep=sum(int(mask[r['start']:r['end']].sum()) for r in supervision if r['label']=='keep')
    normal=sum(r['known_keep_predicted_samples'] for r in protection)
    gate=parity and new['short_recovery_gaps']<base['short_recovery_gaps'] and trace['render_margin_min_ms']>0 and normal==meeting_keep==0
    result={'passed':gate,'results':results,'full_meeting_ordered_intervals_exact':parity,
        'short_gap_reduction':base['short_recovery_gaps']-new['short_recovery_gaps'],
        'render_margin_min_ms':trace['render_margin_min_ms'],'render_work_max_ms':trace['render_work_max_ms'],
        'known_keep_predicted_samples':normal,'old_meeting_known_keep_predicted_samples':meeting_keep,
        'existing_protected_predicted_samples':sum(r['existing_protected_predicted_samples'] for r in protection),
        'regression_contexts':len(protection),'protection':protection,
        'quality_accepted':False,'source_buffer_ms':100,'fixed_digital_output_delay_ms':120,
        'scope':'20 ms callback native scheduling prototype; physical device-worker integration unverified. Same detector and 419 commands; known KEEP disjoint from all possible attenuation. Existing optional protected filler scope is reported separately; unknown audio is not counted as safe.'}
    (HERE/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='protection'},indent=2),flush=True)

if __name__=='__main__':main()
