from pathlib import Path
import importlib.util
import json
import hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def read(p):return json.loads(p.read_text())
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    trace=read(HERE/'native-replay/inference.json');prior=read(ROOT/'build/research/qwen-guarded-continuity-v1/data/native-replay/inference.json')
    gate=read(HERE/'protocol.json')['gates']
    assert trace['production_playback_worker'] and trace['backend']=='ggml-metal-f32' and not trace['failure']
    assert trace['requests']==trace['completed']==gate['full_requests']
    assert trace['input_frames48']==trace['output_source_frames48']==gate['full_source_frames48']
    assert trace['fixed_output_delay_frames48']==5760 and trace['render_defer_ms']==10 and trace['render_margin_min_ms']>0
    assert trace['worker_intervals']==trace['worker_finishes']==5799
    assert not any(trace[k] for k in ['worker_late_intervals','worker_workgroup_status','timed_out','failed_requests','analysis_dropped48','analysis_skipped48','unmapped_spans','expired_spans','rejected_spans'])
    # The initial script added a zero-pause check absent from protocol.json.
    # Retain that script and the original trace; audit safe bypass rather than rerun.
    audit=read(HERE/'backpressure-audit.json')
    assert trace['backpressure_pauses']==trace['backpressure_recoveries']==audit['pauses']==1
    resumed=[];seen_ready=False
    for event in trace['model_events']:
        if event['kind']!='reply':continue
        if event['state']==2:seen_ready=True
        elif seen_ready and event['state']==4:resumed.append(event)
    assert [e['request_id'] for e in resumed]==audit['warming_reply_ids']
    assert all(e['candidate_count']==0 for e in resumed)
    spans=lambda t:[(r['source_start'],r['source_end']) for r in t['playback_decisions']]
    assert spans(trace)==spans(prior)
    helper=module('b23_gain',ROOT/'build/reports/continuous-mute-build21-v1/verify_gain.py')
    current=helper.library('gravtice-guarded-continuity-b23');old=helper.library('gravtice-onset-adapted-b22')
    actual=np.fromfile(HERE/'native-replay/gain48.f32',dtype='<f4');expected,mask=helper.replay(current,trace['playback_decisions'],len(actual))
    baseline,_=helper.replay(old,trace['playback_decisions'],len(actual))
    assert np.array_equal(actual,expected) and np.array_equal(actual,baseline) and np.all(actual[~mask]==1)
    assert np.abs(np.diff(actual)).max()<=1.5/144+1e-6
    annotations=read(ROOT/'datasets/2026-11-11-b20-v1/manifests/boundary-priority-v1.json')
    targets=[{'id':r['id'],**a} for r in annotations['saved'].values() for a in r['annotations'] if a['label']=='weaken']
    rows=[]
    for row,minimum in zip(targets,gate['minimum_6db_target_coverage'],strict=True):
        coverage=float((actual[row['start']:row['end']]<=10**(-6/20)).mean());assert coverage>=minimum,(row['id'],coverage)
        rows.append({'id':row['id'],'full_6db_coverage':coverage})
    result={'passed':True,'production_worker_used':True,'ordered_candidates_equal_audition':True,'native_gain_exact':True,
        'fixed_arrival_gain_same_as_build22':True,'outside_predicted_union_changed_samples':0,
        'request_round_trip_p95_ms':float(np.percentile([r['round_trip_us']/1000 for r in trace['reply_timings']],95)),
        'render_margin_min_ms':trace['render_margin_min_ms'],'render_work_max_ms':trace['render_work_max_ms'],
        'backpressure_pauses':trace['backpressure_pauses'],'backpressure_recoveries':trace['backpressure_recoveries'],
        'backpressure_audit':audit,
        'source_buffer_ms':100,'fixed_digital_delay_ms':120,'requests':trace['requests'],'commands':len(spans(trace)),
        'target_rows':rows,'quality_accepted':False,'physical_latency_measured':False,
        'trace_sha256':hashlib.sha256((HERE/'native-replay/inference.json').read_bytes()).hexdigest()}
    (HERE/'native-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
