"""Bind the saved listening feedback and classify remaining gain gaps without new inference."""
from collections import Counter
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import soundfile as sf

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATASET=ROOT/'datasets/2026-11-11-b20-v1'
FEEDBACK=HERE/'full-feedback/c3835f141b36ae7f6ea23fe4d728e880ba893cd6714f956efd83ddc52eb430bb.json'

def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def preserve(p,raw):
    if p.exists():assert p.read_bytes()==raw,p
    else:
        with p.open('xb') as f:f.write(raw)
def save(p,value):preserve(p,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())

def main():
    feedback=read(FEEDBACK);manifest=read(HERE/'full-listening.json')
    assert sha(FEEDBACK)==FEEDBACK.stem
    assert feedback['schema']=='hearlo-render-deadline-feedback-v1' and feedback['listened'] is True
    assert feedback['experiment']=='qwen-render-deadline-v1'
    assert feedback['package_sha256']==sha(HERE/'full-listening.json')
    assert feedback['model_sha256']==manifest['model_sha256']==sha(ROOT/'build/research/qwen-b20-onset-adaptation-v1/model.npz')
    assert feedback['source_zip_sha256']==manifest['source_zip_sha256']==sha(DATASET/'recording.zip')
    assert feedback['native_trace_sha256']==manifest['native_trace_sha256']==sha(HERE/'data/native-replay/inference.json')
    assert manifest['native_gain_sha256']==sha(HERE/'data/native-replay/gain48.f32')
    for key,row in manifest['audio'].items():assert sha(ROOT/row['path'])==row['sha256']==feedback['audio_sha256'][key]
    source,rate=sf.read(ROOT/manifest['audio']['original']['path'],dtype='float32',always_2d=True)
    audio,sr=sf.read(ROOT/manifest['audio']['candidate']['path'],dtype='float32',always_2d=True)
    gain=np.fromfile(HERE/'data/native-replay/gain48.f32',dtype='<f4')
    assert rate==sr==48000 and len(source)==len(gain)==5561280 and np.array_equal(audio,source*gain[:,None])
    trace=read(HERE/'data/native-replay/inference.json')
    helpers=module('gap_helpers',ROOT/'build/reports/onset-adapted-build22-v1/analyze_saved_feedback.py')
    replay=module('gap_native',ROOT/'build/reports/continuous-mute-build21-v1/verify_gain.py')
    lib=replay.library('gravtice-onset-adapted-b22')
    actual,_=replay.replay(lib,trace['playback_decisions'],len(gain));assert np.array_equal(actual,gain)
    replies={r['request_id']:r for r in trace['model_events'] if r['kind']=='reply'}
    candidates={(r['source_start'],r['source_end']):r for r in trace['model_events'] if r['kind']=='candidate'}
    union=np.zeros(len(gain),bool);ideal_commands=[]
    for d in trace['playback_decisions']:
        reply=replies[candidates[d['source_start'],d['source_end']]['request_id']]
        available=reply['source_end']+96
        # This prototype publishes input before rendering that same 960-frame block.
        # The DelayLine cursor is still the preceding block's end, unlike Build22's
        # analysis-after-render contract. Zero cost is a diagnostic lower bound only.
        captured=available-960
        assert available%960==0 and 0<=captured<=d['captured_cursor']
        assert d['source_end']<=captured
        ideal_commands.append({**d,'captured_cursor':captured,'played_cursor':max(0,captured-4800)})
        union[d['source_start']:d['source_end']]=True
    ideal_commands.sort(key=lambda d:(d['captured_cursor'],d['source_start'],d['source_end']))
    ideal,_=replay.replay(lib,ideal_commands,len(gain))
    assert np.all(ideal[~union]==1) and np.all(ideal<=gain+1e-7)
    threshold=10**(-6/20);rows=[]
    for a,b in helpers.gaps(gain):
        covered=bool(union[a:b].all());closed=bool((ideal[a:b]<=threshold).all())
        category='prediction_gap_or_edge' if not covered else 'late_execution' if closed else 'causal_confirmation_or_envelope'
        row={'start_sec':a/48000,'end_sec':b/48000,'duration_ms':(b-a)/48,'category':category,
             'inside_eventual_prediction_union':covered,'zero_cost_closes_gap':closed,
             'actual_peak_gain':float(gain[a:b].max()),'zero_cost_peak_gain':float(ideal[a:b].max())}
        if covered:
            right=next(d for d in trace['playback_decisions'] if d['source_end']>b and d['played_cursor']<=b and d['source_start']<=b)
            r=replies[candidates[right['source_start'],right['source_end']]['request_id']]
            row.update(request_round_trip_ms=r['round_trip_us']/1000,service_ms=r['service_us']/1000,consumer_wait_ms=r['consumer_wait_us']/1000)
        rows.append(row)
    positives=[]
    for item in read(DATASET/'manifests/boundary-priority-v1.json')['saved'].values():
        for target in item['annotations']:
            if target['label']!='weaken':continue
            a,b=target['start']+960,target['end']-960
            assert b>a
            holes=[{'start_sec':(a+lo)/48000,'end_sec':(a+hi)/48000,'duration_ms':(hi-lo)/48}
                   for lo,hi in helpers.intervals(~union[a:b])]
            positives.append({'id':target['id'],'edge_guard_ms':20,'core_start_sec':a/48000,'core_end_sec':b/48000,
                'predicted_core_coverage':float(union[a:b].mean()),'actual_6db_core_coverage':float((gain[a:b]<=threshold).mean()),
                'zero_cost_6db_core_coverage':float((ideal[a:b]<=threshold).mean()),'prediction_holes':holes})
    report={'schema':'hearlo-render-deadline-feedback-audit-v1','feedback_sha256':sha(FEEDBACK),
        'feedback':{k:feedback[k] for k in ('filler','normal_content','transition','notes','position_sec')},
        'source_times_native_gain_exact':True,'recorded_gain_native_replay_exact':True,
        'short_gaps':len(rows),'categories':dict(Counter(r['category'] for r in rows)),
        'zero_cost_remaining_short_gaps':len(helpers.gaps(ideal)),'rows':rows,'reviewed_positive_cores':positives,
        'control_scope':'Same accepted intervals, zero computation/IPC at input availability before deferred render; not an achievable performance result or a deployable algorithm.',
        'per_gap_listening_confirmed':False,'unreviewed_audio_is_normal':False,'new_model_run':False,'new_training':False,
        'whole_recording_listened_assumed':False,'quality_accepted':False,'product_changed':False}
    save(HERE/'feedback-residual-audit.json',report)
    evidence=DATASET/'evidence/render-deadline-v1';evidence.mkdir(exist_ok=True)
    for path in [FEEDBACK,HERE/'full-listening.json',HERE/'protocol.json',HERE/'evaluation.json',HERE/'feedback-residual-audit.json']:
        preserve(evidence/path.name,path.read_bytes())
    resolution={'schema':'hearlo-render-deadline-listening-resolution-v1','feedback_sha256':sha(FEEDBACK),
        'feedback_file':str(FEEDBACK.relative_to(ROOT)),'source_zip_sha256':feedback['source_zip_sha256'],
        'package_sha256':feedback['package_sha256'],'audio_sha256':feedback['audio_sha256'],
        **{k:feedback[k] for k in ('filler','normal_content','transition','notes','position_sec')},
        'decision':'Partial perceived tremor improvement; residual filler unchanged and abruptness remains. Retain scheduling candidate, keep quality issue open; diagnose remaining late execution separately from prediction holes.',
        'residual_audit':str((HERE/'feedback-residual-audit.json').relative_to(ROOT)),
        'new_training_labels':False,'whole_recording_listened_assumed':False,'independent_blind_evaluation':False,
        'quality_accepted':False,'original_boundary_gate_failed':True}
    save(DATASET/'manifests/render-deadline-listening-v1.json',resolution)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
