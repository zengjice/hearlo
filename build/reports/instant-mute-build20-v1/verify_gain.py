from pathlib import Path
import collections,ctypes,json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ptr=ctypes.POINTER(ctypes.c_float)
def library(name):
    lib=ctypes.CDLL('/Volumes/Inbox/Hearlo/build/'+name+'/libHearloReplayCore.dylib')
    lib.hearlo_replay_create.argtypes=[ctypes.c_uint32]*4;lib.hearlo_replay_create.restype=ctypes.c_void_p
    lib.hearlo_replay_destroy.argtypes=[ctypes.c_void_p]
    lib.hearlo_replay_process.argtypes=[ctypes.c_void_p,ptr,ptr,ctypes.c_uint32]
    lib.hearlo_replay_submit_for_model.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_uint64,ctypes.c_float,ctypes.c_int]
    lib.hearlo_replay_submit_for_model.restype=ctypes.c_int
    return lib

def replay(lib,trace,force_gain=None,qwen=1):
    n=trace['input_frames48'];events=collections.defaultdict(list);mask=np.zeros(n,bool)
    for d in trace['playback_decisions']:
        assert d['status']=='accepted' and d['epoch']==d['revision']==1
        assert d['captured_cursor']%960==0
        events[d['captured_cursor']].append(d)
        mask[max(0,d['source_start'],d['played_cursor']):min(n,d['source_end'])]=True
    ctx=lib.hearlo_replay_create(48000,4800,720,1440);assert ctx
    one=np.ones(960,np.float32);out=np.empty(960,np.float32);gain=np.ones(n,np.float32)
    try:
        for cursor in range(0,n+4800,960):
            for d in events.get(cursor,[]):
                g=d['requested_gain'] if force_gain is None else force_gain
                assert lib.hearlo_replay_submit_for_model(ctx,d['source_start'],d['source_end'],g,qwen)
            lib.hearlo_replay_process(ctx,one.ctypes.data_as(ptr),out.ctypes.data_as(ptr),960)
            a,b=max(0,cursor-4800),min(n,cursor-4800+960)
            if b>a:gain[a:b]=out[a-cursor+4800:b-cursor+4800]
    finally:lib.hearlo_replay_destroy(ctx)
    return gain,mask

old=library('gravtice-diagnostic-restart-b19');new=library('gravtice-instant-mute-b20')
reference=json.loads((ROOT/'build/reports/full-recording-build18-v1/native-replay/inference.json').read_text())
rows=[]
for qwen in (0,1):
    for strength,gain in [('gentle',np.float32(10**(-9/20))),('strong',reference['playback_decisions'][0]['requested_gain'])]:
        a,_=replay(old,reference,float(gain),qwen);b,_=replay(new,reference,float(gain),qwen)
        assert np.array_equal(a,b)
        rows.append({'qwen':bool(qwen),'strength':strength,'frames':len(a),'max_error':float(np.max(np.abs(a-b)))})
static,mask=replay(new,reference,0)
assert np.all(static[mask]==0) and np.all(static[~mask]==1)
trace=json.loads((HERE/'native-replay/inference.json').read_text())
assert not trace['failure'] and trace['backend']=='ggml-metal-f32' and trace['processing_strength']=='mute'
assert trace['requests']==trace['completed'] and trace['input_frames48']==trace['output_source_frames48']==5190720
assert not any(trace[k] for k in ('timed_out','failed_requests','analysis_dropped48','analysis_skipped48','unmapped_spans','expired_spans','rejected_spans'))
assert all(d['gain_curve']=='instant' and d['requested_gain']==0 for d in trace['playback_decisions'])
actual=np.fromfile(HERE/'native-replay/gain48.f32',dtype='<f4')
expected,native_mask=replay(new,trace)
assert np.array_equal(actual,expected)
assert np.any(actual==0) and np.all(actual[native_mask]==0) and np.all(actual[~native_mask]==1)
timing=np.array([row['round_trip_us']/1000 for row in trace['reply_timings']])
result={'passed':True,'presets_unchanged_from_build19':rows,'same_commands_instant_mute':{
    'zero_gain_frames':int(np.sum(static==0)),'outside_interval_changed_frames':int(np.sum(static[~mask]!=1))},
    'native_product':{'seconds':len(actual)/48000,'accepted_commands':trace['accepted_spans'],
        'zero_gain_frames':int(np.sum(actual==0)),'zero_gain_seconds':float(np.sum(actual==0)/48000),
        'intermediate_gain_frames':int(np.sum((actual>0)&(actual<1))),
        'outside_interval_changed_frames':int(np.sum(actual[~native_mask]!=1)),
        'fixed_arrival_replay_max_error':float(np.max(np.abs(actual-expected))),
        'request_round_trip_p95_ms':float(np.percentile(timing,95)),
        **{k:trace[k] for k in ('requests','completed','backpressure_pauses','silence_pauses','fixed_output_delay_frames48','stereo_error_max')}},
    'source_buffer_ms':100,'human_listening_accepted':False,'physical_latency_measured':False,'training_this_turn':False}
(HERE/'gain-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
