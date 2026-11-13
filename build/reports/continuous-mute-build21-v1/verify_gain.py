from pathlib import Path
import collections
import ctypes
import hashlib
import json
import numpy as np
import soundfile as sf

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

def replay(lib,decisions,n,gain=0,qwen=1):
    events=collections.defaultdict(list);mask=np.zeros(n,bool)
    for d in decisions:
        assert d['captured_cursor']%960==0
        events[d['captured_cursor']].append(d)
        mask[max(0,d['source_start'],d['played_cursor']):min(n,d['source_end'])]=True
    ctx=lib.hearlo_replay_create(48000,4800,720,1440);assert ctx
    one=np.ones(960,np.float32);out=np.empty(960,np.float32);result=np.ones(n,np.float32);consumed=0
    try:
        for cursor in range(0,n+4800,960):
            for d in events.get(cursor,[]):
                assert lib.hearlo_replay_submit_for_model(ctx,d['source_start'],d['source_end'],gain,qwen)
                consumed+=1
            lib.hearlo_replay_process(ctx,one.ctypes.data_as(ptr),out.ctypes.data_as(ptr),960)
            a,b=max(0,cursor-4800),min(n,cursor-4800+960)
            if b>a:result[a:b]=out[a-cursor+4800:b-cursor+4800]
    finally:lib.hearlo_replay_destroy(ctx)
    assert consumed==len(decisions)
    return result,mask

def main():
    new=library('gravtice-continuous-mute-b21');old=library('gravtice-instant-mute-b20')
    reference=json.loads((ROOT/'build/reports/full-recording-build18-v1/native-replay/inference.json').read_text())
    rows=[]
    for qwen in (0,1):
        for strength,gain in [('gentle',float(np.float32(10**(-9/20)))),('strong',reference['playback_decisions'][0]['requested_gain'])]:
            a,_=replay(old,reference['playback_decisions'],reference['input_frames48'],gain,qwen)
            b,_=replay(new,reference['playback_decisions'],reference['input_frames48'],gain,qwen)
            assert np.array_equal(a,b)
            rows.append({'qwen':bool(qwen),'strength':strength,'max_error':0})
    research=ROOT/'build/research/b20-frame-diagnosis-v1'
    commands=json.loads((research/'continuation-commands.json').read_text())['candidate']
    actual,mask=replay(new,commands,5561280)
    source,rate=sf.read(ROOT/'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav',dtype='float32',always_2d=True)
    expected,sr=sf.read(research/'data/candidate.wav',dtype='float32',always_2d=True)
    assert rate==sr==48000 and np.array_equal(source*actual[:,None],expected)
    assert np.all(actual[~mask]==1) and np.any(actual==0) and np.any((actual>0)&(actual<1))
    result={'passed':True,'non_mute_same_command_envelopes_unchanged':rows,
            'full_audition_pcm_exact':True,'audition_frames':len(actual),
            'audition_sha256':hashlib.sha256((research/'data/candidate.wav').read_bytes()).hexdigest(),
            'outside_accepted_intervals_changed_frames':int((actual[~mask]!=1).sum()),
            'source_buffer_ms':100,'mute_attack_ms':3,'mute_release_ms':3}
    native=HERE/'native-replay/inference.json'
    if native.exists():
        trace=json.loads(native.read_text());gain=np.fromfile(HERE/'native-replay/gain48.f32',dtype='<f4')
        assert not trace['failure'] and trace['backend']=='ggml-metal-f32' and trace['processing_strength']=='mute'
        assert trace['requests']==trace['completed'] and trace['input_frames48']==trace['output_source_frames48']==5561280
        assert not any(trace[k] for k in ('timed_out','failed_requests','analysis_dropped48','analysis_skipped48','unmapped_spans','expired_spans','rejected_spans'))
        assert trace['playback_decisions'] and all(d['gain_curve']=='amplitude' and d['attack_frames48']==d['release_frames48']==144 and d['requested_gain']==0 for d in trace['playback_decisions'])
        expected,mask=replay(new,trace['playback_decisions'],len(gain))
        assert np.array_equal(gain,expected) and np.all(gain[~mask]==1)
        timing=np.array([row['round_trip_us']/1000 for row in trace['reply_timings']])
        result['native_product']={'frames':len(gain),'duration_sec':len(gain)/48000,'commands':len(trace['playback_decisions']),
            'fixed_arrival_gain_exact':True,'outside_interval_changes':0,'request_round_trip_p95_ms':float(np.percentile(timing,95)),
            **{k:trace[k] for k in ('requests','completed','backpressure_pauses','silence_pauses','fixed_output_delay_frames48','stereo_error_max')}}
    (HERE/'gain-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
