import numpy as np
from support import *

def main():
    replay=c.module('guard_gain',ROOT/'build/reports/continuous-mute-build21-v1/verify_gain.py')
    helper=c.module('guard_gap',ROOT/'build/reports/onset-adapted-build22-v1/analyze_saved_feedback.py')
    lib=replay.library('gravtice-onset-adapted-b22');results={};traces={}
    for name,path in [('baseline',HERE.parent/'qwen-render-deadline-v1/data/native-replay'),('candidate',OUT/'native-replay')]:
        trace=c.read(path/'inference.json');traces[name]=trace
        assert not trace['failure'] and trace['requests']==trace['completed']==5793
        assert trace['input_frames48']==trace['output_source_frames48']==5561280 and trace['fixed_output_delay_frames48']==5760
        assert trace['render_defer_ms']==10 and trace['render_margin_min_ms']>0
        assert not any(trace[k] for k in ['timed_out','failed_requests','analysis_dropped48','analysis_skipped48','unmapped_spans','expired_spans','rejected_spans'])
        actual=np.fromfile(path/'gain48.f32',dtype='<f4');expected,allowed=replay.replay(lib,trace['playback_decisions'],5561280)
        assert np.array_equal(actual,expected) and np.all(actual[~allowed]==1)
        slope=float(np.abs(np.diff(actual)).max());assert slope<=1.5/144+1e-6
        gaps=helper.gaps(actual);targets=[]
        for t in c.targets():
            a,b=t['start'],t['end'];deep=actual[a:b]<=10**(-6/20);core=actual[a+960:b-960]<=10**(-6/20)
            holes=helper.intervals(~core)
            targets.append({'id':t['id'],'full_6db_coverage':float(deep.mean()),'core_6db_coverage':float(core.mean()),
                            'longest_core_recovery_ms':max((end-start)/48 for start,end in holes) if holes else 0})
        results[name]={'commands':len(trace['playback_decisions']),'short_gaps':len(gaps),'five_ms_gaps':sum(b-a==240 for a,b in gaps),
            'short_gap_duration_ms':sum(b-a for a,b in gaps)/48,'target_rows':targets,
            'p95_ms':float(np.percentile([r['round_trip_us']/1000 for r in trace['reply_timings']],95)),
            'render_margin_min_ms':trace['render_margin_min_ms'],'gain_exact':True,'max_gain_step':slope}
    cache=c.phase_cache('p0');old=np.load(PHASE/'p0-baseline-logits.npz')['logits'];new=np.load(PHASE/'p0-logits.npz')['logits']
    predicted=[(int((r[5]-2)*960-96),int(r[5]*960-96)) for r in cache.rows[evaluation.accepted(cache,old,new)]]
    native=[(r['source_start'],r['source_end']) for r in traces['candidate']['playback_decisions']]
    assert predicted==native,(len(predicted),len(native))
    before=results['baseline']['target_rows'];after=results['candidate']['target_rows'];gates=c.read(HERE/'native-protocol.json')['gates']
    checks={'ordered_native_decisions_match':True,'third_full_coverage':after[2]['full_6db_coverage']>=gates['third_full_6db_min'],
        'first_target_retained':after[0]['full_6db_coverage']>=before[0]['full_6db_coverage'],
        'second_target_within_one_percentage_point':after[1]['full_6db_coverage']>=before[1]['full_6db_coverage']-gates['second_full_6db_max_regression']}
    save('native-verification.json',{'passed':all(checks.values()),'checks':checks,'results':results,'source_buffer_ms':100,
        'digital_fixed_output_delay_ms':120,'independent_evaluation':False,'quality_accepted':False,'hardware_worker_integrated':False})
    print({'checks':checks,'results':results},flush=True)

if __name__=='__main__':main()
