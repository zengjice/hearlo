import time
import numpy as np
import onnxruntime as ort
import experiment as e
from verify_guard import guarded


def main():
    folder=e.ROOT/'build/models/qwen-meeting-adapted-b16'
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(folder/'qwen-head.onnx'),options,providers=['CPUExecutionProvider'])
    baseline=ort.InferenceSession(str(e.ROOT/'build/models/qwen-metal-trial-v1/qwen-head.onnx'),options,providers=['CPUExecutionProvider'])
    keys=['meeting',*e.read(e.HERE/'dev-sources.json')['rows']]
    summaries=[];times=[];old_times=[]
    for key in keys:
        cache=e.Cache(key)
        if key=='meeting':
            with np.load(e.HERE/'guarded/meeting-logits.npz') as z:expected=z['logits']
        else:
            with np.load(cache.path/'focused-logits.npz') as z:adapted=z['logits']
            expected=guarded(cache.rows[:,9:].reshape(-1,3,2),adapted)
        actual=np.empty_like(expected);tail=np.r_[cache.calls[1:],len(cache.rows)]
        for i,(first,last) in enumerate(zip(cache.calls,tail)):
            x=cache.batch([i]).numpy()[:,:,:int(cache.meta[i,3])].copy()
            started=time.perf_counter_ns();output=session.run(None,{'features':x})[0].reshape(-1,2)
            times.append((time.perf_counter_ns()-started)/1e6)
            if key=='meeting':
                started=time.perf_counter_ns();baseline.run(None,{'features':x});old_times.append((time.perf_counter_ns()-started)/1e6)
            actual[first:last]=output[cache.rows[first:last,6:9].astype(int)]
        error=float(np.max(np.abs(actual-expected)));assert error<1e-3,(key,error)
        assert np.array_equal(e.probabilities(actual)>=e.THRESHOLD,e.probabilities(expected)>=e.THRESHOLD),key
        assert not np.any((e.probabilities(actual)>=e.THRESHOLD)&(e.probabilities(cache.rows[:,9:].reshape(-1,3,2))<e.THRESHOLD))
        summaries.append({'context':key,'rows':len(actual),'calls':len(cache.calls),'max_abs_logit_error':error,'decision_mismatches':0})
        print(key,'export parity passed',flush=True)
    e.save('guarded/export-verification.json',{'passed':True,'contexts':len(keys),'rows':summaries,
        'head_cpu_ms':{'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95)),'max':float(max(times))},
        'old_head_meeting_cpu_ms':{'p50':float(np.percentile(old_times,50)),'p95':float(np.percentile(old_times,95))},
        'full_pipeline_latency':False,'head_sha256':e.sha(folder/'qwen-head.onnx')})


if __name__=='__main__':main()
