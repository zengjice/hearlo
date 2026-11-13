import subprocess
import numpy as np
import onnx
import onnxruntime as ort
import common as c

def main():
    assert all(c.read(c.HERE/(stage+'-evaluation.json'))['passed'] for stage in ['train','dev','heldout'])
    model=c.OUT/'model'
    with (c.HERE/'export.log').open('w') as log:
        subprocess.run([str(c.ROOT/'.venv/bin/python'),str(c.ROOT/'Tools/QwenTrial/export_adapted.py'),
            '--base-model',str(c.ROOT/'build/models/qwen-onset-adapted-b22'),'--original-head',str(c.INITIAL),
            '--adapted-head',str(c.HERE/'model.npz'),'--training-result',str(c.HERE/'training-result.json'),
            '--composition','single','--output',str(model)],stdout=log,stderr=subprocess.STDOUT,check=True)
    graph=onnx.load(model/'qwen-head.onnx');onnx.checker.check_model(graph)
    assert sum(int(np.prod(v.dims)) for v in graph.graph.initializer)==143048
    options=ort.SessionOptions();options.intra_op_num_threads=options.inter_op_num_threads=1
    session=ort.InferenceSession(str(model/'qwen-head.onnx'),options,providers=['CPUExecutionProvider'])
    jobs=[(name,cache,c.HERE/(name+'-logits.npz')) for name,cache,_ in c.phase_rows()]
    jobs.append(('p05',c.phase_cache('p05'),c.HERE/'p05-logits.npz'))
    jobs.append(('meeting',c.engine.Cache(c.HERE.parent/'meeting-primary-adaptation-v1/native/meeting'),c.HERE/'train-logits/meeting.npz'))
    for r in c.read(c.ROOT/'datasets/2026-11-10-v1/manifests/qwen-exposed-dev.json')['contexts']:
        jobs.append((str(r['id']),c.engine.Cache(c.HERE.parent/f"meeting-primary-adaptation-v1/native/dev-{r['id']}"),c.HERE/f"dev-logits/{r['id']}.npz"))
    results=[]
    for key,cache,file in jobs:
        expected=np.load(file)['logits'];actual=np.empty_like(expected)
        for i,(first,last) in enumerate(zip(cache.calls,np.r_[cache.calls[1:],len(cache.rows)],strict=True)):
            x=cache.batch([i]).numpy()[:,:,:int(cache.meta[i,3])].copy()
            logits=session.run(None,{'features':x})[0].reshape(-1,2)
            actual[first:last]=logits[cache.rows[first:last,6:9].astype(int)]
        error=float(np.abs(actual-expected).max());assert error<1e-3,(key,error)
        assert np.array_equal(c.probabilities(actual)>=c.THRESHOLD,c.probabilities(expected)>=c.THRESHOLD),key
        assert np.array_equal(c.accepted(cache,actual),c.accepted(cache,expected)),key
        results.append({'id':key,'queries':len(expected),'max_logit_error':error})
    c.save('export-verification.json',{'passed':True,'streams':len(results),'queries':sum(r['queries'] for r in results),
        'single_head_parameters':143048,'rows':results,'head_sha256':c.sha(model/'qwen-head.onnx')})
    original=c.HERE.parent/'qwen-render-deadline-v1/data/HearloDeferredReplay.app';probe=c.OUT/'HearloPhaseReplay.app'
    subprocess.run(['/bin/cp','-cR',str(original),str(probe)],check=True)
    service=probe/'Contents/XPCServices/HearloDetector.xpc'
    for name in ['qwen-head.onnx','qwen-model.json']:
        destination=service/'Contents/Resources'/name
        destination.write_bytes((model/name).read_bytes())
    for name in ['qwen-encoder.bin','qwen-frontend.bin']:
        assert c.sha(service/'Contents/Resources'/name)==c.sha(model/name)
    for path in [service,probe]:
        subprocess.run(['codesign','--force','--sign','666AADDC7B21F861D8BA9A1885D7F797AA3B4B54','--timestamp=none','--options','runtime',str(path)],check=True)
    subprocess.run(['codesign','--verify','--deep','--strict',str(probe)],check=True)
    assert c.sha(probe/'Contents/MacOS/HearloPlaybackReplay')==c.sha(original/'Contents/MacOS/HearloPlaybackReplay')
    c.save('runtime.json',{'probe':str(probe),'head_sha256':c.sha(model/'qwen-head.onnx'),'model_sha256':c.sha(c.HERE/'model.npz'),
        'runtime_and_encoder_unchanged':True,'source_buffer_ms':100,'fixed_digital_delay_ms':120,'installed':False})
    print('Export parity and signed isolated runtime ready',flush=True)

if __name__=='__main__':main()
