import shlex
import subprocess
import numpy as np
import onnx
import onnxruntime as ort
import torch
from support import *

def run(args,**kwargs):subprocess.run([str(a) for a in args],check=True,**kwargs)

def main():
    assert c.read(HERE/'evaluation.json')['limited_audition_gate_passed']
    OUT.mkdir(exist_ok=False);(HERE/'data').symlink_to(OUT,target_is_directory=True)
    model=OUT/'model';model.mkdir()
    torch.set_num_threads(1)
    class TwoHeads(torch.nn.Module):
        def __init__(self):
            super().__init__();self.old=c.engine.model(c.INITIAL);self.new=c.engine.model(PHASE/'model.npz')
        def forward(self,features):
            return torch.cat((self.old(features)['action'],self.new(features)['action']),dim=-1)
    graph=TwoHeads().eval().requires_grad_(False)
    with torch.inference_mode():
        torch.onnx.export(graph,torch.zeros(1,1024,30),model/'qwen-head.onnx',input_names=['features'],output_names=['logits'],
            dynamic_axes={'features':{2:'positions'},'logits':{1:'positions'}},opset_version=17,dynamo=False)
    exported=onnx.load(model/'qwen-head.onnx');onnx.checker.check_model(exported)
    count=sum(int(np.prod(v.dims)) for v in exported.graph.initializer)
    assert count==286096,count
    options=ort.SessionOptions();options.intra_op_num_threads=options.inter_op_num_threads=1
    session=ort.InferenceSession(str(model/'qwen-head.onnx'),options,providers=['CPUExecutionProvider'])
    jobs=[]
    for name,cache,_ in [*c.phase_rows(),('p05',c.phase_cache('p05'),23904)]:
        old=np.load(PHASE/(name+'-baseline-logits.npz'))['logits'] if name!='p05' else cache.rows[:,9:].reshape(-1,3,2)
        jobs.append((name,cache,old,np.load(PHASE/(name+'-logits.npz'))['logits']))
    jobs.append(('meeting',c.engine.Cache(HERE.parent/'meeting-primary-adaptation-v1/native/meeting'),
        np.load(c.PRIOR/'train-logits/meeting.npz')['logits'],np.load(PHASE/'train-logits/meeting.npz')['logits']))
    for r in c.read(ROOT/'datasets/2026-11-10-v1/manifests/qwen-exposed-dev.json')['contexts']:
        key=str(r['id']);jobs.append((key,c.engine.Cache(HERE.parent/f'meeting-primary-adaptation-v1/native/dev-{key}'),
            np.load(c.PRIOR/f'post-listening-dev-logits/{key}.npz')['logits'],np.load(PHASE/f'dev-logits/{key}.npz')['logits']))
    results=[]
    for key,cache,old,new in jobs:
        expected=np.concatenate((old,new),axis=-1);actual=np.empty_like(expected)
        for i,(first,last) in enumerate(zip(cache.calls,np.r_[cache.calls[1:],len(cache.rows)],strict=True)):
            x=cache.batch([i]).numpy()[:,:,:int(cache.meta[i,3])].copy()
            logits=session.run(None,{'features':x})[0].reshape(-1,4)
            actual[first:last]=logits[cache.rows[first:last,6:9].astype(int)]
        error=float(np.abs(actual-expected).max());assert error<1e-3,(key,error)
        for lo in [0,2]:
            assert np.array_equal(c.probabilities(actual[...,lo:lo+2])>=c.THRESHOLD,c.probabilities(expected[...,lo:lo+2])>=c.THRESHOLD),key
        assert np.array_equal(evaluation.accepted(cache,actual[...,:2],actual[...,2:]),evaluation.accepted(cache,old,new)),key
        results.append({'id':key,'queries':len(expected),'max_logit_error':error})
        print('verified',key,flush=True)
    save('export-verification.json',{'passed':True,'streams':len(results),'queries':sum(r['queries'] for r in results),
        'deployed_action_heads':2,'parameters':count,'rows':results,'head_sha256':c.sha(model/'qwen-head.onnx')})
    base=ROOT/'build/models/qwen-onset-adapted-b22'
    metadata=c.read(base/'qwen-model.json')
    for name in ['qwen-encoder.bin','qwen-frontend.bin','QWEN-NOTICES.txt']:
        run(['/bin/cp','-c',base/name,model/name]);assert c.sha(base/name)==c.sha(model/name)
    metadata.update(head_source_sha256=c.sha(c.INITIAL),continuation_head_source_sha256=c.sha(PHASE/'model.npz'),
        head_composition='Two frozen heads: original strict three-cell entry; adjacent continuation uses either head pair. One shared GPU encoder.',
        head_output_layout='old_keep, old_action, continuation_keep, continuation_action',
        deployed_action_heads=2,deployed_action_head_parameters=count,quality_accepted=False,
        posthoc_architecture=True,full_single_head_gates_passed=False,unseen_phase_boundary_gate_passed=False,
        files={p.name:c.sha(p) for p in model.iterdir() if p.suffix in ('.bin','.onnx')})
    (model/'qwen-model.json').write_text(__import__('json').dumps(metadata,indent=2)+'\n')
    build_runtime()

def build_runtime():
    assert c.read(HERE/'export-verification.json')['passed']
    model=OUT/'model'
    header=(ROOT/'Detector/Qwen/QwenDetector.hpp').read_text().replace('"../AcousticDecisionPolicy.hpp"','"'+str(ROOT/'Detector/AcousticDecisionPolicy.hpp')+'"')
    header=header.replace('one CPU action head','two CPU action heads')
    (HERE/'QwenDetector.hpp').write_text(header)
    code=(ROOT/'Detector/Qwen/QwenDetector.cpp').read_text()
    code=code.replace('        const auto* logits=output[0].GetTensorData<float>();',
        '        require(output[0].GetTensorTypeAndShapeInfo().GetShape()==std::vector<int64_t>({1,width,4,4}),"Invalid guarded head shape");\n        const auto* logits=output[0].GetTensorData<float>();')
    old='''            std::array<double,3> probabilities{};
            for(auto k=cell-2;k<=cell;++k) {
                const auto j=2*(index(k)-4*first);
                const double difference=double(logits[j+1])-double(logits[j]);
                require(std::isfinite(difference),"Non-finite Qwen output");
                probabilities[k-(cell-2)]=1/(1+std::exp(-difference));
            }
            frame.probability=confirmation_.observe(cell,probabilities);'''
    new='''            std::array<double,3> original{},continuation{};
            for(auto k=cell-2;k<=cell;++k) {
                const auto j=4*(index(k)-4*first);
                const double a=double(logits[j+1])-double(logits[j]);
                const double b=double(logits[j+3])-double(logits[j+2]);
                require(std::isfinite(a)&&std::isfinite(b),"Non-finite guarded Qwen output");
                original[k-(cell-2)]=1/(1+std::exp(-a));
                continuation[k-(cell-2)]=1/(1+std::exp(-b));
            }
            frame.probability=confirmation_.observe(cell,original,continuation);'''
    assert code.count(old)==1;code=code.replace(old,new);(HERE/'QwenDetector.cpp').write_text(code)
    service_main=(ROOT/'Detector/main.mm').read_text().replace('"Qwen/QwenDetector.hpp"','"QwenDetector.hpp"')
    service_main=service_main.replace('"../Shared/ProcessResourcesJSON.h"','"'+str(ROOT/'Shared/ProcessResourcesJSON.h')+'"')
    (HERE/'main.mm').write_text(service_main)
    ortdir=ROOT/'build/deps/onnxruntime-1.31.0'
    run(['/usr/bin/clang++','-std=c++17','-DACCELERATE_NEW_LAPACK','-O2','-arch','arm64','-mmacosx-version-min=14.0','-Wall','-Wextra','-Werror',
        '-I'+str(ROOT/'Detector'),'-I'+str(ortdir/'include'),'-c',HERE/'QwenDetector.cpp','-o',OUT/'QwenDetector.o'])
    run(['/usr/bin/ar','rcs',OUT/'libGuardedQwen.a',OUT/'QwenDetector.o',BUILD/'Detector/Qwen/CMakeFiles/HearloQwenMetal.dir/MetalEncoder.cpp.o'])
    flags={line.split(' = ',1)[0]:line.split(' = ',1)[1] for line in (BUILD/'Detector/CMakeFiles/HearloDetector.dir/flags.make').read_text().splitlines() if ' = ' in line}
    run(['/usr/bin/clang++',*shlex.split(flags['OBJCXX_DEFINES']),*shlex.split(flags['OBJCXX_INCLUDES']),*shlex.split(flags['OBJCXX_FLAGS']),'-c',HERE/'main.mm','-o',OUT/'main.o'])
    original=HERE.parent/'qwen-render-deadline-v1/data/HearloDeferredReplay.app';probe=OUT/'HearloGuardedReplay.app'
    run(['/bin/cp','-cR',original,probe]);service=probe/'Contents/XPCServices/HearloDetector.xpc'
    args=shlex.split((BUILD/'Detector/CMakeFiles/HearloDetector.dir/link.txt').read_text())
    replace={'CMakeFiles/HearloDetector.dir/main.mm.o':str(OUT/'main.o'),
        'HearloDetector.xpc/Contents/MacOS/HearloDetector':str(service/'Contents/MacOS/HearloDetector'),
        'Qwen/libHearloQwenMetal.a':str(OUT/'libGuardedQwen.a')}
    run([replace.get(a,a) for a in args],cwd=BUILD/'Detector')
    for name in ['qwen-head.onnx','qwen-model.json']:(service/'Contents/Resources'/name).write_bytes((model/name).read_bytes())
    for name in ['qwen-encoder.bin','qwen-frontend.bin']:assert c.sha(service/'Contents/Resources'/name)==c.sha(model/name)
    for path in [service,probe]:run(['codesign','--force','--sign','666AADDC7B21F861D8BA9A1885D7F797AA3B4B54','--timestamp=none','--options','runtime',path])
    run(['codesign','--verify','--deep','--strict',probe])
    finalize_runtime()

def finalize_runtime():
    import tempfile
    probe=OUT/'HearloGuardedReplay.app';model=OUT/'model'
    original=HERE.parent/'qwen-render-deadline-v1/data/HearloDeferredReplay.app'
    run(['codesign','--verify','--deep','--strict',probe])
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        copies=[]
        for i,app in enumerate([original,probe]):
            copy=Path(directory)/str(i);copy.write_bytes((app/'Contents/MacOS/HearloPlaybackReplay').read_bytes())
            run(['codesign','--remove-signature',copy]);copies.append(c.sha(copy))
        assert copies[0]==copies[1]
    save('runtime.json',{'probe':str(probe),'head_sha256':c.sha(model/'qwen-head.onnx'),'old_head_sha256':c.sha(c.INITIAL),
        'continuation_head_sha256':c.sha(PHASE/'model.npz'),'deployed_action_heads':2,'encoder_unchanged':True,
        'source_buffer_ms':100,'fixed_digital_delay_ms':120,'installed':False,'quality_accepted':False})

if __name__=='__main__':main()
