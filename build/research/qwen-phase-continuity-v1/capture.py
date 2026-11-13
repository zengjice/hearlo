"""Capture current F32 native features at two real stream origins; preserve all source clocks."""
import subprocess
import numpy as np
import common as c

def main():
    assert c.sha(c.INITIAL)=='44f7285c45ca82b866495d72d60f502f29abaf3e3fa3e67e5d6471f8b0d251df'
    c.OUT.mkdir(exist_ok=False);(c.HERE/'data').symlink_to(c.OUT,target_is_directory=True)
    build=c.ROOT/'build/gravtice-onset-adapted-b22'
    if not build.exists():build=c.Path('/Volumes/Inbox/Hearlo/build/gravtice-onset-adapted-b22')
    source=c.ROOT/'Detector/Qwen/QwenDetector.cpp';text=source.read_text()
    declaration='\nvoid captureFeatures(int64_t,int64_t,int64_t,const std::vector<float>&,const std::vector<int64_t>&,const std::vector<int64_t>&,const float*);\n'
    anchor='        const auto* logits=output[0].GetTensorData<float>();'
    assert text.count(anchor)==1
    text=text.replace('namespace hearlo {',declaration+'namespace hearlo {',1)
    text=text.replace(anchor,anchor+'\n        std::vector<int64_t> selectedIndices;\n        for(auto cell:cells) for(auto k=cell-2;k<=cell;++k) selectedIndices.push_back(index(k)-4*first);\n        ::captureFeatures(end,first,width,features,cells,selectedIndices,logits);',1)
    captured=c.HERE/'QwenCapture.cpp';captured.write_text(text)
    driver=c.HERE.parent/'meeting-primary-adaptation-v1/capture.cpp'
    ort=c.ROOT/'build/deps/onnxruntime-1.31.0';ggml=c.ROOT/'.cache/nemotron-native-v1/runtime/build/metal-asr/bin'
    args=['/usr/bin/c++','-std=c++17','-O2','-arch','arm64','-mmacosx-version-min=14.0','-DACCELERATE_NEW_LAPACK','-Wall','-Wextra','-Werror',
        '-I'+str(c.ROOT/'Detector/Qwen'),'-I'+str(c.ROOT/'AudioCore/include'),'-I'+str(ort/'include'),str(driver),str(captured),
        str(build/'Detector/Qwen/CMakeFiles/HearloQwenMetal.dir/MetalEncoder.cpp.o'),str(build/'libHearloAudioCore.a'),
        str(ort/'lib/libonnxruntime.1.dylib'),str(ggml/'libggml-metal.0.dylib'),str(ggml/'libggml-base.0.dylib'),
        '-framework','Accelerate','-Wl,-rpath,'+str(ort/'lib'),'-Wl,-rpath,'+str(ggml),'-o',str(c.OUT/'capture')]
    subprocess.run(args,check=True)
    pcm=c.ROOT/'build/research/b20-frame-diagnosis-v1/data/source-stereo.f32'
    assert c.sha(pcm)=='10850530da45c6301f087a47bf7b8e7602df859ff21e630ea38bb1158fa56b1a'
    c.save('capture-protocol.json',{'source_sha256':c.sha(pcm),'current_head_sha256':c.sha(c.INITIAL),'build_command':args,
        'capture_source_sha256':c.sha(captured),'training_origins_seconds':[0,1],'retained_original_phase':True,
        'heldout_origin_seconds':0.5,'heldout_not_captured_until_train_gates_pass':True,
        'scope':'Actual causal 16k AnalysisFeed PCM, F32 native encoder; crop 1 second of real preceding audio to change the detector origin. No future audio or synthetic padding is added.',
        'new_training_started':False,'cloud_used':False,'hardware_used':False})
    for name,fmt,path in [('p0','stereo48',pcm),('p1','analysis16',c.OUT/'p1-input.f32')]:
        if name=='p1':np.fromfile(c.OUT/'native/p0/analysis16.f32',dtype='<f4')[16000:].tofile(path)
        manifest=c.HERE/(name+'.tsv');manifest.write_text(f'{name}\t{fmt}\t{path}\n')
        with (c.HERE/(name+'-capture.log')).open('w') as log:
            subprocess.run([str(c.OUT/'capture'),str(c.ROOT/'build/models/qwen-onset-adapted-b22'),str(manifest),str(c.OUT/'native')],stdout=log,stderr=subprocess.STDOUT,check=True)
        print(name,'native feature capture complete',flush=True)
    c.save('capture-completed.json',{'completed':True,'native_streams':2})

if __name__=='__main__':main()
