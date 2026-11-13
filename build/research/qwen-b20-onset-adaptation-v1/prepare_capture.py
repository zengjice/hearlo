import subprocess
import common as c

def main():
    assert c.sha(c.INITIAL)=='703fb6a8c990a05b5fc54157b995efe5974a33d9244b0c674c57355c0ed0c7e1'
    source=c.ROOT/'Detector/Qwen/QwenDetector.cpp'
    text=source.read_text()
    declaration='\nvoid captureFeatures(int64_t,int64_t,int64_t,const std::vector<float>&,const std::vector<int64_t>&,const std::vector<int64_t>&,const float*);\n'
    anchor='        const auto* logits=output[0].GetTensorData<float>();'
    assert text.count(anchor)==text.count('namespace hearlo {')==1
    text=text.replace('namespace hearlo {',declaration+'namespace hearlo {',1)
    text=text.replace(anchor,anchor+'\n        std::vector<int64_t> selectedIndices;\n        for(auto cell:cells) for(auto k=cell-2;k<=cell;++k) selectedIndices.push_back(index(k)-4*first);\n        ::captureFeatures(end,first,width,features,cells,selectedIndices,logits);',1)
    c.OUT.mkdir(exist_ok=False);(c.HERE/'data').symlink_to(c.OUT,target_is_directory=True)
    captured=c.HERE/'QwenDetectorCapture.cpp';captured.write_text(text)
    input_file=c.ROOT/'build/reports/continuous-mute-build21-v1/data/analysis-aligned16.f32'
    assert c.sha(input_file)=='40142ed8adfb35486036910012208dd404bd17c56b4cd45f631a8fec47a1f748'
    manifest=c.HERE/'capture.tsv';manifest.write_text(f'b20\tanalysis16\t{input_file}\n')
    prior=c.HERE.parent/'meeting-primary-adaptation-v1'
    ort=c.ROOT/'build/deps/onnxruntime-1.31.0';ggml=c.ROOT/'.cache/nemotron-native-v1/runtime/build/metal-asr/bin'
    args=['/usr/bin/c++','-std=c++17','-O2','-arch','arm64','-mmacosx-version-min=14.0','-DACCELERATE_NEW_LAPACK','-Wall','-Wextra','-Werror',
          '-I'+str(c.ROOT/'Detector/Qwen'),'-I'+str(c.ROOT/'AudioCore/include'),'-I'+str(ort/'include'),
          str(prior/'capture.cpp'),str(captured),str(c.BUILD/'Detector/Qwen/CMakeFiles/HearloQwenMetal.dir/MetalEncoder.cpp.o'),str(c.BUILD/'libHearloAudioCore.a'),
          str(ort/'lib/libonnxruntime.1.dylib'),str(ggml/'libggml-metal.0.dylib'),str(ggml/'libggml-base.0.dylib'),'-framework','Accelerate',
          '-Wl,-rpath,'+str(ort/'lib'),'-Wl,-rpath,'+str(ggml),'-o',str(c.OUT/'capture')]
    subprocess.run(args,check=True)
    model=c.BUILD/'Hearlo.app/Contents/Helpers/HearloAudioProbe.app/Contents/XPCServices/HearloDetector.xpc/Contents/Resources'
    command=[str(c.OUT/'capture'),str(model),str(manifest),str(c.OUT/'native')]
    c.save('capture-protocol.json',{'command':command,'build_command':args,'input_sha256':c.sha(input_file),
        'source_sha256':{str(p.relative_to(c.ROOT)):c.sha(p) for p in (source,captured,prior/'capture.cpp',c.HERE/'PLAN.md',c.HERE/'common.py')},
        'model_sha256':{name:c.sha(model/name) for name in ('qwen-encoder.bin','qwen-head.onnx','qwen-frontend.bin')},
        'phase':15595,'source_clock_shift':c.new_clock(),'new_encoder_runs':1,'cloud_used':False,'hardware_audio_used':False})
    with (c.HERE/'capture.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    c.save('capture-completed.json',{'completed':True,'new_encoder_runs':1})
    print('Native feature capture completed.',flush=True)

if __name__=='__main__':main()
