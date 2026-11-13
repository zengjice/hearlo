"""Instrument a research copy of product code; the product source stays untouched."""
from pathlib import Path
import hashlib
import json
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
source=ROOT/'Detector/Qwen/QwenDetector.cpp'
text=source.read_text()
declaration='\nvoid captureFeatures(int64_t,int64_t,int64_t,const std::vector<float>&,const std::vector<int64_t>&,const std::vector<int64_t>&,const float*);\n'
anchor='        const auto* logits=output[0].GetTensorData<float>();'
assert text.count(anchor)==1 and text.count('namespace hearlo {')==1
text=text.replace('namespace hearlo {',declaration+'namespace hearlo {',1)
text=text.replace(anchor,anchor+'''\n        std::vector<int64_t> selectedIndices;
        for (auto cell:cells) for (auto k=cell-2;k<=cell;++k) selectedIndices.push_back(index(k)-4*first);
        ::captureFeatures(end,first,width,features,cells,selectedIndices,logits);''',1)
captured=HERE/'QwenDetectorCapture.cpp';captured.write_text(text)
ggml=ROOT/'.cache/nemotron-native-v1/runtime/build/metal-asr/bin'
ort=ROOT/'build/deps/onnxruntime-1.31.0'
metal=ROOT/'build/gravtice-envelope-b15/Detector/Qwen/CMakeFiles/HearloQwenMetal.dir/MetalEncoder.cpp.o'
args=['/usr/bin/c++','-std=c++17','-O2','-arch','arm64','-mmacosx-version-min=14.0','-DACCELERATE_NEW_LAPACK',
      '-I'+str(ROOT/'Detector/Qwen'),'-I'+str(ROOT/'AudioCore/include'),'-I'+str(ort/'include'),
      str(HERE/'capture.cpp'),str(captured),str(metal),str(ROOT/'build/gravtice-envelope-b15/libHearloAudioCore.a'),
      str(ort/'lib/libonnxruntime.1.dylib'),str(ggml/'libggml-metal.0.dylib'),str(ggml/'libggml-base.0.dylib'),
      '-framework','Accelerate','-Wl,-rpath,'+str(ort/'lib'),'-Wl,-rpath,'+str(ggml),'-o',str(HERE/'capture')]
subprocess.run(args,check=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
(HERE/'capture-build.json').write_text(json.dumps({'command':args,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [source,ROOT/'Detector/Qwen/QwenDetector.hpp',ROOT/'Detector/Qwen/MetalEncoder.cpp',ROOT/'AudioCore/AnalysisFeed.cpp',ROOT/'AudioCore/AnalysisResampler.cpp',HERE/'capture.cpp',captured,HERE/'capture']},'product_source_changed':False},indent=2)+'\n')
