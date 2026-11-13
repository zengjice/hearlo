from pathlib import Path
import subprocess

ROOT = Path('/Users/zengjice/Projects/hearlo')
HERE = Path(__file__).resolve().parent
BUILD = Path('/Volumes/Inbox/Hearlo/build/gravtice-onset-adapted-b22')
settings = {
    'CMAKE_BUILD_TYPE': 'RelWithDebInfo', 'HEARLO_BUILD_APP': 'ON', 'HEARLO_BUILD_DETECTOR': 'ON',
    'HEARLO_ACOUSTIC_MODEL_KIND': 'mfa-linear',
    'HEARLO_ACOUSTIC_MODEL_DIR': str(ROOT/'build/models/mfa-linear-trial-v1'),
    'HEARLO_GGML_LIBRARY_DIR': str(ROOT/'.cache/nemotron-native-v1/runtime/build/metal-asr/bin'),
    'HEARLO_GGML_ROOT': str(ROOT/'.cache/nemotron-native-v1/runtime/llama.cpp'),
    'HEARLO_KNF_ROOT': str(ROOT/'build/research/paraformer-streaming-v1/deps/kaldi_native_fbank'),
    'HEARLO_ONNXRUNTIME_ROOT': str(ROOT/'build/deps/onnxruntime-1.31.0'),
    'HEARLO_QWEN_MODEL_DIR': str(ROOT/'build/models/qwen-onset-adapted-b22')}
for name, args in [('configure',['cmake','-S',str(ROOT),'-B',str(BUILD),*[f'-D{k}={v}' for k,v in settings.items()]]),
                   ('build',['cmake','--build',str(BUILD),'-j','4']),
                   ('tests',['ctest','--test-dir',str(BUILD),'--output-on-failure','-j','2'])]:
    with (HERE/(name+'.log')).open('w') as log:
        result = subprocess.run(args,stdout=log,stderr=subprocess.STDOUT)
    print(name, result.returncode, flush=True)
    result.check_returncode()
