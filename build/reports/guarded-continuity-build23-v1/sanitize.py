from pathlib import Path
import os
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BUILD=Path('/Volumes/Inbox/Hearlo/build/guarded-continuity-b23-sanitize')
commands=[('sanitize-configure',['cmake','-S',str(ROOT),'-B',str(BUILD),'-DCMAKE_BUILD_TYPE=Debug','-DHEARLO_SANITIZE=ON']),
          ('sanitize-build',['cmake','--build',str(BUILD),'--target','audio-core-tests','detector-pipeline-tests','effect-sample-tests','qwen-confirmation-tests','playback-detection-tests','-j','4']),
          ('sanitize',['ctest','--test-dir',str(BUILD),'--output-on-failure','-R','^(audio-core|detector-pipeline|effect-sample|qwen-confirmation|playback-detection)$'])]
env=dict(os.environ,ASAN_OPTIONS='detect_leaks=0',UBSAN_OPTIONS='halt_on_error=1')
for name,args in commands:
    with (HERE/(name+'.log')).open('w') as log:
        result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,env=env)
    print(name,result.returncode,flush=True);result.check_returncode()
