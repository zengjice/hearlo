from pathlib import Path
import json
import hashlib
import subprocess

ROOT=Path('/Users/zengjice/Projects/hearlo')
HERE=Path(__file__).resolve().parent
signed=json.loads((HERE/'signed.json').read_text())
BUILD=Path(signed['app']).parent
OUT=Path('/Volumes/Inbox/Hearlo/experiments/instant-mute-build20-v1/native-replay')
OUT.mkdir(parents=True,exist_ok=False)
(HERE/'native-replay').symlink_to(OUT,target_is_directory=True)
source=ROOT/'build/reports/meeting-814eb3d6-smooth-v1/data/input-stereo48.f32'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(source)=='8cee399bd3b188aa6806e35c7de0054f62912e72dc8039666416e84fa2274adc'
probe=Path(signed['probe'])
assert sha(probe/'Contents/XPCServices/HearloDetector.xpc/Contents/Resources/qwen-head.onnx')=='68380223b4682f211a5d279763b800f48e8e598f5df121398c9933ec6b96c0c1'
args=[str(probe/'Contents/MacOS/HearloPlaybackReplay'),str(source),str(OUT/'gain48.f32'),str(OUT/'inference.json'),'mute','qwen-metal','--trace','960']
(HERE/'native-protocol.json').write_text(json.dumps({'command':args,'source_sha256':sha(source),'hardware_audio_used':False,'cloud_used':False},indent=2)+'\n')
with (OUT/'run.log').open('w') as log:result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT)
result.check_returncode()
j=json.loads((OUT/'inference.json').read_text())
assert j['input_frames48']==j['output_source_frames48']==5190720 and not j['failure']
assert j['backend']=='ggml-metal-f32' and j['requests']==j['completed']
assert not any(j[k] for k in ('timed_out','failed_requests','analysis_dropped48','analysis_skipped48','unmapped_spans'))
assert j['playback_decisions'] and all(d['gain_curve']=='instant' and d['release_frames48']==1 and d['requested_gain']==0 for d in j['playback_decisions'])
print({k:j[k] for k in ('accepted_spans','expired_spans','rejected_spans','backpressure_pauses','silence_pauses','fixed_output_delay_frames48')},flush=True)
