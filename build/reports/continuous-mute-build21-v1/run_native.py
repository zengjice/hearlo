from pathlib import Path
import json
import hashlib
import subprocess
import numpy as np
import soundfile as sf

ROOT=Path('/Users/zengjice/Projects/hearlo')
HERE=Path(__file__).resolve().parent
signed=json.loads((HERE/'signed.json').read_text())
OUT=Path('/Volumes/Inbox/Hearlo/experiments/continuous-mute-build21-v1/native-replay')
OUT.mkdir(parents=True,exist_ok=False)
(HERE/'native-replay').symlink_to(OUT,target_is_directory=True)
source=ROOT/'build/research/b20-frame-diagnosis-v1/data/source-stereo.f32'
original=ROOT/'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(original)=='4b9a37323082e35c9fa2b32208994fffa2083f8af053830f3148c79f12f56b5f'
pcm,rate=sf.read(original,dtype='float32',always_2d=True)
assert rate==48000 and pcm.shape==(5561280,2) and np.array_equal(pcm.reshape(-1),np.fromfile(source,dtype='<f4'))
probe=Path(signed['probe'])
assert sha(probe/'Contents/XPCServices/HearloDetector.xpc/Contents/Resources/qwen-head.onnx')=='68380223b4682f211a5d279763b800f48e8e598f5df121398c9933ec6b96c0c1'
args=[str(probe/'Contents/MacOS/HearloPlaybackReplay'),str(source),str(OUT/'gain48.f32'),str(OUT/'inference.json'),'mute','qwen-metal','--trace','960']
(HERE/'native-protocol.json').write_text(json.dumps({'command':args,'source_sha256':sha(source),'hardware_audio_used':False,'cloud_used':False,
    'scope':'Cold-start source-zero engineering replay; not the long-stream phase reconstruction used for human quality comparison'},indent=2)+'\n')
with (OUT/'run.log').open('w') as log:
    subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
j=json.loads((OUT/'inference.json').read_text())
assert j['input_frames48']==j['output_source_frames48']==5561280 and not j['failure']
assert j['backend']=='ggml-metal-f32' and j['requests']==j['completed']
assert not any(j[k] for k in ('timed_out','failed_requests','analysis_dropped48','analysis_skipped48','unmapped_spans','expired_spans','rejected_spans'))
assert j['playback_decisions'] and all(d['gain_curve']=='amplitude' and d['attack_frames48']==d['release_frames48']==144 and d['requested_gain']==0 for d in j['playback_decisions'])
print({k:j[k] for k in ('accepted_spans','expired_spans','rejected_spans','backpressure_pauses','silence_pauses','fixed_output_delay_frames48')},flush=True)
