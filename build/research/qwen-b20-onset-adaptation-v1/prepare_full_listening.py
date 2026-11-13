from pathlib import Path
import hashlib
import json
import numpy as np
import soundfile as sf

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def read(path):return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

old=read(HERE/'listening.json');training=read(HERE/'training-result.json')
assert training['completed'] and sha(HERE/'model.npz')==training['model_sha256']==old['model_sha256']
files={'original':ROOT/'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav',
       'baseline':HERE.parent/'b20-frame-diagnosis-v1/data/candidate.wav',
       'candidate':HERE/'data/candidate.wav'}
expected={'original':old['source_sha256'],'baseline':old['baseline_audio_sha256'],'candidate':old['candidate_audio_sha256']}
rows={}
for name,path in files.items():
    info=sf.info(path);assert info.frames==5561280 and info.samplerate==48000 and info.channels==2
    assert sha(path)==expected[name]
    rows[name]={'path':str(path.relative_to(ROOT)),'sha256':expected[name],'frames':info.frames,'sample_rate':info.samplerate,'channels':info.channels}
source,sr=sf.read(files['original'],dtype='float32',always_2d=True)
candidate,cr=sf.read(files['candidate'],dtype='float32',always_2d=True)
gain=np.fromfile(HERE/'data/candidate-gain48.f32',dtype='<f4')
assert sr==cr==48000 and np.array_equal(source*gain[:,None],candidate)
recording=read(ROOT/'build/reports/meeting-07b63f3c-b20-v1/listen/recording.json')
manifest={'schema':'hearlo-onset-full-audition-v1','duration_sec':115.86,'audio':rows,
    'segments':[{'index':s['index'],'start_sec':s['start_sec'],'end_sec':s['end_sec']} for s in recording['segments']],
    'model_sha256':old['model_sha256'],'source_zip_sha256':old['source_zip_sha256'],
    'candidate_policy':{'model':'Qwen audio encoder plus newly adapted single action head','confirmation':'strict-entry-adjacent-pair-v1','processing':'mute','attack_ms':3,'release_ms':3,'source_buffer_ms':100},
    'source_pcm_times_native_gain_exact':True,'audio_reused_without_changes':True,'new_training_or_encoder_run':False,
    'normalization':False,'duration_changed':False,'trained_on_this_source':True,'independent_blind_evaluation':False,
    'training_gate_passed':False,'product_changed':False,
    'scope':'Full locally reconstructed source stream, frozen original reply-consumption times. First six seconds lack preceding recording context; not a new live-product timing measurement.'}
path=HERE/'full-listening.json'
with path.open('x') as f:json.dump(manifest,f,ensure_ascii=False,indent=2);f.write('\n')
html=HERE/'full.html';text=html.read_text();assert text.count('__PACKAGE_SHA__')==1
html.write_text(text.replace('__PACKAGE_SHA__',sha(path)))
(HERE/'full-script.js').write_text(html.read_text().split('<script>',1)[1].split('</script>',1)[0])
print(json.dumps({'duration_sec':115.86,'frames':5561280,'tracks':3,'new_audio_copies':0,'package_sha256':sha(path)}),flush=True)
