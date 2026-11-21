import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
from replay import ASSETS, BASE, HERE, intervals

folder=HERE/'listen'
folder.mkdir(exist_ok=True)
manifest=json.loads((BASE/'listen/manifest.json').read_text())
source_file=ASSETS/(manifest['meeting']+'.wav')
x,sr=sf.read(source_file,dtype='float32')
assert sr==16000
source=x[:151*sr]
wet=np.frombuffer(subprocess.run([str(ASSETS/'render')],input=np.pad(source,(0,640)).astype('float32').tobytes(),
                  capture_output=True,check=True).stdout,'float32')[640:]
m=np.load(HERE/'repeat-short-veto-masks.npz')['004-M']
env=np.zeros(len(source),np.float32)
for a,b in intervals(m):
    lo=54*sr+160*a
    hi=54*sr+160*b
    n=min(128,(hi-lo)//2)
    env[lo:hi]=1
    edge=.5-.5*np.cos(np.linspace(0,np.pi,n))
    env[lo:lo+n]=edge
    env[hi-n:hi]=edge[::-1]
sl=slice(66*sr,122*sr)
mix=(source[sl]+env[sl]*(wet[sl]-source[sl]))*manifest['gain_all_variants']
sf.write(folder/'current.wav',mix,sr,subtype='PCM_16')
out,_=sf.read(folder/'current.wav',dtype='int16')
raw,_=sf.read(BASE/'listen/original.wav',dtype='int16')
assert len(raw)==len(out) and np.array_equal(raw[env[sl]==0],out[env[sl]==0])
for name,v in manifest['audio'].items():
    assert hashlib.sha256((BASE/'listen'/(name+'.wav')).read_bytes()).hexdigest()==v['sha256']
manifest['audio']['current']={'duration_sec':56,'sha256':hashlib.sha256((folder/'current.wav').read_bytes()).hexdigest()}
manifest['comparison']='target-speaker-continuity-v2'
manifest['current_policy']='short_veto'
manifest['current_effect_weighted_seconds']=float(env[sl].sum()/sr)
manifest['feedback_questions']={'timbre':'新版是否更能持续听出目标音色','wrong_person':'新版是否改到其他人'}
(folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
page=(BASE/'listen/index.html').read_text()
page=page.replace('自动选人变声</button>','上一版自动</button><button data-version="current" aria-pressed="false">新版自动</button>')
page=page.replace('可以先听原声和按标注变声，再听自动选人。','先点 0:31，在上一版自动和新版自动之间切换。0:46 附近是一次换人，可听上一人的音色是否带到下一人。')
page=page.replace('<button data-time="49">听另外的人 · 0:49</button>','<button data-time="45">换人前后 · 0:45</button>')
page=page.replace('按标注变声的音色，你愿意在会议里一直听吗？','比起上一版，新版能更持续地听出目标人物的变声吗？').replace('>愿意</label>','>能</label>').replace('>不愿意</label>','>不能</label>')
page=page.replace('自动版里，有没有把其他人也变声？','新版自动里，有没有把其他人也变声？')
(folder/'index.html').write_text(page)
