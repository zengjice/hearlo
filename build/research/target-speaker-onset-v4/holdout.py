"""Materialize a fixed evaluation excerpt from a different AISHELL-4 room."""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'target-speaker-continuity-v2'))
import replay
out=here/'holdout'
external=replay.ASSETS.with_name('target-speaker-onset-v4')
meeting='L_R004S01C01'
root='https://huggingface.co/datasets/AISHELL/AISHELL-4/resolve/aada72727856313b19d4a030383c426364931dbf/test/'
score=[36,126]
rttm=external/(meeting+'.rttm')
def get_piece(index,directory):
    a=index*1048576; b=a+1048575
    p=directory/str(index); h=directory/(str(index)+'.headers')
    for attempt in range(3):
        proc=subprocess.run(['curl','-fsSL','--max-time','24','--range',f'{a}-{b}','-D',str(h),root+'wav/'+meeting+f'.flac?onset4={index}&r={attempt}','-o',str(p)],capture_output=True)
        if proc.returncode==0 and p.stat().st_size==1048576 and re.search(fr'content-range: bytes {a}-{b}/',h.read_text(),re.I):return p
    raise RuntimeError(f'Could not verify source range {index}')

def labels(start,end):
    t=np.arange((end-start)*100)/100+start+.005
    rows=[line.split() for line in rttm.read_text().splitlines()]
    ids=sorted({r[7] for r in rows})
    marks=np.zeros((len(t),len(ids)),bool)
    for row in rows:
        assert row[1]==meeting
        t0=float(row[3])
        marks[(t>=t0)&(t<t0+float(row[4])),ids.index(row[7])]=True
    return marks,ids

if __name__=='__main__':
    if not rttm.exists():
        subprocess.run(['curl','-fsSL','--max-time','30',root+'TextGrid/'+rttm.name,'-o',str(rttm)],check=True)
    marks,ids=labels(0,184)
    refs={}
    for j,who in enumerate(ids):
        solo=marks[:,j] & (marks.sum(1)==1)
        scored=solo[score[0]*100:score[1]*100]
        if sum(b-a>=200 for a,b in replay.intervals(scored))<2:continue
        solo[(score[0]-2)*100:(score[1]+2)*100]=False
        for start in range(0,179):
            if solo[start*100:(start+6)*100].all():
                refs[who]=[start,start+6]
                break
    assert refs, 'reference selection yielded no eligible target'
    config=dict(meeting=meeting,score=score,references=refs)
    print(config,flush=True)
    wave=external/(meeting+'.wav')
    seconds=max(score[1]+1,*[end for _,end in refs.values()])
    if not wave.exists():
        with tempfile.TemporaryDirectory(dir=external) as tmp:
            with ThreadPoolExecutor(max_workers=8) as pool:
                parts=list(pool.map(lambda i:get_piece(i,Path(tmp)),range(27)))
            decoder=subprocess.run(['ffmpeg','-v','error','-i','concat:'+'|'.join(map(str,parts)),'-t',str(seconds),'-af','pan=mono|c0=c0','-f','s16le','pipe:1'],capture_output=True,check=True)
            assert len(decoder.stdout)==seconds*16000*2
            sf.write(wave,np.frombuffer(decoder.stdout,'<i2'),16000,subtype='PCM_16')
    for p in (wave,rttm):config[p.suffix[1:]+'_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    replay.CONFIG['new']=config
    replay.EXTRA=external
    replay.HERE=out
    replay.features('new')
