"""Select enrollment and scoring from annotations alone; reuse the verified range downloader."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

HERE=Path(__file__).resolve().parent
V4=HERE.parent/'target-speaker-onset-v4'
sys.path.insert(0,str(V4))
from experiment import regions,replay
import holdout

EXT=replay.ASSETS.with_name(HERE.name)
TRAIN=HERE.parent/'aishell4-data-pilot-v1/sources'
HF='https://huggingface.co/datasets/AISHELL/AISHELL-4/resolve/'
ROOT_TEST=HF+'aada72727856313b19d4a030383c426364931dbf/test/'
ROOT_TRAIN=HF+'711b0da412cc91f52ad7be1d07fe4e639ae0a659/train_L/'

def select(meeting,root):
    ann=EXT/(meeting+'.rttm') if root==ROOT_TEST else TRAIN/(meeting+'.rttm')
    if not ann.exists():
        subprocess.run(['curl','-fsSL','--retry','2','--max-time','30',root+'TextGrid/'+ann.name,'-o',str(ann)],check=True)
    holdout.meeting=meeting;holdout.rttm=ann
    marks,ids=holdout.labels(0,200)
    for a in range(15,91,15):
        b=a+90; m=marks[a*100:b*100]
        if (m.sum(1)>=2).sum()<50: continue
        refs={}
        for j,who in enumerate(ids):
            _,onset,handoff=regions(m,ids,who)
            neg=(m.sum(1)==1)&~m[:,j]
            if onset.sum()<200 or handoff.sum()<100 or sum(q-p>=200 for p,q in replay.intervals(neg))<2:continue
            solo=marks[:,j] & (marks.sum(1)==1)
            solo[(a-2)*100:(b+2)*100]=False
            for t in range(195):
                if solo[t*100:(t+6)*100].all():refs[who]=[t,t+6];break
        if refs:return dict(meeting=meeting,score=[a,b],references=refs,annotation=str(ann))
    return None

def prepare(group):
    out=HERE/group;out.mkdir(exist_ok=True)
    if group=='blind':
        root=ROOT_TEST;names=['L_R004S02C01','L_R004S03C01','L_R004S06C01','S_R004S01C01','S_R004S02C01']
    else:
        room='R001' if group=='cal1' else 'R002'
        names=[p.stem for p in sorted(TRAIN.glob('*'+room+'*.rttm')) if p.stem not in {c['meeting'] for c in replay.CONFIG.values() if isinstance(c,dict) and 'meeting' in c}]
        root=ROOT_TRAIN
    for n in names:
        c=select(n,root)
        if c:break
    else:raise RuntimeError('No eligible annotated session')
    print(group,c,flush=True)
    wav=EXT/(n+'.wav'); end=max(c['score'][1]+1,*[r[1] for r in c['references'].values()])
    holdout.root=root;holdout.meeting=n
    if not wav.exists():
        with tempfile.TemporaryDirectory(dir=EXT) as tmp:
            with ThreadPoolExecutor(max_workers=8) as pool:
                pieces=list(pool.map(lambda i:holdout.get_piece(i,Path(tmp)),range(31)))
            raw=subprocess.run(['ffmpeg','-v','error','-i','concat:'+'|'.join(map(str,pieces)),'-t',str(end),'-af','pan=mono|c0=c0','-f','s16le','pipe:1'],check=True,capture_output=True).stdout
            assert len(raw)==end*32000
            sf.write(wav,np.frombuffer(raw,'<i2'),16000,subtype='PCM_16')
    c['wav_sha256']=hashlib.sha256(wav.read_bytes()).hexdigest()
    c['rttm_sha256']=hashlib.sha256(Path(c['annotation']).read_bytes()).hexdigest()
    (out/'config.json').write_text(json.dumps(c,indent=2)+'\n')
    if not (out/'new-features.npz').exists():
        original=(replay.CONFIG['new'],replay.EXTRA,replay.HERE)
        try:
            replay.CONFIG['new']=c;replay.EXTRA=EXT;replay.HERE=out
            replay.features('new')
        finally:
            replay.CONFIG['new'],replay.EXTRA,replay.HERE=original

if __name__=='__main__':
    EXT.mkdir(exist_ok=True)
    for group in sys.argv[1:]:prepare(group)
