"""Retain known-label old training inputs as an explicit anti-forgetting replay."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FIT=ROOT/'build/research/qwen3-asr-new-primary-replay-v1'
sys.path.insert(0,str(FIT))
import batch

data=batch.dataset()
labels=np.full((len(data['features']),54,4),-100,np.int64)
for row in data['rows'].values():
    for label,(block,position,slot) in zip(row['labels'],row['owners']):
        if block<0 or label==-100:continue
        spec=data['blocks'][int(block)]
        index=spec['past']+int(position)-26+spec['real']
        assert labels[int(block),index,int(slot)] in (-100,label)
        labels[int(block),index,int(slot)]=label
selected=np.flatnonzero((labels!=-100).any(axis=(1,2)))
features=np.lib.format.open_memmap(HERE/'old-replay-features.npy',mode='w+',dtype=np.float32,shape=(len(selected),1024,54))
for i,block in enumerate(selected):features[i]=batch.block_input(int(block),data)
features.flush()
np.savez_compressed(HERE/'old-replay-labels.npz',labels=labels[selected],blocks=selected)
paths=[FIT/'model.npz',FIT/'batch.py',ROOT/'build/research/qwen3-asr-continuous-head-fit-v1/batch.py',
       FIT/'preparation.json',FIT/'new-primary-preparation.json',HERE/'old-replay-features.npy',HERE/'old-replay-labels.npz']
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
result={'contexts':len(data['rows']),'blocks_with_known_labels':len(selected),'known_cells':int((labels!=-100).sum()),
        'positive_cells':int((labels==1).sum()),'negative_cells':int((labels==0).sum()),
        'purpose':'Old full-block offline features ONLY for retention, never claimed to match new native finite-prefix features.',
        'new_meeting_included':False,'Dev_included':False,'sources':{str(p.relative_to(ROOT)):sha(p) for p in paths}}
(HERE/'old-replay.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='sources'}),flush=True)
