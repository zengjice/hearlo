from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=Path('/Volumes/Inbox/Hearlo/experiments/qwen-b20-onset-adaptation-v1')
PRIOR=HERE.parent/'qwen-single-head-anchored-v1'
VIEW=ROOT/'datasets/2026-11-10-single-head-v1'
NEW=ROOT/'datasets/2026-11-11-b20-v1'
RESEARCH=HERE.parent/'b20-frame-diagnosis-v1'
INITIAL=PRIOR/'model.npz'
BUILD=Path('/Volumes/Inbox/Hearlo/build/gravtice-continuous-mute-b21')

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

base=module('onset_baseline_contract',PRIOR/'common.py')
engine=base.engine
THRESHOLD=engine.THRESHOLD
sys.path.insert(0,str(ROOT/'Tools/DetectorReplay'))
from confirmed_continuation import ContinuationGate

def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def probabilities(logits):
    delta=logits[...,1].astype(float)-logits[...,0]
    return np.exp(-np.logaddexp(0,-delta))
def accepted(cache,logits):
    policy=ContinuationGate(THRESHOLD)
    return np.array([policy.accept(int(cell),p) for cell,p in zip(cache.rows[:,5],probabilities(logits))])
def prediction(cache,logits,count,shift=-96):
    mask=np.zeros(count,bool)
    for cell in cache.rows[accepted(cache,logits),5].astype(int):
        lo,hi=max(0,(cell-2)*960+shift),min(count,cell*960+shift)
        if hi>lo:mask[lo:hi]=True
    return mask
def new_clock():
    p=read(RESEARCH/'protocol.json');phase=read(RESEARCH/'local-diagnosis.json')['matched_phase']
    return p['analysis_source_origin']+3*phase['stream_first_analysis_sample']-96-p['source_start']
def targets():
    return [{'id':row['id'],**a} for row in read(NEW/'manifests/boundary-priority-v1.json')['saved'].values()
            for a in row['annotations'] if a['label']=='weaken']
