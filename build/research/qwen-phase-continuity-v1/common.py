from pathlib import Path
import importlib.util
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=Path('/Volumes/Inbox/Hearlo/experiments/qwen-phase-continuity-v1')
PRIOR=HERE.parent/'qwen-b20-onset-adaptation-v1'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=module('phase_prior',PRIOR/'common.py')
engine=base.engine
INITIAL=PRIOR/'model.npz'
THRESHOLD=base.THRESHOLD
read=base.read
sha=base.sha
targets=base.targets
probabilities=base.probabilities
accepted=base.accepted
prediction=base.prediction
def save(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def phase_cache(name):return engine.Cache(OUT/'native'/name)
def phase_rows():
    return [('original',engine.Cache(base.OUT/'native/b20'),base.new_clock()),
            ('p0',phase_cache('p0'),-96),('p1',phase_cache('p1'),48000-96)]
